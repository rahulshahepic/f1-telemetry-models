#!/usr/bin/env python3
"""
Full-harvest raw-trace transformer retrain.
Split BY SESSION: train = 2023+2024+2025 sessions, test = 2026 sessions.
Held-out-session check inside train: 2025 Monza + 2025 Austin sessions are
excluded from training and used as a within-train LOSO check.
Transformer: TraceNet from build_trace_transformer.py (d=64, 2 layers),
AdamW, checkpoint saved every epoch to trace_full_checkpoint.pt (--resume to continue).
Baseline (labelled): flattened-trace RandomForest (135 features, 60k train subsample),
same split, same test set, per-segment + per-lap metrics.
Writes trace_full_results.json and TRAIN_FULL.md.
"""
import json, time, pathlib, sys
import numpy as np, pandas as pd
import torch, torch.nn as nn

OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"
torch.set_num_threads(4)
SEED = 42; rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
EPOCHS = 4; MAX_TRAIN = 250_000; BATCH = 256
CKPT = OUT / "trace_full_checkpoint.pt"
t_start = time.time()
def log(*a): print(f"[{time.time()-t_start:7.1f}s]", *a, flush=True)

# ---------- load ----------
status = json.loads((OUT / "harvest_status.json").read_text())
def load_split():
    parts = {"train": [], "test": [], "valid": []}
    counts = {}
    for key, info in status.items():
        f = CACHE / f"traces_{key}.npz"
        if not f.exists(): continue
        label = info["label"]; year = int(label.split()[0])
        z = np.load(f)
        rec = (z["X"], z["y"].astype(str), z["corner"].astype(int), z["lap"].astype(str))
        counts[key] = (label, len(rec[1]))
        if year == 2026: parts["test"].append(rec)
        elif year == 2025 and (" Monza " in f" {label} " or " Austin " in f" {label} "): parts["valid"].append(rec)
        else: parts["train"].append(rec)
    out = {}
    for k, lst in parts.items():
        out[k] = tuple(np.concatenate([r[i] for r in lst]) for i in range(4)) if lst else None
        log(k, "sessions:", len(lst), "traces:", len(out[k][1]) if lst else 0)
    return out, counts
data, sess_counts = load_split()
Xtr_all, ytr_all, ctr_all, ltr_all = data["train"]
Xte, yte, cte, lte = data["test"]
Xva, yva, cva, lva = data["valid"]
common = sorted(set(ytr_all) & set(yte) & set(yva))
log("common drivers:", len(common), common, "chance:", round(1/len(common), 4))
def filt(X, y, c, l):
    m = np.isin(y, common); return X[m], y[m], c[m], l[m]
Xtr_all, ytr_all, ctr_all, ltr_all = filt(Xtr_all, ytr_all, ctr_all, ltr_all)
Xte, yte, cte, lte = filt(Xte, yte, cte, lte)
Xva, yva, cva, lva = filt(Xva, yva, cva, lva)
log(f"filtered: train {len(ytr_all)} | valid {len(yva)} | test {len(yte)}")

def strat_subsample(X, y, c, l, n, seed):
    r = np.random.default_rng(seed)
    if len(y) <= n: return X, y, c, l
    idx = []
    drivers, cnts = np.unique(y, return_counts=True)
    for d, cnt in zip(drivers, cnts):
        take = max(1, int(round(n * cnt / len(y))))
        ii = np.where(y == d)[0]; idx.append(r.choice(ii, size=min(take, len(ii)), replace=False))
    idx = np.concatenate(idx); r.shuffle(idx)
    return X[idx], y[idx], c[idx], l[idx]
Xtr, ytr, ctr, ltr = strat_subsample(Xtr_all, ytr_all, ctr_all, ltr_all, MAX_TRAIN, SEED)
log(f"transformer train subsample: {len(ytr)} traces (cap {MAX_TRAIN})")
yi = np.array([common.index(v) for v in ytr])

# ---------- model (same as build_trace_transformer.TraceNet) ----------
class TraceNet(nn.Module):
    def __init__(self, n_classes, d=64):
        super().__init__()
        self.proj = nn.Linear(5, d); self.corner = nn.Embedding(10, d)
        self.pos = nn.Parameter(torch.randn(1, 27, d) * 0.1)
        enc = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.2, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, 2); self.head = nn.Linear(d, n_classes)
    def forward(self, x, c):
        h = self.proj(x) + self.pos + self.corner(c.clamp(max=9)).unsqueeze(1)
        return self.head(self.enc(h).mean(1))

def evaluate_probs(P, y, lap, classes):
    yi_ = np.array([classes.index(v) for v in y])
    seg = float((P.argmax(1) == yi_).mean())
    df = pd.DataFrame(P); df["lap"] = lap; df["y"] = yi_
    lap_pred = df.groupby("lap")[list(range(P.shape[1]))].mean()
    lap_true = df.groupby("lap")["y"].first()
    return {"segment_acc": round(seg, 4), "lap_acc": round(float((lap_pred.values.argmax(1) == lap_true.values).mean()), 4),
            "segments": int(len(y)), "laps": int(len(lap_true))}

def tf_probs(model, X, c):
    model.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            ps.append(torch.softmax(model(torch.tensor(X[i:i+512]), torch.tensor(c[i:i+512])), 1).numpy())
    return np.concatenate(ps)

# ---------- train transformer ----------
model = TraceNet(len(common))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
start_epoch = 0
if "--resume" in sys.argv and CKPT.exists():
    ck = torch.load(CKPT, weights_only=False)
    model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); start_epoch = ck["epoch"]
    log(f"resumed from checkpoint at epoch {start_epoch}")
Xt, yt, ct = torch.tensor(Xtr), torch.tensor(yi), torch.tensor(ctr)
lossf = nn.CrossEntropyLoss()
epoch_times = []
for ep in range(start_epoch, EPOCHS):
    t0 = time.time(); model.train(); tot_loss, nb = 0.0, 0
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), BATCH):
        b = perm[i:i+BATCH]; opt.zero_grad()
        loss = lossf(model(Xt[b], ct[b]), yt[b]); loss.backward(); opt.step()
        tot_loss += loss.item(); nb += 1
    dt = time.time() - t0; epoch_times.append(dt)
    torch.save({"epoch": ep + 1, "state_dict": model.state_dict(), "opt": opt.state_dict(),
                "classes": common, "d": 64}, CKPT)
    log(f"epoch {ep+1}/{EPOCHS} loss {tot_loss/nb:.4f} in {dt:.0f}s ({len(ytr)/dt:.0f} traces/s), checkpoint saved")

res = {"split": "train sessions 2023-2025 (minus 2025 Monza/Austin held out as valid), test sessions 2026",
       "common_drivers": common, "n_drivers": len(common), "chance": round(1/len(common), 4),
       "counts": {"train_pool_traces": int(len(ytr_all)), "train_subsample_traces": int(len(ytr)),
                  "valid_traces": int(len(yva)), "test_traces": int(len(yte)),
                  "train_sessions": int(len([1 for k, (lb, n) in sess_counts.items() if int(lb.split()[0]) < 2026])),
                  "test_sessions": int(len([1 for k, (lb, n) in sess_counts.items() if int(lb.split()[0]) == 2026]))},
       "transformer": {"arch": "TraceNet d=64, 2 layers, 4 heads, dropout 0.2, AdamW lr 3e-3 wd 1e-2, batch 256",
                       "epochs": EPOCHS, "epoch_seconds": [round(t) for t in epoch_times],
                       "traces_per_sec": round(len(ytr) / np.mean(epoch_times)) if epoch_times else None}}
res["transformer"]["valid_heldout_sessions"] = evaluate_probs(tf_probs(model, Xva, cva), yva, lva, common)
log("transformer valid:", res["transformer"]["valid_heldout_sessions"])
res["transformer"]["test_2026"] = evaluate_probs(tf_probs(model, Xte, cte), yte, lte, common)
log("transformer test 2026:", res["transformer"]["test_2026"])

# ---------- baseline: flattened-trace RandomForest ----------
from sklearn.ensemble import RandomForestClassifier
Xb, yb, _, _ = strat_subsample(Xtr_all, ytr_all, ctr_all, ltr_all, 60_000, SEED + 1)
log(f"RF baseline train: {len(yb)} traces flattened to {Xb.shape[1]*Xb.shape[2]} features")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=4, random_state=SEED)
rf.fit(Xb.reshape(len(yb), -1), yb)
log(f"RF trained in {time.time()-t0:.0f}s")
def rf_eval(X, y, lap):
    ps = []
    for i in range(0, len(X), 20_000):
        p = np.zeros((min(20_000, len(X) - i), len(common)), dtype=np.float64)
        pp = rf.predict_proba(X[i:i+20_000].reshape(-1, X.shape[1] * X.shape[2]))
        for j, cl in enumerate(rf.classes_): p[:, common.index(cl)] = pp[:, j]
        ps.append(p)
    return evaluate_probs(np.concatenate(ps), y, lap, common)
res["baseline_flat_rf"] = {"arch": "RandomForest 200 trees on flattened trace (135 features), 60k train subsample",
                           "valid_heldout_sessions": rf_eval(Xva, yva, lva), "test_2026": rf_eval(Xte, yte, lte)}
log("RF valid:", res["baseline_flat_rf"]["valid_heldout_sessions"])
log("RF test 2026:", res["baseline_flat_rf"]["test_2026"])
res["wall_time_s"] = round(time.time() - t_start)
(OUT / "trace_full_results.json").write_text(json.dumps(res, indent=2))
log("saved trace_full_results.json, wall", res["wall_time_s"], "s")
