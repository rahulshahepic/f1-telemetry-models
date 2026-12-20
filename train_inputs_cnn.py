#!/usr/bin/env python3
"""Inputs-only 1D CNN on the clean cross-era teammate benchmark.

Same pair rule, same train-index selection/cap, same 2026 test segments and
per-lap aggregation as teammate_benchmark.py. Only throttle + brake channels
are loaded, so speed/RPM/gear car signature cannot enter. Fixed 4-epoch
schedule chosen before looking at test results; no test-set tuning.
"""
import glob, itertools, json, pathlib, re, time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = pathlib.Path.home() / "workspace/f1-model-training"
OUT = pathlib.Path(__file__).parent
SEED = 42
MAX_TRAIN = 60000
EPOCHS = 4
torch.set_num_threads(4)

status = json.loads((ROOT / "harvest_status.json").read_text())
year_of = {}
for k, v in status.items():
    m = re.match(r"(20\d\d)", str(v.get("label", "")))
    if m:
        year_of[k] = int(m.group(1))

def load_inputs():
    Xs, ys, teams, laps, sess, yrs = [], [], [], [], [], []
    for f in sorted(glob.glob(str(ROOT / "cache/traces_*.npz"))):
        key = pathlib.Path(f).stem.split("_")[1]
        yr = year_of.get(key)
        z = np.load(f)
        if yr is None or "team" not in z.files:
            continue
        n = len(z["y"])
        Xs.append(z["X"][:, :, [1, 2]].astype(np.float32))  # throttle, brake
        ys.append(z["y"].astype(str)); teams.append(z["team"].astype(str))
        laps.append(z["lap"].astype(str)); sess.append(np.full(n, key)); yrs.append(np.full(n, yr))
    X = np.concatenate(Xs)
    meta = {"y": np.concatenate(ys), "team": np.concatenate(teams),
            "lap": np.concatenate(laps), "session": np.concatenate(sess),
            "year": np.concatenate(yrs)}
    print(f"loaded {len(X)} input-only segments", flush=True)
    return X, meta

def discover_pairs(meta, train_years, test_years):
    def pairs_of(years):
        seen = defaultdict(set)
        m = np.isin(meta["year"], years)
        for s, t, d in zip(meta["session"][m], meta["team"][m], meta["y"][m]):
            seen[(s, t)].add(d)
        out = defaultdict(set)
        for st, ds in seen.items():
            for p in itertools.combinations(sorted(ds), 2):
                out[p].add(st)
        return out
    tr, te = pairs_of(train_years), pairs_of(test_years)
    return {p: {"train_sessions": sorted(tr[p]), "test_sessions": sorted(te[p])}
            for p in sorted(set(tr) & set(te))}

def select(meta, pair, sess_teams, years):
    st = set(sess_teams)
    m = (np.isin(meta["year"], years) & np.isin(meta["y"], list(pair)) &
         np.array([(s, t) in st for s, t in zip(meta["session"], meta["team"])]))
    return np.where(m)[0]

def stratified_cap(idx, y, cap, rng):
    if len(idx) <= cap:
        return idx
    per = cap // 2
    out = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        out.append(rng.choice(ci, size=min(per, len(ci)), replace=False))
    return np.sort(np.concatenate(out))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(2, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 2))
    def forward(self, x):  # x: (B, 27, 2)
        h = self.body(x.transpose(1, 2))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled)

def evaluate_probs(P, yte01, lapte):
    pred = P.argmax(1)
    seg_acc = float((pred == yte01).mean())
    codes, inv = np.unique(lapte, return_inverse=True)
    sums = np.zeros((len(codes), 2)); np.add.at(sums, inv, P)
    counts = np.bincount(inv).reshape(-1, 1)
    lap_pred = (sums / counts).argmax(1)
    # first occurrence label per lap code, in code order
    order = np.argsort(inv, kind="stable")
    first = np.searchsorted(inv[order], np.arange(len(codes)))
    lap_true = yte01[order[first]]
    lap_acc = float((lap_pred == lap_true).mean())
    return seg_acc, lap_acc, len(codes), lap_true

def main():
    t0 = time.time()
    X, meta = load_inputs()
    y_all = meta["y"]
    pairs = discover_pairs(meta, (2023, 2024, 2025), (2026,))
    bench = json.loads((ROOT / "teammate_benchmark_results.json").read_text())
    bench_pairs = bench["evaluations"]["A_cross_era"]["pairs"]
    results = {"method": {
        "task": "binary teammate ID, same team/sessions, train 2023-2025, test 2026",
        "channels": ["throttle", "brake"],
        "model": "1D CNN 2->32->32->64, mean+max pool, dropout 0.2",
        "epochs_fixed": EPOCHS, "batch": 512, "optimizer": "AdamW lr 1e-3 wd 1e-4",
        "train_selection": "identical indices/cap/seed to teammate_benchmark.py",
        "chance": 0.5,
    }, "pairs": {}}
    for pair, info in pairs.items():
        pt0 = time.time()
        tr_idx = select(meta, pair, info["train_sessions"], (2023, 2024, 2025))
        te_idx = select(meta, pair, info["test_sessions"], (2026,))
        rng = np.random.RandomState(SEED + sum(ord(ch) * (i + 1) for i, ch in enumerate("".join(pair))))
        tr_idx = stratified_cap(tr_idx, y_all, MAX_TRAIN, rng)
        ytr = (y_all[tr_idx] == pair[1]).astype(np.int64)
        yte = (y_all[te_idx] == pair[1]).astype(np.int64)
        torch.manual_seed(SEED + sum(ord(c) for c in "".join(pair)))
        net = Net()
        counts = np.bincount(ytr, minlength=2).astype(np.float32)
        weights = torch.tensor(len(ytr) / (2 * counts))
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        ds = TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(ytr))
        dl = DataLoader(ds, batch_size=512, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
        losses = []
        for ep in range(EPOCHS):
            net.train(); tot = nb = 0
            for xb, yb in dl:
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                loss.backward(); opt.step()
                tot += float(loss); nb += 1
            losses.append(round(tot / nb, 4))
        net.eval(); probs = []
        with torch.no_grad():
            for i in range(0, len(te_idx), 4096):
                xb = torch.from_numpy(X[te_idx[i:i+4096]])
                probs.append(torch.softmax(net(xb), dim=1).numpy())
        P = np.concatenate(probs)
        seg_acc, lap_acc, n_laps, lap_true = evaluate_probs(P, yte, meta["lap"][te_idx])
        majority = float(max(np.mean(lap_true == 0), np.mean(lap_true == 1)))
        key = "/".join(pair)
        base = bench_pairs[key]["models"]["flat_inputs_only"]
        results["pairs"][key] = {
            "train_segments": int(len(tr_idx)), "test_segments": int(len(te_idx)),
            "test_laps": int(n_laps), "majority_lap_baseline": round(majority, 4),
            "cnn_segment_acc": round(seg_acc, 4), "cnn_lap_acc": round(lap_acc, 4),
            "hgb_inputs_segment_acc": base["segment_acc"], "hgb_inputs_lap_acc": base["lap_acc"],
            "epoch_losses": losses, "seconds": round(time.time() - pt0, 1),
        }
        print(f"{key}: CNN seg {seg_acc:.1%} lap {lap_acc:.1%} | HGB inputs seg "
              f"{base['segment_acc']:.1%} lap {base['lap_acc']:.1%} | majority {majority:.1%} "
              f"({n_laps} laps, {time.time()-pt0:.0f}s)", flush=True)
        del net, ds, dl
    ps = results["pairs"].values()
    results["means"] = {
        "cnn_segment_acc": round(float(np.mean([p["cnn_segment_acc"] for p in ps])), 4),
        "cnn_lap_acc": round(float(np.mean([p["cnn_lap_acc"] for p in ps])), 4),
        "cnn_lap_weighted_acc": round(float(np.sum([p["cnn_lap_acc"] * p["test_laps"] for p in ps]) /
                                            np.sum([p["test_laps"] for p in ps])), 4),
        "hgb_inputs_segment_acc": round(float(np.mean([p["hgb_inputs_segment_acc"] for p in ps])), 4),
        "hgb_inputs_lap_acc": round(float(np.mean([p["hgb_inputs_lap_acc"] for p in ps])), 4),
        "majority_lap_baseline_mean": round(float(np.mean([p["majority_lap_baseline"] for p in ps])), 4),
        "pairs_cnn_beats_hgb_lap": int(sum(p["cnn_lap_acc"] > p["hgb_inputs_lap_acc"] for p in ps)),
        "n_pairs": len(results["pairs"]),
        "total_test_laps": int(sum(p["test_laps"] for p in ps)),
    }
    results["wall_seconds"] = round(time.time() - t0, 1)
    (OUT / "inputs_cnn_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["means"], indent=2), flush=True)
    print(f"wall {results['wall_seconds']}s", flush=True)

if __name__ == "__main__":
    main()
