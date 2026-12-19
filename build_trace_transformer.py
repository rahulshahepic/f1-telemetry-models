#!/usr/bin/env python3
"""
Raw-trace sequence model, local CPU prototype.
Per corner segment: 27 timesteps (brake onset -0.5s to +6.0s at 4 Hz) x
5 channels (speed, throttle, brake, gear, RPM, normalised), plus corner index.
Model: small transformer encoder (d=64, 2 layers) -> driver classifier.
Train: Monza Quali 2025 segments. Tests: held-out 2025 laps (grouped split),
Monza 2024 and Monza 2026 segments (leave-one-session-out, 15 common drivers).
Reports per-segment accuracy and per-lap accuracy (segment probs averaged per lap).
Traces cached in cache/traces_<session>.npz - extraction reuses OpenF1, free.
"""
import json, time, pathlib
import numpy as np, pandas as pd, requests
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold

BASE = "https://api.openf1.org/v1"; OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)
SESSIONS = {2025: 9908, 2024: 9586, 2026: 11357}
torch.set_num_threads(4)

def get(path, **params):
    for a in range(4):
        time.sleep(2.1); r = requests.get(f"{BASE}/{path}", params=params, timeout=90)
        if r.status_code == 429: time.sleep(30 * (a + 1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError(path)

def extract(session_key):
    f = CACHE / f"traces_{session_key}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True); return z["X"], z["y"], z["corner"], z["lap"]
    drivers = {d["driver_number"]: d for d in get("drivers", session_key=session_key)}
    laps = pd.DataFrame(get("laps", session_key=session_key)).dropna(subset=["lap_duration", "date_start"])
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    best = laps.lap_duration.min()
    laps = laps[(laps.lap_duration < best * 1.05) & (~laps.is_pit_out_lap.fillna(False))]
    X, y, corner, lapids = [], [], [], []
    grid_rel = np.arange(-0.5, 6.01, 0.25)  # 27 steps
    for num, grp in laps.groupby("driver_number"):
        try: car = pd.DataFrame(get("car_data", session_key=session_key, driver_number=int(num)))
        except Exception: continue
        if car.empty: continue
        car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601"); car = car.sort_values("date")
        for _, lap in grp.iterrows():
            t0 = lap["date_start"]; dur = float(lap["lap_duration"])
            s = car[(car.date >= t0 - pd.Timedelta(seconds=1)) & (car.date < t0 + pd.Timedelta(seconds=dur))].copy()
            if len(s) < 150: continue
            s["t"] = (s.date - t0).dt.total_seconds()
            grid = np.arange(0, dur, 0.25)
            s = s.set_index("t")[["speed", "throttle", "rpm", "n_gear", "brake"]]
            s = s.reindex(s.index.union(grid)).sort_index().interpolate(limit_direction="both").reindex(grid)
            s["brake"] = (s["brake"] > 50).astype(int)
            starts = s.index[(s.brake > 0) & (s.brake.shift(1).fillna(0) == 0) & (s.speed > 120)]
            ci, last = 0, -10
            for st in starts:
                if st - last < 4: continue
                last = st; ci += 1
                idx = [round((st + dt) / 0.25) for dt in grid_rel]
                if idx[-1] >= len(s): continue
                w = s.iloc[idx]
                if len(w) < 27: continue
                trace = np.stack([w.speed.values / 350, w.throttle.values / 100, w.brake.values,
                                  w.n_gear.values / 8, w.rpm.values / 13000], axis=1).astype(np.float32)
                X.append(trace); y.append(drivers.get(num, {}).get("name_acronym", str(num)))
                corner.append(ci); lapids.append(f"{session_key}-{num}-{int(lap.lap_number)}")
    X = np.stack(X); y = np.array(y); corner = np.array(corner); lapids = np.array(lapids)
    np.savez(f, X=X, y=y, corner=corner, lap=lapids)
    print(f"session {session_key}: {len(X)} traces", flush=True)
    return X, y, corner, lapids

class TraceNet(nn.Module):
    def __init__(self, n_classes, d=64):
        super().__init__()
        self.proj = nn.Linear(5, d); self.corner = nn.Embedding(10, d)
        self.pos = nn.Parameter(torch.randn(1, 27, d) * 0.1)
        enc = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.2, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, 2); self.head = nn.Linear(d, n_classes)
    def forward(self, x, c):
        h = self.proj(x) + self.pos + self.corner(c.clamp(max=9)).unsqueeze(1)
        return self.head(self.enc(h).mean(1))

def evaluate(model, X, y, corner, lap, classes):
    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            probs.append(torch.softmax(model(torch.tensor(X[i:i+256]), torch.tensor(corner[i:i+256])), 1).numpy())
    P = np.concatenate(probs); yi = np.array([classes.index(v) for v in y])
    seg_acc = (P.argmax(1) == yi).mean()
    df = pd.DataFrame(P); df["lap"] = lap; df["y"] = yi
    prob_cols = list(range(P.shape[1]))
    lap_pred = df.groupby("lap")[prob_cols].mean()
    lap_true = df.groupby("lap")["y"].first()
    lap_acc = (lap_pred.values.argmax(1) == lap_true.values).mean()
    return round(float(seg_acc), 3), round(float(lap_acc), 3), int(len(lap_true))

def main():
    data = {yr: extract(k) for yr, k in SESSIONS.items()}
    common = sorted(set(data[2025][1]) & set(data[2024][1]) & set(data[2026][1]))
    print(f"common drivers ({len(common)}): {common}")
    def subset(yr):
        X, y, c, l = data[yr]; m = np.isin(y, common)
        return X[m], y[m], c[m], l[m]
    Xtr, ytr, ctr, ltr = subset(2025)
    yi = np.array([common.index(v) for v in ytr])
    # grouped 80/20 split by lap for the within-session check
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=1)
    tr_idx, te_idx = next(sgkf.split(Xtr, yi, ltr))
    def train_on(idx, epochs=45):
        model = TraceNet(len(common))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        lossf = nn.CrossEntropyLoss()
        Xt, yt, ct = torch.tensor(Xtr[idx]), torch.tensor(yi[idx]), torch.tensor(ctr[idx])
        for ep in range(epochs):
            model.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 64):
                b = perm[i:i+64]; opt.zero_grad()
                loss = lossf(model(Xt[b], ct[b]), yt[b]); loss.backward(); opt.step()
        return model
    m_split = train_on(tr_idx)
    within = evaluate(m_split, Xtr[te_idx], ytr[te_idx], ctr[te_idx], ltr[te_idx], common)
    print(f"within-2025 held-out laps: segment {within[0]:.1%} | lap-vote {within[1]:.1%} ({within[2]} laps)")
    m_full = train_on(np.arange(len(Xtr)))
    res = {"common_drivers": common, "chance": round(1 / len(common), 3),
           "within_2025": {"segment_acc": within[0], "lap_acc": within[1], "test_laps": within[2]},
           "train_segments_2025": int(len(Xtr))}
    for yr in (2024, 2026):
        X, y, c, l = subset(yr)
        seg, lapacc, nlaps = evaluate(m_full, X, y, c, l, common)
        res[f"test_{yr}"] = {"segment_acc": seg, "lap_acc": lapacc, "laps": nlaps, "segments": int(len(X))}
        print(f"train 2025 -> {yr}: segment {seg:.1%} | lap-vote {lapacc:.1%} ({nlaps} laps, {len(X)} segments)")
    (OUT / "trace_results.json").write_text(json.dumps(res, indent=2))
    print("saved trace_results.json")

if __name__ == "__main__":
    main()
