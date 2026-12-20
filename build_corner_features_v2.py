#!/usr/bin/env python3
"""
Corner descriptors v2: replace corner INDEX with corner PHYSICS.
For every harvested trace (27 steps x 5 ch), compute physical descriptors:
entry/min/exit speed, speed drop ratio, brake duration AND brake distance (m),
window distance (m, integral of speed), max decel / max exit accel (km/h/s),
time to min speed, coast gap, throttle pickup, gear/RPM at min, plus a corner
TYPE band from min speed (hairpin <100, slow 100-140, medium 140-190,
fast 190-240, flat >240). No corner number, no circuit name as features -
a 95 km/h hairpin is the same object at Monza and Suzuka, so all 724k
segments pool into one training set.
Split: train 2023-2025, test 2026 (by session, from harvest_status.json years).
Model: RandomForest (the current champion), per-segment + per-lap vote.
"""
import json, pathlib, glob, re
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"
status = json.loads((OUT / "harvest_status.json").read_text())
year_of = {}
for k, v in status.items():
    m = re.match(r"(20\d\d)", str(v.get("label", "")))
    if m: year_of[k] = int(m.group(1))
# Monza prototype sessions predate the harvest log; add by hand
year_of.update({"9908": 2025, "9586": 2024, "11357": 2026})

def descriptors(X):
    sp, th, br, gr, rp = X[:, :, 0] * 350, X[:, :, 1] * 100, X[:, :, 2], X[:, :, 3] * 8, X[:, :, 4] * 13000
    dt = 0.25
    imin = sp.argmin(1); rows = np.arange(len(X))
    entry, mins, exit_ = sp[:, 0], sp[rows, imin], sp[:, -1]
    dspd = np.diff(sp, axis=1) / dt
    brake_dist = (sp * br).sum(1) * dt / 3.6
    window_dist = sp.sum(1) * dt / 3.6
    # coast gap + throttle pickup, per trace, from the min-speed point
    coast, pickup = np.zeros(len(X)), np.full(len(X), 6.0)
    for i in range(len(X)):
        after = slice(imin[i], 27)
        tb = np.where(th[i, after] > 50)[0]
        tf = np.where(th[i, after] > 95)[0]
        bo = np.where(br[i, :imin[i] + 1] == 0)[0]
        if len(tb): pickup[i] = tb[0] * dt
        if len(tf): pickup[i] = tf[0] * dt
        if len(tb) and len(bo): coast[i] = max(0.0, (imin[i] + tb[0] - bo[-1]) * dt) if bo[-1] <= imin[i] else tb[0] * dt
    F = pd.DataFrame({
        "entry_speed": entry, "min_speed": mins, "exit_speed": exit_,
        "drop_ratio": (entry - mins) / np.maximum(entry, 1), "speed_drop": entry - mins,
        "brake_duration": br.sum(1) * dt, "brake_distance_m": brake_dist, "window_distance_m": window_dist,
        "max_decel": -dspd.min(1), "max_accel": dspd.max(1), "time_to_min": imin * dt,
        "coast_gap": coast, "throttle_pickup": pickup,
        "gear_min": gr[rows, imin], "gear_entry": gr[:, 0], "rpm_at_min": rp[rows, imin],
        "min_speed_band": pd.cut(mins, [0, 100, 140, 190, 240, 400], labels=[0, 1, 2, 3, 4]).astype(float),
    })
    return F

def main():
    frames = []
    for f in sorted(glob.glob(str(CACHE / "traces_*.npz"))):
        key = pathlib.Path(f).stem.split("_")[1]
        yr = year_of.get(key)
        if yr is None: continue
        z = np.load(f)
        F = descriptors(z["X"].astype(np.float32))
        F = F.astype({c: np.float32 for c in F.columns})
        F["driver"] = z["y"]; F["lap"] = z["lap"]; F["year"] = yr
        frames.append(F)
        del z, F
    d = pd.concat(frames, ignore_index=True)
    print(f"total segments with descriptors: {len(d)}")
    tr_pool, te = d[d.year <= 2025], d[d.year == 2026]
    common = sorted(set(tr_pool.driver) & set(te.driver))
    tr_pool, te = tr_pool[tr_pool.driver.isin(common)], te[te.driver.isin(common)]
    feats = [c for c in d.columns if c not in ("driver", "lap", "year")]
    rng = np.random.RandomState(42)
    tr = tr_pool.iloc[rng.permutation(len(tr_pool))[:120000]]
    print(f"train {len(tr)} (subsample of {len(tr_pool)}), test {len(te)}, drivers {len(common)}, chance {1/len(common):.1%}", flush=True)
    # Memory-bounded forest: this VM OOM-killed 300 deep trees on 250k rows. Depth-capped, 2 workers.
    clf = RandomForestClassifier(n_estimators=200, max_depth=18, min_samples_leaf=5, n_jobs=2, random_state=42)
    clf.fit(tr[feats], tr.driver)
    P = clf.predict_proba(te[feats]); yi = te.driver.values
    seg_acc = (clf.classes_[P.argmax(1)] == yi).mean()
    dfp = pd.DataFrame(P); dfp["lap"] = te.lap.values; dfp["y"] = yi
    lap_pred = dfp.groupby("lap")[list(range(P.shape[1]))].mean(); lap_true = dfp.groupby("lap")["y"].first()
    lap_acc = (clf.classes_[lap_pred.values.argmax(1)] == lap_true.values).mean()
    print(f"TEST 2026: segment {seg_acc:.1%} | lap-vote {lap_acc:.1%} ({len(lap_true)} laps)")
    imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
    print("top features:", ", ".join(f"{k}={v:.2f}" for k, v in imp.head(8).items()))
    res = {"segments_total": int(len(d)), "train_subsample": int(len(tr)), "test_segments": int(len(te)),
           "test_laps": int(len(lap_true)), "drivers": len(common), "chance": round(1 / len(common), 3),
           "test_2026_segment_acc": round(float(seg_acc), 3), "test_2026_lap_acc": round(float(lap_acc), 3),
           "feature_importance": {k: round(float(v), 4) for k, v in imp.items()},
           "compare": {"flat_trace_RF_2026": {"segment": 0.147, "lap": 0.213}, "transformer_2026": {"segment": 0.085, "lap": 0.100}}}
    (OUT / "corner_features_v2_results.json").write_text(json.dumps(res, indent=2))
    print("saved corner_features_v2_results.json")

if __name__ == "__main__":
    main()
