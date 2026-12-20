#!/usr/bin/env python3
"""
CLEAN teammate-only driver-fingerprint benchmark.

Why: the all-driver headline is contaminated by car signature - speed/RPM/gear
traces identify the CAR, and each car has only 2 drivers, so a model can score
well by learning cars, not drivers. Here every task is binary between two
drivers who shared the same team in the same sessions. Same car, same team:
the only thing that differs is the driver. Chance = 50%.

Pair eligibility (systematic, not hand-picked): an unordered driver pair
qualifies for an evaluation if both drivers appear for the same team in the
same session in BOTH the train era and the test era. Team label is taken per
era from the traces' team field (so a rebrand, Kick Sauber -> Audi, keeps the
pair, with each era's own label recorded).

Evaluations:
  A cross-era:  train years 2023-2025, test 2026
  B within-era: train years 2023-2024, test 2025

Models (same train indices for all three, HistGradientBoosting, memory-bounded,
train subsample <=60k segments, stratified per driver):
  1. flat_all:         trace flattened, all 5 channels (135 values)
  2. flat_inputs_only: throttle + brake channels only (54 values)
  3. v2_descriptors:   physical corner descriptors from build_corner_features_v2

Metric: per-segment accuracy and per-LAP accuracy (mean segment probabilities
per lap, argmax). Pairs with <30 test laps are flagged, not dropped.
"""
import json, pathlib, glob, re, itertools, sys
import numpy as np
from collections import defaultdict
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_corner_features_v2 import descriptors as v2_descriptors

OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"
status = json.loads((OUT / "harvest_status.json").read_text())
year_of = {}
for k, v in status.items():
    m = re.match(r"(20\d\d)", str(v.get("label", "")))
    if m: year_of[k] = int(m.group(1))

EVALS = {
    "A_cross_era": {"train_years": (2023, 2024, 2025), "test_years": (2026,)},
    "B_within_era": {"train_years": (2023, 2024), "test_years": (2025,)},
}
MAX_TRAIN = 60000
SEED = 42

def load_all():
    Xs, ys, teams, laps, sess, yrs = [], [], [], [], [], []
    skipped = []
    for f in sorted(glob.glob(str(CACHE / "traces_*.npz"))):
        key = pathlib.Path(f).stem.split("_")[1]
        yr = year_of.get(key)
        z = np.load(f)
        if yr is None or "team" not in z.files:
            skipped.append(key); continue
        n = len(z["y"])
        Xs.append(z["X"]); ys.append(z["y"].astype(str)); teams.append(z["team"].astype(str))
        laps.append(z["lap"].astype(str)); sess.append(np.full(n, key)); yrs.append(np.full(n, yr))
    X = np.concatenate(Xs)
    meta = {"y": np.concatenate(ys), "team": np.concatenate(teams), "lap": np.concatenate(laps),
            "session": np.concatenate(sess), "year": np.concatenate(yrs)}
    print(f"loaded {len(X)} segments from {len(Xs)} files (skipped, no team field: {skipped})", flush=True)
    return X, meta

def qualifying_sessions(meta, years):
    """(session, team) -> set(drivers present), restricted to years."""
    m = np.isin(meta["year"], years)
    seen = defaultdict(set)
    for s, t, d in zip(meta["session"][m], meta["team"][m], meta["y"][m]):
        seen[(s, t)].add(d)
    return seen

def discover_pairs(meta, train_years, test_years):
    tr_seen = qualifying_sessions(meta, train_years)
    te_seen = qualifying_sessions(meta, test_years)
    def pairs_of(seen):
        out = defaultdict(set)  # pair -> {(session, team)}
        for st, ds in seen.items():
            for p in itertools.combinations(sorted(ds), 2):
                out[p].add(st)
        return out
    tr_pairs, te_pairs = pairs_of(tr_seen), pairs_of(te_seen)
    pairs = {}
    for p in sorted(set(tr_pairs) & set(te_pairs)):
        pairs[p] = {
            "train_sessions": sorted(tr_pairs[p]), "test_sessions": sorted(te_pairs[p]),
            "train_teams": sorted({t for _, t in tr_pairs[p]}), "test_teams": sorted({t for _, t in te_pairs[p]}),
        }
    return pairs

def select(meta, pair, sess_teams, years):
    st = set(sess_teams)
    m = (np.isin(meta["year"], years) & np.isin(meta["y"], list(pair)) &
         np.array([(s, t) in st for s, t in zip(meta["session"], meta["team"])]))
    return np.where(m)[0]

def stratified_cap(idx, y, cap, rng):
    if len(idx) <= cap: return idx
    per = cap // 2
    out = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        out.append(rng.choice(ci, size=min(per, len(ci)), replace=False))
    return np.sort(np.concatenate(out))

def evaluate(clf, Xte, yte, lapte):
    P = clf.predict_proba(Xte)
    classes = list(clf.classes_)
    pred = np.array(classes)[P.argmax(1)]
    seg_acc = float((pred == yte).mean())
    # per-lap: mean probabilities per lap
    lap_codes, inv = np.unique(lapte, return_inverse=True)
    sums = np.zeros((len(lap_codes), P.shape[1])); np.add.at(sums, inv, P)
    counts = np.bincount(inv).reshape(-1, 1)
    lap_pred = np.array(classes)[(sums / counts).argmax(1)]
    lap_true = np.array([yte[inv == i][0] for i in range(len(lap_codes))])
    lap_acc = float((lap_pred == lap_true).mean())
    per_driver = {}
    for c in classes:
        mm = lap_true == c
        per_driver[c] = {"laps": int(mm.sum()), "lap_acc": round(float((lap_pred[mm] == lap_true[mm]).mean()), 3)}
    return seg_acc, lap_acc, len(lap_codes), per_driver

def main():
    X, meta = load_all()
    y_all = meta["y"]
    results = {"method": {
        "chance": 0.5,
        "pair_rule": "both drivers present for same team in same session in both eras",
        "models": {"flat_all": "135 flattened trace values, all channels",
                   "flat_inputs_only": "54 values, throttle+brake channels only",
                   "v2_descriptors": "17 physical corner descriptors (build_corner_features_v2)"},
        "model_class": "HistGradientBoosting(max_iter=200, lr=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2=0.1)",
        "train_cap_segments": MAX_TRAIN,
        "segments_loaded": int(len(X)),
    }, "evaluations": {}}
    rng_master = np.random.RandomState(SEED)
    for ev_name, ev in EVALS.items():
        pairs = discover_pairs(meta, ev["train_years"], ev["test_years"])
        print(f"\n== {ev_name}: {len(pairs)} qualifying pairs ==", flush=True)
        ev_res = {}
        for pair, info in pairs.items():
            tr_idx = select(meta, pair, info["train_sessions"], ev["train_years"])
            te_idx = select(meta, pair, info["test_sessions"], ev["test_years"])
            rng = np.random.RandomState(SEED + sum(ord(ch) * (i + 1) for i, ch in enumerate("".join(pair))))
            tr_idx = stratified_cap(tr_idx, y_all, MAX_TRAIN, rng)
            ytr, yte = y_all[tr_idx], y_all[te_idx]
            print(f" {pair} train {len(tr_idx)} seg / test {len(te_idx)} seg "
                  f"(teams {info['train_teams']} -> {info['test_teams']})", flush=True)
            feats = {
                "flat_all": (X[tr_idx].reshape(len(tr_idx), -1), X[te_idx].reshape(len(te_idx), -1)),
                "flat_inputs_only": (X[tr_idx][:, :, [1, 2]].reshape(len(tr_idx), -1),
                                     X[te_idx][:, :, [1, 2]].reshape(len(te_idx), -1)),
                "v2_descriptors": (v2_descriptors(X[tr_idx].astype(np.float32)).values.astype(np.float32),
                                   v2_descriptors(X[te_idx].astype(np.float32)).values.astype(np.float32)),
            }
            pair_res = {"train_teams": info["train_teams"], "test_teams": info["test_teams"],
                        "train_sessions": len(info["train_sessions"]), "test_sessions": len(info["test_sessions"]),
                        "train_segments": int(len(tr_idx)), "test_segments": int(len(te_idx)), "models": {}}
            for mname, (Xtr, Xte) in feats.items():
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                                     min_samples_leaf=20, l2_regularization=0.1,
                                                     early_stopping=False, random_state=SEED)
                clf.fit(Xtr, ytr)
                seg_acc, lap_acc, n_laps, per_driver = evaluate(clf, Xte, yte, meta["lap"][te_idx])
                pair_res["models"][mname] = {"segment_acc": round(seg_acc, 4), "lap_acc": round(lap_acc, 4),
                                             "test_laps": int(n_laps), "per_driver_laps": per_driver,
                                             "small_sample_flag": bool(n_laps < 30)}
                print(f"    {mname}: seg {seg_acc:.1%} lap {lap_acc:.1%} ({n_laps} laps)", flush=True)
                del clf
            pair_res["test_laps"] = pair_res["models"]["flat_all"]["test_laps"]
            pair_res["small_sample_flag"] = pair_res["models"]["flat_all"]["small_sample_flag"]
            ev_res["/".join(pair)] = pair_res
        # means across pairs (unweighted) + lap-weighted
        means = {}
        for mname in ("flat_all", "flat_inputs_only", "v2_descriptors"):
            laps_w = [r["models"][mname]["lap_acc"] * r["test_laps"] for r in ev_res.values()]
            means[mname] = {
                "mean_segment_acc": round(float(np.mean([r["models"][mname]["segment_acc"] for r in ev_res.values()])), 4),
                "mean_lap_acc": round(float(np.mean([r["models"][mname]["lap_acc"] for r in ev_res.values()])), 4),
                "lap_weighted_acc": round(float(np.sum(laps_w) / np.sum([r["test_laps"] for r in ev_res.values()])), 4),
            }
        results["evaluations"][ev_name] = {"pairs": ev_res, "means": means,
                                           "n_pairs": len(ev_res), "total_test_laps": int(sum(r["test_laps"] for r in ev_res.values()))}
        print(f" {ev_name} means: " + ", ".join(f"{k} lap {v['mean_lap_acc']:.1%}" for k, v in means.items()), flush=True)
    (OUT / "teammate_benchmark_results.json").write_text(json.dumps(results, indent=2))
    print("\nsaved teammate_benchmark_results.json", flush=True)

if __name__ == "__main__":
    main()
