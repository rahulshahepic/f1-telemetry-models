#!/usr/bin/env python3
"""
Corner features v3 training.
Per segment: v2 trace descriptors (physics from the trace itself)
  + corner geometry (radius_m, direction, elevation_change_m, corner_length_m)
    joined on (session_key, corner_index) - index is a JOIN KEY ONLY
  + lap context (compound 1-hot, tyre_age, air/track temp, lap_number,
    session_type 1-hot) joined on (session_key, driver_number, lap_number).
Split: train 2023-2025, test 2026, drivers common to both.
Model: HistGradientBoosting (handles NaN geo/context natively, memory-light).
Ablation: identical HGB + split trained on v2 descriptors ONLY, so the
enrichment delta is measured against the same model class, not v2's RF.
Metrics: per-segment accuracy + per-lap-vote (mean segment probs per lap).
Permutation importance on a 20k test subsample for the full model.
"""
import json, pathlib, glob, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"
sys.path.insert(0, str(OUT))
from build_corner_features_v2 import descriptors, year_of

V2_FEATS = ["entry_speed", "min_speed", "exit_speed", "drop_ratio", "speed_drop",
            "brake_duration", "brake_distance_m", "window_distance_m", "max_decel",
            "max_accel", "time_to_min", "coast_gap", "throttle_pickup", "gear_min",
            "gear_entry", "rpm_at_min", "min_speed_band"]
GEO_FEATS = ["radius_m", "direction", "elevation_change_m", "corner_length_m"]
CTX_NUM = ["tyre_age", "air_temperature", "track_temperature", "lap_number"]

def build_frame():
    frames, geo_cov, ctx_cov, seg_tot = [], 0, 0, 0
    for f in sorted(glob.glob(str(CACHE / "traces_*.npz"))):
        key = pathlib.Path(f).stem.split("_")[1]
        yr = year_of.get(key)
        if yr is None: continue
        z = np.load(f)
        F = descriptors(z["X"].astype(np.float32))
        lap_parts = pd.Series(z["lap"]).str.split("-", expand=True)
        F["session_key"] = int(key); F["driver_number"] = lap_parts[1].astype(int)
        F["lap_number"] = lap_parts[2].astype(int); F["corner_index"] = z["corner"]
        F["driver"] = z["y"]; F["lap_id"] = z["lap"]; F["year"] = yr
        gf, cf = CACHE / f"corner_geo_{key}.csv", CACHE / f"lap_ctx_{key}.csv"
        if gf.exists():
            g = pd.read_csv(gf)
            if len(g):
                F = F.merge(g[["corner_index"] + GEO_FEATS], on="corner_index", how="left", suffixes=("", "_g"))
                geo_cov += int(F["radius_m"].notna().sum())
            else:
                for c in GEO_FEATS: F[c] = np.nan
        else:
            for c in GEO_FEATS: F[c] = np.nan
        if cf.exists():
            c = pd.read_csv(cf)
            F = F.merge(c[["driver_number", "lap_number", "compound", "tyre_age",
                           "air_temperature", "track_temperature", "session_type"]],
                        on=["driver_number", "lap_number"], how="left")
            ctx_cov += int(F["compound"].notna().sum())
        else:
            F["compound"] = None; F["session_type"] = None
            for c in ["tyre_age", "air_temperature", "track_temperature"]: F[c] = np.nan
        seg_tot += len(F)
        frames.append(F)
        del z, F
    d = pd.concat(frames, ignore_index=True)
    print(f"segments {seg_tot}; geo coverage {geo_cov / seg_tot:.1%}, ctx coverage {ctx_cov / seg_tot:.1%}", flush=True)
    return d

def prep(d, feats_extra):
    X = d[V2_FEATS + feats_extra].copy()
    for col in ("compound", "session_type"):
        if col in feats_extra or col in X.columns: pass
    return X

def run(d, feature_cols, label, train_idx, test_mask, classes):
    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.08, max_leaf_nodes=63,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=42)
    clf.fit(d.loc[train_idx, feature_cols], d.loc[train_idx, "driver"])
    te = d[test_mask]
    P = clf.predict_proba(te[feature_cols])
    seg_acc = float((clf.classes_[P.argmax(1)] == te.driver.values).mean())
    dfp = pd.DataFrame(P); dfp["lap"] = te.lap_id.values; dfp["y"] = te.driver.values
    lap_pred = dfp.groupby("lap")[list(range(P.shape[1]))].mean()
    lap_true = dfp.groupby("lap")["y"].first()
    lap_acc = float((clf.classes_[lap_pred.values.argmax(1)] == lap_true.values).mean())
    print(f"{label}: segment {seg_acc:.1%} | lap-vote {lap_acc:.1%} ({len(lap_true)} laps) in {time.time()-t0:.0f}s", flush=True)
    return clf, seg_acc, lap_acc, int(len(lap_true))

def main():
    d = build_frame()
    # one-hots for context categoricals
    for col, prefix in (("compound", "cmp"), ("session_type", "stype")):
        oh = pd.get_dummies(d[col].fillna("NONE"), prefix=prefix, dtype=np.float32)
        d = pd.concat([d, oh], axis=1)
    oh_cols = [c for c in d.columns if c.startswith(("cmp_", "stype_"))]
    v3_feats = V2_FEATS + GEO_FEATS + CTX_NUM + oh_cols
    tr_pool = d[d.year <= 2025]; te_mask_full = d.year == 2026
    common = sorted(set(tr_pool.driver) & set(d[te_mask_full].driver))
    keep = d.driver.isin(common)
    d = d[keep].reset_index(drop=True)
    test_mask = d.year == 2026
    rng = np.random.RandomState(42)
    pool_idx = d.index[(d.year <= 2025)].values
    train_idx = rng.choice(pool_idx, size=min(150000, len(pool_idx)), replace=False)
    print(f"drivers {len(common)} chance {1/len(common):.2%}; train {len(train_idx)} of {len(pool_idx)}; test {int(test_mask.sum())}", flush=True)

    clf3, seg3, lap3, nlaps = run(d, v3_feats, "v3 FULL (desc+geo+ctx)", train_idx, test_mask, common)
    _, seg_ab, lap_ab, _ = run(d, V2_FEATS, "ablation (v2 desc only, same HGB)", train_idx, test_mask, common)

    te = d[test_mask]
    sub = te.iloc[rng.choice(len(te), size=min(20000, len(te)), replace=False)]
    pi = permutation_importance(clf3, sub[v3_feats], sub.driver, n_repeats=3, random_state=1, n_jobs=2)
    imp = pd.Series(pi.importances_mean, index=v3_feats).sort_values(ascending=False)
    print("top permutation importances:", ", ".join(f"{k}={v:.3f}" for k, v in imp.head(10).items()), flush=True)

    v2_json = OUT / "corner_features_v2_results.json"
    v2_res = json.loads(v2_json.read_text()) if v2_json.exists() else None
    res = {
        "drivers": len(common), "driver_list": common, "chance": round(1 / len(common), 4),
        "train_subsample": int(len(train_idx)), "train_pool": int(len(pool_idx)),
        "test_segments": int(test_mask.sum()), "test_laps": nlaps,
        "v3_full": {"segment_acc": round(seg3, 4), "lap_acc": round(lap3, 4)},
        "ablation_v2desc_same_model": {"segment_acc": round(seg_ab, 4), "lap_acc": round(lap_ab, 4)},
        "v2_randomforest_descriptors_only": ({"segment_acc": v2_res["test_2026_segment_acc"],
                                              "lap_acc": v2_res["test_2026_lap_acc"]} if v2_res else "still running when v3 trained"),
        "compare_flat_trace_RF_2026": {"segment_acc": 0.147, "lap_acc": 0.213},
        "compare_transformer_2026": {"segment_acc": 0.085, "lap_acc": 0.100},
        "permutation_importance": {k: round(float(v), 4) for k, v in imp.items()},
        "features": v3_feats,
    }
    (OUT / "corner_features_v3_results.json").write_text(json.dumps(res, indent=2))
    print("saved corner_features_v3_results.json")

if __name__ == "__main__":
    main()
