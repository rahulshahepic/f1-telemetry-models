#!/usr/bin/env python3
"""
Structured per-lap corner fingerprint + leave-one-session-out (LOSO) test.
Circuits: Monza Qualifying only - same corners, different sessions/years.
Sessions: 2025 (9908, train), 2024 (9586) and 2026 (11357) as held-out tests.
Per lap: corners 1..6 in braking order, each with segment features, flattened
into one structured vector. Two feature sets:
  all:    every segment feature incl. speeds/RPM
  inputs: brake duration, time to min, coast gap, throttle pickup, gear at min
Tests: train on 2025 -> test on 2024, test on 2026 (drivers common to both),
       plus within-2025 CV sanity. Segments cached per session in cache/.
"""
import json, time, pathlib
import numpy as np, pandas as pd, requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

BASE = "https://api.openf1.org/v1"; OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)
SESSIONS = {2025: 9908, 2024: 9586, 2026: 11357}
SEG_FEATS = ["entry_speed", "min_speed", "brake_duration", "time_to_min", "coast_gap", "throttle_pickup", "gear_min", "rpm_min", "exit_speed", "speed_drop"]
INPUT_FEATS = ["brake_duration", "time_to_min", "coast_gap", "throttle_pickup", "gear_min"]

def get(path, **params):
    for attempt in range(4):
        time.sleep(2.1)
        r = requests.get(f"{BASE}/{path}", params=params, timeout=90)
        if r.status_code == 429: time.sleep(30 * (attempt + 1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError(path)

def extract(session_key):
    f = CACHE / f"segments_{session_key}.csv"
    if f.exists(): return pd.read_csv(f)
    drivers = {d["driver_number"]: d for d in get("drivers", session_key=session_key)}
    laps = pd.DataFrame(get("laps", session_key=session_key)).dropna(subset=["lap_duration", "date_start"])
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    best = laps.lap_duration.min()
    laps = laps[(laps.lap_duration < best * 1.05) & (~laps.is_pit_out_lap.fillna(False))]
    segs = []
    for num, grp in laps.groupby("driver_number"):
        try: car = pd.DataFrame(get("car_data", session_key=session_key, driver_number=int(num)))
        except Exception: continue
        if car.empty: continue
        car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601"); car = car.sort_values("date")
        for _, lap in grp.iterrows():
            t0 = lap["date_start"]; dur = float(lap["lap_duration"])
            s = car[(car.date >= t0) & (car.date < t0 + pd.Timedelta(seconds=dur))].copy()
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
                w = s[(s.index >= st - 0.5) & (s.index <= st + 6)]
                if len(w) < 16: continue
                imin = w.speed.idxmin()
                brake_off = w[(w.brake == 0) & (w.index > st)]
                thr_back = w[(w.index > imin) & (w.throttle > 50)]
                thr_full = w[(w.index > imin) & (w.throttle > 95)]
                segs.append({"driver": drivers.get(num, {}).get("name_acronym", str(num)),
                             "team": drivers.get(num, {}).get("team_name", "?"),
                             "lap_id": f"{session_key}-{num}-{int(lap.lap_number)}", "corner": ci,
                             "entry_speed": float(w.speed.iloc[0]), "min_speed": float(w.speed.min()),
                             "brake_duration": float(w.brake.sum() * 0.25), "time_to_min": float(imin - st),
                             "coast_gap": float((thr_back.index[0] - brake_off.index[0]) if len(thr_back) and len(brake_off) else 0.0),
                             "throttle_pickup": float((thr_full.index[0] - imin) if len(thr_full) else 6.0),
                             "gear_min": float(w.loc[imin, "n_gear"]), "rpm_min": float(w.loc[imin, "rpm"]),
                             "exit_speed": float(w.speed.iloc[-1]), "speed_drop": float(w.speed.iloc[0] - w.speed.min())})
    d = pd.DataFrame(segs); d.to_csv(f, index=False)
    print(f"session {session_key}: {len(d)} segments, {d.lap_id.nunique()} laps", flush=True)
    return d

def structured(segs, feats):
    rows = {}
    for lap_id, g in segs.groupby("lap_id"):
        row = {"driver": g.driver.iloc[0], "team": g.team.iloc[0]}
        for c in range(1, 7):
            seg = g[g.corner == c]
            for ft in feats:
                row[f"c{c}_{ft}"] = float(seg[ft].iloc[0]) if len(seg) else np.nan
        rows[lap_id] = row
    return pd.DataFrame(rows.values())

def run(feats, label, data):
    tr = data[2025]; common = set(tr.driver)
    for yr in (2024, 2026): common &= set(data[yr].driver)
    cols = [c for c in tr.columns if c.startswith("c")]
    med = tr[cols].median()
    def prep(df): return df[df.driver.isin(common)], df[df.driver.isin(common)][cols].fillna(med)
    ytr_df, Xtr = prep(tr); res = {}
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=42).fit(Xtr, ytr_df.driver)
    cv = cross_val_score(RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=42), Xtr, ytr_df.driver,
                         cv=StratifiedKFold(3, shuffle=True, random_state=1)).mean()
    res["within_2025_cv"] = round(float(cv), 3)
    for yr in (2024, 2026):
        yte_df, Xte = prep(data[yr])
        acc = (clf.predict(Xte) == yte_df.driver.values).mean()
        res[f"train2025_test{yr}"] = {"accuracy": round(float(acc), 3), "laps": int(len(yte_df))}
    res["common_drivers"] = sorted(common); res["chance"] = round(1 / len(common), 3)
    print(f"{label}: within-2025 CV {cv:.1%} | ->2024 {res['train2025_test2024']['accuracy']:.1%} | ->2026 {res['train2025_test2026']['accuracy']:.1%} | chance {res['chance']:.1%} ({len(common)} drivers)")
    return res

def main():
    segs = {yr: extract(k) for yr, k in SESSIONS.items()}
    out = {}
    for feats, label in [(SEG_FEATS, "all"), (INPUT_FEATS, "inputs")]:
        data = {yr: structured(s, feats) for yr, s in segs.items()}
        out[label] = run(feats, label, data)
    (OUT / "corner_loso_results.json").write_text(json.dumps(out, indent=2))
    print("saved corner_loso_results.json")

if __name__ == "__main__":
    main()
