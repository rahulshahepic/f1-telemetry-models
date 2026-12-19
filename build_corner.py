#!/usr/bin/env python3
"""
Corner-segment driver fingerprint, local CPU prototype.
Session: 2025 Monza Qualifying (OpenF1 9908) - few, clear braking zones.
Method:
- Pull laps + car_data once per driver (OpenF1, free, 2.1s spacing)
- Per flying lap, resample telemetry to 4 Hz
- Corner segment = a braking event: brake 0->on at speed > 120 km/h.
  Window: brake onset -0.5s to +6s. Segments numbered in lap order (corner index).
- Per-segment features: entry speed, min speed, brake duration, time to min speed,
  coast gap (brake off -> throttle back over 50%), throttle pickup time (to 95%),
  gear at min speed, rpm at min, exit speed at window end.
- Tests:
  1. All-driver ID from segments, GroupKFold by lap (segments of one lap never split)
  2. Teammate-only binary, inputs only, grouped by lap
  3. Same-corner only: for each corner index with enough data, teammate/all-driver score
     -> this is the honest 'same corner, same car' test the whole-lap model failed.
"""
import json, time, pathlib
import numpy as np, pandas as pd, requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score, StratifiedGroupKFold

BASE = "https://api.openf1.org/v1"; SESSION = 9908; OUT = pathlib.Path(__file__).parent

def get(path, **params):
    time.sleep(2.1)
    r = requests.get(f"{BASE}/{path}", params=params, timeout=90); r.raise_for_status(); return r.json()

def main():
    drivers = {d["driver_number"]: d for d in get("drivers", session_key=SESSION)}
    laps = pd.DataFrame(get("laps", session_key=SESSION)).dropna(subset=["lap_duration", "date_start"])
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    best = laps.lap_duration.min()
    laps = laps[(laps.lap_duration < best * 1.05) & (~laps.is_pit_out_lap.fillna(False))]
    print(f"usable flying laps: {len(laps)} best {best:.3f}s", flush=True)

    segs = []
    for num, grp in laps.groupby("driver_number"):
        car = pd.DataFrame(get("car_data", session_key=SESSION, driver_number=int(num)))
        if car.empty: continue
        car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601")
        car = car.sort_values("date")
        for _, lap in grp.iterrows():
            t0, t1 = lap["date_start"], lap["date_start"] + pd.Timedelta(seconds=float(lap["lap_duration"]))
            s = car[(car.date >= t0) & (car.date < t1)].copy()
            if len(s) < 150: continue
            s["t"] = (s.date - t0).dt.total_seconds()
            grid = np.arange(0, float(lap["lap_duration"]), 0.25)
            s = s.set_index("t")[["speed", "throttle", "rpm", "n_gear", "brake"]]
            s = s.reindex(s.index.union(grid)).sort_index()
            s = s.interpolate(limit_direction="both").reindex(grid)
            s["brake"] = (s["brake"] > 50).astype(int)  # OpenF1 brake is 0 / ~100, not a pressure channel
            brake_on = (s.brake > 0) & (s.brake.shift(1).fillna(0) == 0)
            starts = s.index[brake_on & (s.speed > 120)]
            ci = 0
            last = -10
            for st in starts:
                if st - last < 4: continue
                last = st; ci += 1
                w = s[(s.index >= st - 0.5) & (s.index <= st + 6)]
                if len(w) < 16: continue
                imin = w.speed.idxmin()
                after_brake = w[(w.index > imin)]
                brake_off = w[w.brake == 0]; brake_off = brake_off[brake_off.index > st]
                thr_back = after_brake[after_brake.throttle > 50]
                thr_full = after_brake[after_brake.throttle > 95]
                segs.append({
                    "driver": drivers.get(num, {}).get("name_acronym", str(num)),
                    "team": drivers.get(num, {}).get("team_name", "?"),
                    "lap_id": f"{num}-{int(lap.lap_number)}", "corner": ci,
                    "entry_speed": float(w.speed.iloc[0]), "min_speed": float(w.speed.min()),
                    "brake_duration": float(w.brake.sum() * 0.25),
                    "time_to_min": float(imin - st),
                    "coast_gap": float((thr_back.index[0] - brake_off.index[0]) if len(thr_back) and len(brake_off) else 0.0),
                    "throttle_pickup": float((thr_full.index[0] - imin) if len(thr_full) else 6.0),
                    "gear_min": float(w.loc[imin, "n_gear"]), "rpm_min": float(w.loc[imin, "rpm"]),
                    "exit_speed": float(w.speed.iloc[-1]),
                    "speed_drop": float(w.speed.iloc[0] - w.speed.min()),
                })
    d = pd.DataFrame(segs)
    d.to_csv(OUT / "corner_segments.csv", index=False)
    print(f"corner segments: {len(d)} from {d.lap_id.nunique()} laps, corners/lap ~{d.groupby('lap_id').size().median():.0f}, drivers {d.driver.nunique()}")
    feats = ["corner", "entry_speed", "min_speed", "brake_duration", "time_to_min", "coast_gap", "throttle_pickup", "gear_min", "rpm_min", "exit_speed", "speed_drop"]
    inputs = ["corner", "brake_duration", "time_to_min", "coast_gap", "throttle_pickup", "gear_min"]  # no speed/rpm magnitudes
    X = pd.get_dummies(d[feats], columns=["corner"]); Xi = pd.get_dummies(d[inputs], columns=["corner"])
    y = d.driver
    gkf = StratifiedGroupKFold(3, shuffle=True, random_state=1)
    acc_all = cross_val_score(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42), X, y, cv=gkf, groups=d.lap_id).mean()
    acc_in = cross_val_score(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42), Xi, y, cv=gkf, groups=d.lap_id).mean()
    print(f"ALL-DRIVER segments: all-features {acc_all:.1%} | inputs-only {acc_in:.1%} | chance {1/y.nunique():.1%} ({y.nunique()} drivers)")

    team_res = {}
    for team, g in d.groupby("team"):
        dr = g.driver.unique()
        if len(dr) != 2 or g.groupby("driver").size().min() < 30: continue
        yy = (g.driver == dr[0]).astype(int)
        a = cross_val_score(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
                            pd.get_dummies(g[inputs], columns=["corner"]), yy, cv=StratifiedGroupKFold(3, shuffle=True, random_state=1), groups=g.lap_id).mean()
        team_res[team] = {"pair": list(dr), "segments": int(len(g)), "inputs_only_accuracy": round(float(a), 3)}
        print(f"TEAM {team:16s} {' vs '.join(dr)}  segs {len(g):4d}  inputs-only {a:.1%}")

    res = {"session": "2025 Monza Qualifying (OpenF1 9908)", "segments": int(len(d)), "laps": int(d.lap_id.nunique()),
           "drivers": int(y.nunique()), "all_driver_all_features": round(float(acc_all), 3),
           "all_driver_inputs_only": round(float(acc_in), 3), "chance": round(1 / y.nunique(), 3), "teammates": team_res}
    (OUT / "corner_results.json").write_text(json.dumps(res, indent=2))
    print("saved corner_segments.csv, corner_results.json")

if __name__ == "__main__":
    main()
