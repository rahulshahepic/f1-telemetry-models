"""F1 telemetry proof-of-pipeline: OpenF1 historical (free, no key).

Pulls one qualifying session, aggregates per-lap driver-input features
(throttle / brake / gear / RPM / speed) and trains a driver-fingerprint
classifier. Honest caveat printed at the end: car performance leaks in
via top speed, so this is a pipeline proof, not a style verdict.
Requests are spaced 2.1s to stay inside the free tier (~30/min).
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

BASE = "https://api.openf1.org/v1"
SESSION = 11432  # Abu Dhabi 2026 Qualifying
OUT = Path(__file__).parent

def get(path, **params):
    time.sleep(2.1)
    r = requests.get(f"{BASE}/{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()

drivers = {d["driver_number"]: d for d in get("drivers", session_key=SESSION)}
laps = pd.DataFrame(get("laps", session_key=SESSION))
laps = laps.dropna(subset=["lap_duration", "date_start"])
laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
best = laps["lap_duration"].min()
# Flying-ish laps only: within 7% of session best, not pit-out
laps = laps[(laps["lap_duration"] < best * 1.07) & (~laps["is_pit_out_lap"].fillna(False))]
print(f"drivers={len(drivers)} usable laps={len(laps)} best={best:.3f}s")

rows, raw_counts, deltas = [], {}, []
for num, grp in laps.groupby("driver_number"):
    car = pd.DataFrame(get("car_data", session_key=SESSION, driver_number=int(num)))
    if car.empty:
        continue
    car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601")
    raw_counts[int(num)] = len(car)
    deltas += car["date"].diff().dt.total_seconds().dropna().tolist()
    for _, lap in grp.iterrows():
        t0 = lap["date_start"]
        t1 = t0 + pd.Timedelta(seconds=float(lap["lap_duration"]))
        seg = car[(car["date"] >= t0) & (car["date"] < t1)]
        if len(seg) < 100:
            continue
        thr, brk = seg["throttle"].clip(0, 100), seg["brake"].clip(0, 100)
        row = {
            "driver": drivers.get(num, {}).get("name_acronym", str(num)),
            "team": drivers.get(num, {}).get("team_name", "?"),
            "lap": int(lap["lap_number"]), "lap_time": float(lap["lap_duration"]),
            "n_samples": len(seg),
            "speed_max": seg["speed"].max(), "speed_mean": seg["speed"].mean(),
            "speed_p10": seg["speed"].quantile(.1), "speed_p50": seg["speed"].quantile(.5),
            "rpm_mean": seg["rpm"].mean(), "rpm_max": seg["rpm"].max(),
            "full_throttle_pct": (thr >= 98).mean() * 100,
            "part_throttle_pct": ((thr > 5) & (thr < 98)).mean() * 100,
            "coast_pct": ((thr <= 5) & (brk == 0)).mean() * 100,
            "brake_pct": (brk > 0).mean() * 100,
            "throttle_mean": thr.mean(),
            "shifts": int((seg["n_gear"].diff().fillna(0) != 0).sum()),
            "gear_mean": seg["n_gear"].mean(),
        }
        for g in range(1, 9):
            row[f"gear{g}_pct"] = (seg["n_gear"] == g).mean() * 100
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / "lap_features.csv", index=False)
feat = [c for c in df.columns if c not in ("driver", "team", "lap", "lap_time", "n_samples")]
X, y = df[feat].fillna(0), df["driver"]
counts = y.value_counts()
keep = counts[counts >= 3].index
X, y = X[y.isin(keep)], y[y.isin(keep)]
cv = StratifiedKFold(3, shuffle=True, random_state=7)
scores = cross_val_score(RandomForestClassifier(300, random_state=7, n_jobs=-1), X, y, cv=cv)
# Input-only model: drop speed/rpm (car performance), keep pedals + gears
input_feat = [c for c in feat if not c.startswith(("speed", "rpm"))]
scores_in = cross_val_score(RandomForestClassifier(300, random_state=7, n_jobs=-1),
                            X[input_feat], y, cv=cv)
result = {
    "session": "Abu Dhabi 2026 Qualifying (OpenF1 session 11432)",
    "drivers_with_laps": int(df["driver"].nunique()),
    "laps_used": int(len(df)),
    "telemetry_samples_total": int(sum(raw_counts.values())),
    "median_sample_interval_s": round(float(np.median(deltas)), 3),
    "samples_per_lap_median": int(df["n_samples"].median()),
    "driver_id_accuracy_all_features": round(float(scores.mean()), 3),
    "driver_id_accuracy_inputs_only": round(float(scores_in.mean()), 3),
    "chance": round(1 / y.nunique(), 3),
    "classes": int(y.nunique()),
}
(OUT / "results.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
print(df.groupby(["team", "driver"]).size().to_string())
