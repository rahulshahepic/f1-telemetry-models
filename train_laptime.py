#!/usr/bin/env python3
"""
F1 Model 1: lap-time + tyre degradation, from OpenF1 (open, no key, no account)
Session: 2025 Italian GP, Monza, Race - session_key 9912
Data: /laps, /stints, /weather from https://api.openf1.org/v1
Task: predict lap_duration from tyre compound, tyre age, stint, lap number,
      sector durations, weather. Chronological-by-driver split is wrong for
      racing, so split is by lap number blocks per driver (hold out last 20% of race).
Run: ../gold-model-training/.venv/bin/python train_laptime.py
"""
import json, pathlib, urllib.request, urllib.parse
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

OUT = pathlib.Path(__file__).parent
BASE = "https://api.openf1.org/v1"
SESSION = 9912

def get(path, **params):
    q = urllib.parse.urlencode({"session_key": SESSION, **params})
    req = urllib.request.Request(f"{BASE}{path}?{q}", headers={"User-Agent": "f1-model-training/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def main():
    laps = pd.DataFrame(get("/laps"))
    stints = pd.DataFrame(get("/stints"))
    weather = pd.DataFrame(get("/weather"))
    print(f"Laps: {len(laps)} rows, {laps.driver_number.nunique()} drivers")
    print(f"Stints: {len(stints)} rows | compounds: {sorted(stints.compound.dropna().unique())}")
    print(f"Weather rows: {len(weather)} | track temp mean {weather.track_temperature.mean():.1f}C, air {weather.air_temperature.mean():.1f}C")

    # Merge stint info onto laps: lap falls in [lap_start, lap_end] for that driver
    laps = laps.merge(stints[["driver_number", "stint_number", "compound", "lap_start", "lap_end", "tyre_age_at_start"]],
                      on="driver_number", how="left")
    laps = laps[(laps.lap_number >= laps.lap_start) & (laps.lap_number <= laps.lap_end)].copy()
    laps["tyre_age"] = laps["tyre_age_at_start"] + (laps.lap_number - laps.lap_start)
    laps["track_temperature"] = weather.track_temperature.mean()
    laps["air_temperature"] = weather.air_temperature.mean()

    # Clean racing laps only: no pit in/out, duration present and plausible for Monza (70-100s)
    d = laps.dropna(subset=["duration_sector_1", "duration_sector_2", "duration_sector_3", "lap_duration"])
    d = d[(d.lap_duration > 70) & (d.lap_duration < 100) & (d.is_pit_out_lap == False)].copy()
    print(f"Clean laps for modelling: {len(d)}")
    d.to_csv(OUT / "monza_2025_laps.csv", index=False)

    feats_base = ["lap_number", "tyre_age", "stint_number", "track_temperature", "air_temperature"]
    X = pd.get_dummies(d[feats_base + ["compound", "driver_number"]].astype({"driver_number": str}), columns=["compound", "driver_number"])
    y = d["lap_duration"]
    # Hold out the final 20% of laps by lap_number (late-race = the test)
    cutoff = d.lap_number.quantile(0.8)
    tr, te = d.lap_number <= cutoff, d.lap_number > cutoff
    print(f"Train {tr.sum()} laps (<= lap {cutoff:.0f}) | Test {te.sum()} laps")

    def report(name, pred):
        mae = mean_absolute_error(y[te], pred); rmse = mean_squared_error(y[te], pred) ** 0.5
        print(f"{name:28s} MAE {mae:.3f}s  RMSE {rmse:.3f}s")
        return {"model": name, "mae_s": round(float(mae), 3), "rmse_s": round(float(rmse), 3)}

    results = []
    results.append(report("Baseline (train median)", np.full(te.sum(), y[tr].median())))
    for name, model in [("RandomForest", RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=3, n_jobs=-1, random_state=42)),
                        ("HistGradientBoosting", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=None, random_state=42))]:
        model.fit(X[tr], y[tr]); results.append(report(name, model.predict(X[te])))

    # Tyre degradation: median lap-time delta vs fresh tyre, by compound, from the data itself
    deg = d[d.lap_number > 5].groupby(["compound", pd.cut(d["tyre_age"], [0,5,10,15,20,30,60])], observed=True)["lap_duration"].median().round(3)
    print("\nMedian lap time by compound x tyre age (s):")
    print(deg.to_string())

    # Sector model: predict lap from sectors is trivial, instead show sector shares
    print(f"\nSector means: S1 {d.duration_sector_1.mean():.2f}s  S2 {d.duration_sector_2.mean():.2f}s  S3 {d.duration_sector_3.mean():.2f}s")
    summary = {"session": "2025 Monza Race (OpenF1 9912)", "clean_laps": int(len(d)), "results_no_sectors": results,
               "note": "Features exclude sector times on purpose - sectors sum to the lap, that would be leakage."}
    (OUT / "laptime_results.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved: monza_2025_laps.csv, laptime_results.json")
    print("Leakage note: sector durations were NOT used as features, they sum to the target.")

if __name__ == "__main__":
    main()
