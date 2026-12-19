"""Expand driver-fingerprint dataset beyond Abu Dhabi 2026 Qualifying.

Pulls additional Qualifying sessions from OpenF1 (free historical, no key),
extracts the SAME per-lap features as train_fingerprint.py, caches each
session's features in cache/ so a rate-limit/interruption can resume.
Requests spaced 2.1s (~30/min free tier); on HTTP 429 backs off 30s/60s/120s
and, if a session still fails, skips it instead of hammering the API.
"""
import json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = "https://api.openf1.org/v1"
OUT = Path(__file__).parent
CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)

# session_key, year, circuit label  (Abu Dhabi 2026 = 11432 already done, added from lap_features.csv)
SESSIONS = [
    (9908,  2025, "Monza"),
    (9943,  2025, "Silverstone"),
    (9935,  2025, "Spa-Francorchamps"),
    (11249, 2026, "Suzuka"),
    (11384, 2026, "Singapore"),
]

def get(path, **params):
    for attempt, wait in enumerate((0, 30, 60, 120)):
        if wait: print(f"  backoff {wait}s (attempt {attempt})", flush=True); time.sleep(wait)
        time.sleep(2.1)
        try:
            r = requests.get(f"{BASE}/{path}", params=params, timeout=90)
        except requests.RequestException as e:
            print(f"  request error {e}, retrying", flush=True); continue
        if r.status_code == 429:
            print("  429 rate-limited", flush=True); continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"OpenF1 kept failing for {path} {params}")

def extract(session_key):
    meta_file = CACHE / f"meta_{session_key}.json"
    feat_file = CACHE / f"features_{session_key}.csv"
    if feat_file.exists() and meta_file.exists():
        print(f"session {session_key}: cached, skipping pull", flush=True)
        return pd.read_csv(feat_file), json.loads(meta_file.read_text())
    drivers = {d["driver_number"]: d for d in get("drivers", session_key=session_key)}
    laps = pd.DataFrame(get("laps", session_key=session_key))
    laps = laps.dropna(subset=["lap_duration", "date_start"])
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    best = laps["lap_duration"].min()
    laps = laps[(laps["lap_duration"] < best * 1.07) & (~laps["is_pit_out_lap"].fillna(False))]
    print(f"session {session_key}: drivers={len(drivers)} usable laps={len(laps)} best={best:.3f}s", flush=True)
    rows, total_samples, deltas = [], 0, []
    for num, grp in laps.groupby("driver_number"):
        try:
            car = pd.DataFrame(get("car_data", session_key=session_key, driver_number=int(num)))
        except Exception as e:
            print(f"  driver {num}: car_data failed ({e}), skipping driver", flush=True); continue
        if car.empty: continue
        car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601")
        total_samples += len(car)
        deltas += car["date"].diff().dt.total_seconds().dropna().tolist()
        for _, lap in grp.iterrows():
            t0 = lap["date_start"]; t1 = t0 + pd.Timedelta(seconds=float(lap["lap_duration"]))
            seg = car[(car["date"] >= t0) & (car["date"] < t1)]
            if len(seg) < 100: continue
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
    df.to_csv(feat_file, index=False)
    meta = {"telemetry_samples_total": int(total_samples),
            "median_sample_interval_s": round(float(np.median(deltas)), 3) if deltas else None,
            "laps_used": int(len(df))}
    meta_file.write_text(json.dumps(meta, indent=2))
    return df, meta

def main():
    frames, session_info = [], []
    # Baseline: Abu Dhabi 2026 Qualifying, already extracted
    base = pd.read_csv(OUT / "lap_features.csv")
    base["session_key"], base["year"], base["circuit"] = 11432, 2026, "Yas Marina (Abu Dhabi)"
    base["session"] = "2026 Yas Marina (Abu Dhabi) Qualifying"
    frames.append(base)
    base_meta = json.loads((OUT / "fingerprint_results.json").read_text())
    session_info.append({"session_key": 11432, "year": 2026, "circuit": "Yas Marina (Abu Dhabi)",
                         "laps_used": int(len(base)), "telemetry_samples_total": base_meta["telemetry_samples_total"],
                         "median_sample_interval_s": base_meta["median_sample_interval_s"], "status": "pre-existing"})
    for key, year, circuit in SESSIONS:
        try:
            df, meta = extract(key)
        except Exception as e:
            print(f"session {key} ({circuit}): SKIPPED after retries: {e}", flush=True)
            session_info.append({"session_key": key, "year": year, "circuit": circuit, "status": f"skipped: {e}"})
            continue
        df["session_key"], df["year"], df["circuit"] = key, year, circuit
        df["session"] = f"{year} {circuit} Qualifying"
        frames.append(df)
        session_info.append({"session_key": key, "year": year, "circuit": circuit,
                             "laps_used": int(len(df)), "telemetry_samples_total": meta["telemetry_samples_total"],
                             "median_sample_interval_s": meta["median_sample_interval_s"], "status": "pulled"})
        print(f"session {key} ({circuit}): {len(df)} laps, {meta['telemetry_samples_total']} samples", flush=True)
    multi = pd.concat(frames, ignore_index=True)
    multi.to_csv(OUT / "lap_features_multi.csv", index=False)
    (CACHE / "sessions_pulled.json").write_text(json.dumps(session_info, indent=2))
    print(f"\nTOTAL: {len(multi)} laps, {multi.session_key.nunique()} sessions, "
          f"{sum(s.get('telemetry_samples_total',0) for s in session_info)} telemetry samples")
    print(multi.groupby(["session", "driver"]).size().groupby("session").agg(["count", "sum"]))

if __name__ == "__main__":
    main()
