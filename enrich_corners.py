#!/usr/bin/env python3
"""
Corner features v3 enrichment pull (OpenF1, free, no key, 2.1s spacing, 429 backoff).
Per harvested session, cached + resumable:
  cache/corner_geo_<session>.csv - one row per (session, corner_index):
      radius_m, direction (+1/-1 heading-rate sign), elevation_change_m,
      corner_length_m, min_speed_ref, scale_m_per_unit, lap_distance_m
    Geometry from /location + /car_data of ONE reference lap: the fastest
    valid lap of its driver. Corner windows match the harvest's braking
    segments (brake onset >120 km/h, window onset-0.5s..+6.0s, 4 Hz grid).
    Corner index is a JOIN KEY ONLY, never a model feature.
  cache/lap_ctx_<session>.csv - one row per (driver_number, lap_number):
      compound, tyre_age, stint_number, air_temperature, track_temperature,
      lap_number, session_type, year
    From /laps + /stints + /weather.
Failures are recorded in enrich_status.json and never block other sessions.
Usage: python enrich_corners.py [--limit N] [--only 9908,7953]
"""
import json, re, sys, time, pathlib
import numpy as np, pandas as pd, requests

BASE = "https://api.openf1.org/v1"
OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)
STATUS_F = OUT / "enrich_status.json"
HARVEST = json.loads((OUT / "harvest_status.json").read_text())
HARVEST.update({"9908": {"label": "2025 Monza Qualifying (9908)"},
                "9586": {"label": "2024 Monza Qualifying (9586)"},
                "11357": {"label": "2026 Monza Qualifying (11357)"}})

def get(path, **params):
    for a in range(5):
        time.sleep(2.1)
        try:
            r = requests.get(f"{BASE}/{path}", params=params, timeout=120)
        except requests.RequestException:
            time.sleep(30); continue
        if r.status_code == 429:
            time.sleep(60 * (a + 1)); continue
        if r.status_code == 404:
            raise RuntimeError(f"404 on {path}")
        r.raise_for_status(); return r.json()
    raise RuntimeError(f"failed {path} {params}")

def label_info(key):
    label = str(HARVEST.get(key, {}).get("label", ""))
    yr = re.match(r"(20\d\d)", label)
    st = re.search(r"(Qualifying|Race|Sprint)", label)
    return (int(yr.group(1)) if yr else None), (st.group(1) if st else "?"), label

def smooth(a, w=5):
    if len(a) < w: return a.astype(float)
    return pd.Series(a, dtype=float).rolling(w, center=True, min_periods=1).mean().values

def reference_geo(key, laps):
    """Geometry per braking corner from the fastest valid lap. Returns DataFrame or None."""
    valid = laps.dropna(subset=["lap_duration", "date_start"]).copy()
    valid = valid[(valid.lap_duration > 0) & (~valid.is_pit_out_lap.fillna(False))]
    if valid.empty: return None
    lap = valid.loc[valid.lap_duration.idxmin()]
    drv, dur = int(lap.driver_number), float(lap.lap_duration)
    t0 = pd.to_datetime(lap.date_start, utc=True)
    t1 = t0 + pd.Timedelta(seconds=dur)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+00:00"
    loc = pd.DataFrame(get("location", session_key=int(key), driver_number=drv,
                           **{"date>": iso(t0 - pd.Timedelta(seconds=2)), "date<": iso(t1 + pd.Timedelta(seconds=2))}))
    car = pd.DataFrame(get("car_data", session_key=int(key), driver_number=drv,
                           **{"date>": iso(t0 - pd.Timedelta(seconds=2)), "date<": iso(t1 + pd.Timedelta(seconds=2))}))
    if loc.empty or car.empty: return None
    # 4 Hz grid over the lap, same construction as the harvest
    car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601"); car = car.sort_values("date")
    car["t"] = (car.date - t0).dt.total_seconds()
    grid = np.arange(0, dur, 0.25)
    cg = car.set_index("t")[["speed", "throttle", "rpm", "n_gear", "brake"]]
    cg = cg.reindex(cg.index.union(grid)).sort_index().interpolate(limit_direction="both").reindex(grid)
    cg["brake"] = (cg["brake"] > 50).astype(int)
    # location interpolated onto the same grid
    loc["date"] = pd.to_datetime(loc["date"], utc=True, format="ISO8601"); loc = loc.sort_values("date")
    lt = (loc.date - t0).dt.total_seconds().values
    keep = (lt >= -2) & (lt <= dur + 2)
    lt, lx, ly, lz = lt[keep], loc.x.values[keep].astype(float), loc.y.values[keep].astype(float), loc.z.values[keep].astype(float)
    if len(lt) < 50: return None
    gx = np.interp(grid, lt, lx); gy = np.interp(grid, lt, ly); gz = np.interp(grid, lt, lz)
    # scale: raw position units -> metres, calibrated against car speed
    vx_raw = np.gradient(smooth(gx, 7), 0.25); vy_raw = np.gradient(smooth(gy, 7), 0.25)
    pos_speed_raw = np.hypot(vx_raw, vy_raw)
    car_ms = cg.speed.values / 3.6
    mask = (car_ms > 30) & (pos_speed_raw > 1)
    if mask.sum() < 20: return None
    scale = float(np.median(car_ms[mask] / pos_speed_raw[mask]))
    if not (0.01 < scale < 10): return None
    xs, ys = smooth(gx, 7) * scale, smooth(gy, 7) * scale
    # z is far noisier than x/y (step jumps): rolling MEDIAN, and corner elevation
    # is taken as median(z, last 1s) - median(z, first 1s) of the window, capped.
    zs = pd.Series(gz * scale).rolling(11, center=True, min_periods=1).median().values
    heading = np.unwrap(np.arctan2(np.gradient(ys, 0.25), np.gradient(xs, 0.25)))
    omega = smooth(np.gradient(heading, 0.25), 7)          # rad/s, signed
    speed_ms = car_ms
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.where(np.abs(omega) > 0.02, speed_ms / np.maximum(np.abs(omega), 1e-6), np.nan)
    dist = np.concatenate([[0], np.cumsum(speed_ms[:-1]) * 0.25])
    starts = cg.index[(cg.brake > 0) & (cg.brake.shift(1).fillna(0) == 0) & (cg.speed > 120)]
    rows, ci, last = [], 0, -10.0
    for st in starts:
        if st - last < 4: continue
        last = st; ci += 1
        i0 = max(0, int(round((st - 0.5) / 0.25))); i1 = min(len(grid), int(round((st + 6.0) / 0.25)))
        if i1 - i0 < 16: continue
        seg_speed = cg.speed.values[i0:i1]
        imin = i0 + int(np.argmin(seg_speed))
        c0, c1 = max(i0, imin - 4), min(len(grid), imin + 6)   # core: min-speed time -1s..+1.5s
        r_core = radius[c0:c1]; r_core = r_core[np.isfinite(r_core)]
        om_core = omega[c0:c1]
        rows.append({
            "session_key": int(key), "corner_index": ci,
            "radius_m": round(float(np.median(r_core)), 1) if len(r_core) >= 3 else np.nan,
            "direction": int(np.sign(np.median(om_core))) if len(om_core) else 0,
            "elevation_change_m": (lambda e: round(float(e), 2) if abs(e) <= 80 else np.nan)(
                np.median(zs[max(i0, i1 - 4):i1]) - np.median(zs[i0:i0 + 4])),
            "corner_length_m": round(float(dist[i1 - 1] - dist[i0]), 1),
            "min_speed_ref": round(float(seg_speed.min()), 1),
            "scale_m_per_unit": round(scale, 4), "lap_distance_m": round(float(dist[-1]), 0),
        })
    return pd.DataFrame(rows) if rows else None

def lap_context(key, laps, stints, weather, year, stype):
    laps = laps.copy()
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    laps = laps.dropna(subset=["date_start"])
    rows = laps[["driver_number", "lap_number", "date_start"]].copy()
    rows["compound"] = None; rows["tyre_age"] = np.nan; rows["stint_number"] = np.nan
    if stints is not None and not stints.empty:
        for _, s in stints.iterrows():
            m = (rows.driver_number == s.driver_number) & (rows.lap_number >= s.lap_start) & (rows.lap_number <= s.lap_end)
            rows.loc[m, "compound"] = s.compound
            rows.loc[m, "tyre_age"] = float(s.tyre_age_at_start) + (rows.loc[m, "lap_number"] - float(s.lap_start))
            rows.loc[m, "stint_number"] = s.stint_number
    rows["air_temperature"] = np.nan; rows["track_temperature"] = np.nan
    if weather is not None and not weather.empty:
        w = weather.copy(); w["date"] = pd.to_datetime(w["date"], utc=True, format="ISO8601")
        w = w.sort_values("date")[["date", "air_temperature", "track_temperature"]]
        rows = pd.merge_asof(rows.sort_values("date_start"), w, left_on="date_start", right_on="date",
                             direction="nearest", suffixes=("", "_w"))
        rows["air_temperature"] = rows["air_temperature_w"] if "air_temperature_w" in rows else rows["air_temperature"]
        rows["track_temperature"] = rows["track_temperature_w"] if "track_temperature_w" in rows else rows["track_temperature"]
        rows = rows.drop(columns=[c for c in ("date", "air_temperature_w", "track_temperature_w") if c in rows])
    rows["session_key"] = int(key); rows["year"] = year; rows["session_type"] = stype
    return rows[["session_key", "driver_number", "lap_number", "compound", "tyre_age", "stint_number",
                 "air_temperature", "track_temperature", "session_type", "year"]]

def main():
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    only = args[args.index("--only") + 1].split(",") if "--only" in args else None
    keys = sorted((p.stem.split("_")[1] for p in CACHE.glob("traces_*.npz")), key=int)
    if only: keys = [k for k in keys if k in only]
    status = json.loads(STATUS_F.read_text()) if STATUS_F.exists() else {}
    done = 0
    for key in keys:
        gf, cf = CACHE / f"corner_geo_{key}.csv", CACHE / f"lap_ctx_{key}.csv"
        if gf.exists() and cf.exists(): continue
        if limit and done >= limit: break
        year, stype, label = label_info(key)
        try:
            laps = pd.DataFrame(get("laps", session_key=int(key)))
            try: stints = pd.DataFrame(get("stints", session_key=int(key)))
            except Exception: stints = None
            try: weather = pd.DataFrame(get("weather", session_key=int(key)))
            except Exception: weather = None
            ctx = lap_context(key, laps, stints, weather, year, stype)
            ctx.to_csv(cf, index=False)
            try:
                geo = reference_geo(key, laps)
            except Exception as e:
                geo = None; print(f"{key}: geo failed ({e})", flush=True)
            if geo is None:
                pd.DataFrame(columns=["session_key", "corner_index", "radius_m", "direction",
                                      "elevation_change_m", "corner_length_m", "min_speed_ref",
                                      "scale_m_per_unit", "lap_distance_m"]).to_csv(gf, index=False)
                status[key] = {"label": label, "geo": "FAILED/none", "ctx_laps": int(len(ctx))}
            else:
                geo["year"] = year; geo["session_type"] = stype
                geo.to_csv(gf, index=False)
                status[key] = {"label": label, "geo": f"{len(geo)} corners", "ctx_laps": int(len(ctx)),
                               "lap_distance_m": float(geo.lap_distance_m.iloc[0]) if len(geo) else None}
            print(f"{key} {label}: geo={status[key]['geo']} ctx={status[key]['ctx_laps']} laps", flush=True)
        except Exception as e:
            status[key] = {"label": label, "geo": f"SESSION FAILED {e}", "ctx_laps": 0}
            print(f"{key} {label}: SESSION FAILED {e}", flush=True)
        STATUS_F.write_text(json.dumps(status, indent=2)); done += 1
    print(f"enrich pass done: {done} sessions processed this run")

if __name__ == "__main__":
    main()
