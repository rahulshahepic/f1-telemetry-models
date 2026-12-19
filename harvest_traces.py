#!/usr/bin/env python3
"""
Background harvest: corner-segment traces from every OpenF1 session we can get.
- Sessions: 2023-2026, Qualifying + Race + Sprint (session list pulled live)
- Per session: laps + car_data per driver, flying laps only (<107% of best),
  corner segments = braking events >120 km/h, window -0.5s..+6.0s at 4 Hz,
  27 steps x 5 channels (speed, throttle, brake, gear, RPM normalised)
- Cached per session in cache/traces_<session_key>.npz - fully resumable,
  rerunning skips finished sessions. Progress in harvest_status.json.
- OpenF1 courtesy: 2.1s spacing (~28/min), 429 -> backoff 60/120/240s, then skip session.
Usage: python harvest_traces.py [--limit N] [--years 2025,2026]
"""
import json, time, sys, pathlib
import numpy as np, pandas as pd, requests

BASE = "https://api.openf1.org/v1"; OUT = pathlib.Path(__file__).parent; CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)
STATUS = OUT / "harvest_status.json"

def get(path, **params):
    for a in range(4):
        time.sleep(2.1)
        try: r = requests.get(f"{BASE}/{path}", params=params, timeout=120)
        except requests.RequestException: time.sleep(30); continue
        if r.status_code == 429: time.sleep(60 * (a + 1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError(f"failed {path} {params}")

def extract(session_key):
    f = CACHE / f"traces_{session_key}.npz"
    if f.exists(): return "cached"
    drivers = {d["driver_number"]: d for d in get("drivers", session_key=session_key)}
    laps = pd.DataFrame(get("laps", session_key=session_key)).dropna(subset=["lap_duration", "date_start"])
    if laps.empty: return "no laps"
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    best = laps.lap_duration.min()
    laps = laps[(laps.lap_duration < best * 1.07) & (~laps.is_pit_out_lap.fillna(False))]
    X, y, corner, lapids, teams = [], [], [], [], []
    grid_rel = np.arange(-0.5, 6.01, 0.25)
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
            try:
                s = s.set_index("t")[["speed", "throttle", "rpm", "n_gear", "brake"]]
                s = s.reindex(s.index.union(grid)).sort_index().interpolate(limit_direction="both").reindex(grid)
            except Exception: continue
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
                X.append(np.stack([w.speed.values / 350, w.throttle.values / 100, w.brake.values,
                                   w.n_gear.values / 8, w.rpm.values / 13000], axis=1).astype(np.float32))
                y.append(drivers.get(num, {}).get("name_acronym", str(num)))
                teams.append(drivers.get(num, {}).get("team_name", "?"))
                corner.append(ci); lapids.append(f"{session_key}-{num}-{int(lap.lap_number)}")
    if not X: return "no traces"
    np.savez_compressed(f, X=np.stack(X), y=np.array(y), team=np.array(teams), corner=np.array(corner), lap=np.array(lapids))
    return f"{len(X)} traces"

def main():
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    years = [int(v) for v in args[args.index("--years") + 1].split(",")] if "--years" in args else [2023, 2024, 2025, 2026]
    sessions = []
    for yr in years:
        for s in get("sessions", year=yr):
            if s["session_name"] in ("Qualifying", "Race", "Sprint"):
                sessions.append(s)
    sessions.sort(key=lambda s: s["date_start"])
    print(f"{len(sessions)} sessions in scope", flush=True)
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    done = 0
    for s in sessions:
        key = s["session_key"]
        if (CACHE / f"traces_{key}.npz").exists(): continue
        if limit and done >= limit: break
        label = f"{s['year']} {s['location']} {s['session_name']} ({key})"
        try:
            t = time.time(); result = extract(key)
            status[str(key)] = {"label": label, "result": result, "seconds": round(time.time() - t)}
            print(f"{label}: {result} in {time.time()-t:.0f}s", flush=True)
        except Exception as e:
            status[str(key)] = {"label": label, "result": f"FAILED {e}"}
            print(f"{label}: FAILED {e}", flush=True)
        STATUS.write_text(json.dumps(status, indent=2)); done += 1
    total = sum(1 for k in status if str(status[k].get("result", "")).endswith("traces"))
    print(f"harvest pass done: {done} attempted this run, {total} sessions with traces recorded")

if __name__ == "__main__":
    main()
