# F1 Telemetry Trace Harvest — Final Report

Completed Dec 19, 2026. Source: OpenF1 (api.openf1.org), free, no key, no account. CPU only, $0.
Script: `harvest_traces.py` (resumable, per-session cache in `cache/traces_<session_key>.npz`, progress in `harvest_status.json`). Trace files are data and stay out of git (cache/ is gitignored).

## Scope and outcome

- Sessions in scope (2023–2026, Qualifying + Race + Sprint): **216**
- Sessions completed with traces cached: **209**
- Sessions failed permanently: **7** (all OpenF1 404 — no data published for those sessions; retried across multiple passes, 404 every time)
- **Total traces: 724,233** corner segments (27 timesteps × 5 channels: speed, throttle, brake, gear, RPM)
- **Total laps represented: 97,174** unique laps
- All 209 cached .npz files verified loadable after the run.

## Per year

| Year | Sessions | Traces | Laps |
|------|----------|--------|------|
| 2023 | 50 | 170,966 | 23,056 |
| 2024 | 54 | 188,526 | 25,574 |
| 2025 | 53 | 180,474 | 24,339 |
| 2026 | 52 | 184,267 | 24,205 |
| **Total** | **209** | **724,233** | **97,174** |

## Permanently failed sessions (OpenF1 returns 404, no data exists)

- 2023 Imola Qualifying (9082) — drivers endpoint 404. The 2023 Emilia Romagna GP weekend was cancelled (flooding); no session data.
- 2023 Imola Race (9086) — drivers endpoint 404. Same cancelled weekend.
- 2025 Baku Qualifying (9900) — laps endpoint 404.
- 2026 Sakhir Qualifying (11257) — laps endpoint 404.
- 2026 Sakhir Race (11261) — laps endpoint 404.
- 2026 Jeddah Qualifying (11265) — laps endpoint 404.
- 2026 Jeddah Race (11269) — laps endpoint 404.

## Run notes

- The harvest ran in several passes over ~8 hours wall clock; the runtime restarted mid-pass three times, killing the worker each time. Because every session caches independently and reruns skip cached sessions, each restart cost nothing but the in-flight session.
- No rate-limit (429) failures in the final accounting: the 2.1s request spacing plus the script's backoff kept OpenF1 happy throughout. No long backoff was ever forced.
- Three cached sessions (Monza Qualifying 2024/2025/2026 — keys 9586, 9908, 11357) predate the harvest script and came from the earlier corner-segment prototypes; they are included in the totals above.
