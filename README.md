# f1-telemetry-models

Models for learning about Formula 1 from openly available telemetry data.

Data sources (open, no account for historical data):
- OpenF1 (api.openf1.org) - car_data: speed, throttle, brake, gear, RPM, DRS, plus laps, stints, weather, location. 2023 onward, ~3.7-4 Hz.
- tif1 / TracingInsights - FastF1-generated telemetry as static files, 2018 onward.
- Jolpica-F1 - historical results, no telemetry.

Honest limits: brake is on/off (no pressure), no steering angle, no tyre temps in open data. Sample rate is ~4 Hz, not team-grade.

## Prototypes

1. Lap-time + tyre degradation (Monza 2025 Race, OpenF1 laps/stints)
   - `train_laptime.py` - HistGradientBoosting MAE 0.706s on held-out late-race laps vs 1.643s baseline median. Sector times deliberately excluded as features (leakage: they sum to the lap).
2. Driver fingerprint (Abu Dhabi 2026 Qualifying, OpenF1 car_data)
   - `train_fingerprint.py` - per-lap input features (throttle/brake/coast %, gear distribution, shifts, speed/RPM stats). Driver ID: 71.2% across 21 drivers (chance 4.8%); inputs only (no speed/RPM): 60.6%.
   - Teammate-only, inputs only: see `teammate_results.json`. Small samples (6-11 laps/pair), pipeline proof, not a style verdict.

## Plan

- Expand fingerprint dataset across multiple qualifying sessions and circuits (in progress).
- Corner-segment sequence models next; that is where a rented H100 (on-demand first, spot/interruptible later, checkpointed) earns its cost.
- Tabular/feature models run fine on CPU.

Personal learning project. Unofficial, not affiliated with Formula 1, the FIA, or any team.
