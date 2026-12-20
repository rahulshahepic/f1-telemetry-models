# f1-telemetry-models

Models for learning about Formula 1 from openly available telemetry data.

## Headline result: the clean teammate benchmark

**Task:** hand the model one lap's telemetry with the driver's name stripped
off and ask which of two *teammates* set it. Same car, same team, same
sessions, so no car signature can stand in for the driver. Binary choice:
coin flip = 50%, majority-class baseline = 51.8% (test laps are not
perfectly balanced per pair).

**Split, identical for every model below:** train 2023-2025, test 2026
(9 teammate pairs, 17,248 test laps). Score is per lap (segment
probabilities averaged over the lap). Full method and per-pair table:
`TEAMMATE_BENCHMARK.md`.

| Model | Per segment | Per lap |
|---|---|---|
| Flat trace, throttle + brake only | 63.9% | **74.6%** |
| Flat trace, all channels | 64.4% | 70.7% |
| Inputs-only 1D CNN (4 epochs, pooled) | 57.3% | 63.3% |
| Hand-built corner descriptors | 52.8% | 52.6% |

Throttle and brake alone beat all channels across the 2026 regulation
change: speed/RPM/gear help within an era and hurt across eras, which is
what car encoding looks like. The CNN follow-up (`INPUTS_CNN.md`,
`train_inputs_cnn.py`) shows *when* in the braking window an input happens
carries much of the signal; its mean/max pooling throws that position
information away.

**What this does not prove:** it measures identity from driving behaviour,
not pace, quality, or future performance. Earlier all-driver headline
numbers (e.g. 21.3% per lap on 2026 across 22 drivers, chance ~4.5%) came
from different class sets and carry car-signature contamination, so they
are not comparable to the table above and are not a model ranking.

## Data

Sources (open, no account for historical data):
- OpenF1 (api.openf1.org) - car_data: speed, throttle, brake, gear, RPM, DRS, plus laps, stints, weather, location. 2023 onward, ~3.7-4 Hz.
- tif1 / TracingInsights - FastF1-generated telemetry as static files, 2018 onward.
- Jolpica-F1 - historical results, no telemetry.

Honest limits: brake is on/off (no pressure), no steering angle, no tyre temps in open data. Sample rate is ~4 Hz, not team-grade.

Harvest: 209 of 216 sessions (2023-2026, Qualifying/Race/Sprint),
724,233 corner-segment traces, cached locally and re-pullable with
`harvest_traces.py` (see `HARVEST.md`). The 7 missing sessions return 404
at OpenF1; no data exists for them.

## What has been tried

1. Lap-time + tyre degradation (Monza 2025 Race, OpenF1 laps/stints)
   - `train_laptime.py` - HistGradientBoosting MAE 0.706s on held-out late-race laps vs 1.643s baseline median. Sector times deliberately excluded as features (leakage: they sum to the lap).
2. Driver fingerprint, whole-lap aggregates
   - `train_fingerprint.py` - driver ID across 21 drivers. Superseded as a headline by the teammate benchmark above; whole-lap aggregates mostly learn the circuit and the car.
3. Corner-segment models
   - Corner *index* is meaningless across tracks (corner 3 at Monza is not corner 3 at Suzuka). Descriptors must describe the corner physically: entry/min/exit speed, brake distance, radius, direction, elevation (`CORNERS_V3.md`). Enrichment was verified against real circuit lengths and still did not transfer to 2026; hand compression discards the signal that survives a regime change.
4. Raw-trace sequence models
   - Transformer on the full harvest (`TRAIN_FULL.md`): strong within its era (57.1% per lap on unseen 2025 sessions, 20 drivers), weak across the 2026 change (10.0%). The pooled inputs-only CNN above is the current sequence-model datapoint; a position-aware, inputs-only sequence model is the open next attempt, still local CPU. No paid compute has been used; nothing so far justifies renting an H100.

Personal learning project. Unofficial, not affiliated with Formula 1, the FIA, or any team.
