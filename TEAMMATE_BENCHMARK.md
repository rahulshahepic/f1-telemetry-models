# Clean teammate-only benchmark — how much of the fingerprint is the driver?

Run Dec 19, 2026, local CPU, $0. Script: `teammate_benchmark.py`.
Numbers: `teammate_benchmark_results.json`.

## Why this test exists

The all-driver headline (21.3% per lap on 2026, chance 5%) is contaminated:
speed, RPM and gear traces identify the **car**, and each car has only two
drivers, so a model can score by learning cars instead of drivers. This
benchmark removes that by construction. Every task is binary between two
drivers who shared the **same team in the same sessions** — same car, same
team, same circuits. The only thing that differs is the driver.
**Chance = 50%.**

Pair eligibility is systematic, not hand-picked: an unordered pair qualifies
if both drivers appear for the same team in the same session in **both** the
train era and the test era (team label taken per era from the traces, so
Kick Sauber → Audi keeps BOR/HUL, with each era's label recorded).

## Evaluations and models

- **A — cross-era:** train 2023–2025, test 2026. **9 pairs qualify.**
- **B — within-era:** train 2023–2024, test 2025. **3 pairs qualify**
  (most 2025 lineups were new, so few pairs span the boundary).
- Models, identical train indices per pair, HistGradientBoosting
  (200 iters, train capped at 60k segments, stratified per driver):
  1. **flat_all** — trace flattened, all 5 channels (135 values)
  2. **flat_inputs_only** — throttle + brake channels only (54 values);
     strips most car signature
  3. **v2_descriptors** — 17 physical corner descriptors
- Metric: per-segment and **per-lap** accuracy (mean segment probabilities
  per lap, argmax). Flag rule: pairs with <30 test laps flagged, not
  dropped — **no pair triggered it** (smallest test set: 262 laps).

## Results A — cross-era (train 2023–25 → test 2026), per-lap

| Pair (team) | Test laps | flat_all | inputs_only | descriptors |
|---|---|---|---|---|
| COL/GAS (Alpine) | 2,339 | 88.9% | 87.0% | 49.7% |
| ANT/RUS (Mercedes) | 2,629 | 81.1% | **83.4%** | 55.8% |
| BEA/OCO (Haas) | 1,695 | 67.5% | **82.5%** | 51.9% |
| ALB/SAI (Williams) | 1,941 | 58.6% | **79.2%** | 49.5% |
| HAM/LEC (Ferrari) | 2,616 | 77.9% | 72.5% | 51.0% |
| BOR/HUL (Kick Sauber → Audi) | 2,040 | 76.4% | 69.4% | 53.7% |
| NOR/PIA (McLaren) | 2,441 | 67.4% | 74.5% | 52.5% |
| LAW/VER (Red Bull) | 262 | 60.7% | 65.3% | 53.1% |
| ALO/STR (Aston Martin) | 1,285 | 58.1% | 57.4% | 56.7% |
| **Mean across pairs** | **17,248** | **70.7%** | **74.6%** | **52.6%** |

Mean per-segment: flat_all 64.4%, inputs_only 63.9%, descriptors 52.8%.
Lap-weighted means: 73.3% / 76.5% / 52.5%.

## Results B — within-era (train 2023–24 → test 2025), per-lap

| Pair (team) | Test laps | flat_all | inputs_only | descriptors |
|---|---|---|---|---|
| ALO/STR (Aston Martin) | 2,207 | 91.3% | 87.2% | 77.0% |
| DOO/GAS (Alpine) | 395 | 99.2% | 61.0% | 63.8% |
| NOR/PIA (McLaren) | 2,655 | 83.0% | 63.4% | 58.2% |
| **Mean across pairs** | **5,257** | **91.2%** | **70.5%** | **66.3%** |

Mean per-segment: 76.4% / 61.7% / 57.4%. Lap-weighted: 87.7% / 73.2% / 66.5%.

## Honest read

- **The driver signal is real, and it is not the car.** With the car held
  identical, throttle-and-brake traces *alone* separate teammates at
  **74.6% per lap across a regulation change** (chance 50%), on 17,248
  test laps. That cannot be car signature — there is only one car.
- **The car channels are a liability on transfer, not the engine of the
  score.** Cross-era, inputs-only *beats* all-channels (74.6% vs 70.7%
  mean lap; it wins 6 of 9 pairs). Whatever speed/RPM/gear adds within an
  era, it does not survive the 2026 car change — consistent with those
  channels encoding the car. So the all-driver model's reliance on them
  flatters its within-era numbers (e.g. the 57.1% held-out-2025 lap
  score) more than its cross-era one.
- **An exact car-vs-driver split of the 21.3% headline cannot be computed
  from this test** — different task (2-way vs 22-way), different pairs.
  What this benchmark proves is narrower and stronger: a large,
  independently measured driver-only signal exists, and the cleanest
  version of it (inputs only) transfers *better* than the version with
  car channels in it.
- **Descriptors fail here too.** At 52.6% cross-era they are barely above
  the 50% coin flip: hand-compressed corner numbers discard the driver
  signal along with the car signal. Raw trace shape is where the
  fingerprint lives, in every test run so far.
- **Hardest pair in F1 by this measure: ALO/STR** — ~57% in every model,
  cross-era. Easiest: COL/GAS and the Mercedes pair.

## Caveats

- **B has only 3 pairs** and one fragile entry: DOO/GAS trained on just
  666 segments from 2 sessions (Doohan's 2024 cameo), and its flat_all
  99.2% against inputs-only 61.0% is exactly the kind of gap that smells
  like session/condition leakage through the car channels. Treat B's
  flat_all mean as an upper bound, not a verdict; B's inputs-only mean
  (70.5%) is the trustworthy within-era number.
- LAW/VER is a real but thin pairing (5 shared sessions per era, 1,169
  train segments, 262 test laps) — Lawson's Red Bull cameos, not a
  full-season lineup.
- Same-team is not literally the same chassis/setup: teammates run
  different setups and engineers, and ~4 Hz telemetry with on/off brake
  remains the resolution ceiling. "Same car" means same car model and
  team, which is the confound that mattered for the headline.
- One model class (HGB) for all three feature sets, deliberately: the
  comparison is features, not architectures. The transformer was not
  rerun per-pair.

## Files

- `teammate_benchmark.py` — discovery, splits, models, metrics
- `teammate_benchmark_results.json` — full numbers incl. per-driver laps
- Data: harvested `cache/traces_*.npz` (206 files with a team field;
  3 early Monza prototype files have no team field and are excluded)
