# Inputs-only CNN vs flat inputs HGB, clean teammate benchmark

Run Dec 19, 2026, local CPU, $0, 124 seconds wall.

## Why

The clean teammate benchmark found throttle + brake alone separated teammates
at 74.6% per lap across the 2026 regulation change, beating all channels.
The obvious next question: does a sequence model that learns its own features
from those two channels beat the flat HistGradientBoosting model that sees
each of the 27 timesteps as a separate, position-specific feature?

## Setup, identical where it matters

- Same 9 cross-era teammate pairs, same team/session eligibility rule
- Train 2023-2025, test 2026, 17,248 test laps
- Same train indices, cap and seed as `teammate_benchmark.py`
- Channels: throttle and brake only. No speed, RPM or gear, so no car
  signature can enter
- Model: small 1D CNN (2 -> 32 -> 32 -> 64 channels), mean + max pooling,
  dropout 0.2, fixed 4 epochs, AdamW. Schedule fixed before test results;
  no test-set tuning
- Per-lap score: mean segment probabilities per lap, same as the benchmark

## Result

| Model | Per segment | Per lap |
|---|---|---|
| Flat inputs HGB | 63.9% | **74.6%** |
| Inputs-only CNN | 57.3% | 63.3% |
| Majority-class baseline, mean across pairs | - | 51.8% |
| Coin flip | 50% | 50% |

The CNN beat the HGB on 1 of 9 pairs per lap (ALO/STR, 59.5% vs 57.4%, the
pair where the majority baseline alone is 56.5%). Worst gap: HAM/LEC,
51.4% vs 72.5% per lap, despite 54.8% per segment, so its segment
probabilities also aggregate poorly.

Per pair, per lap (CNN vs HGB inputs):

- ALB/SAI 70.4% vs 79.2%
- ALO/STR 59.5% vs 57.4%
- ANT/RUS 64.4% vs 83.4%
- BEA/OCO 78.3% vs 82.5%
- BOR/HUL 62.6% vs 69.4%
- COL/GAS 67.8% vs 87.0%
- HAM/LEC 51.4% vs 72.5%
- LAW/VER 51.1% vs 65.3%
- NOR/PIA 63.6% vs 74.5%

## Read

- The driver signal in throttle/brake is not just shape. *When* in the
  braking window each input happens carries much of it, and mean/max
  pooling throws that position information away. The flat model keeps
  timestep identity, which is why it wins.
- Caveat, stated plainly: 4 epochs is a light schedule and training loss
  was still falling, so this does not prove no CNN can win. It proves this
  pooled CNN, trained this way, is not close.
- The next sequence attempt, if any, should be position-aware (positional
  encoding, no global pooling) and inputs-only. Renting an H100 to train
  the pooled version longer is not justified by this result.
- Majority baseline note: mean 51.8%, not exactly 50%, because test laps
  are not perfectly balanced per pair. ALO/STR at 57.4% for the HGB is
  barely above its 56.5% majority baseline.

Files: `train_inputs_cnn.py`, `inputs_cnn_results.json` in this folder.
Not yet committed to the public repo.
