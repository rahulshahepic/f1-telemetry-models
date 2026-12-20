# Full-harvest raw-trace transformer retrain

Run: Dec 19-20, 2026, local CPU (torch 2.16, 4 threads). Script: `train_trace_full.py`.
Results: `trace_full_results.json`. Total wall time: **1,867s (~31 min)**, $0.

## Data and split (by session, never by segment)

- Loaded from the harvest cache: 206 sessions with trace files
  (151 train + 4 valid + 51 test), 722,544 traces before driver filtering
- **Train:** 2023-2025 sessions, 522,611 traces, 427,700 after driver filter
- **Valid (held-out sessions inside train):** 2025 Monza + 2025 Austin
  (4 sessions, 16,245 traces), excluded from training
- **Test:** all 2026 sessions, 183,688 traces, 163,351 after driver filter
- Drivers: **20** present in both train and test
  (ALB ALO ANT BEA BOR COL GAS HAD HAM HUL LAW LEC NOR OCO PIA RUS SAI STR TSU VER).
  **Chance = 5.0%**
- Each trace: one corner segment, 27 timesteps x 5 channels
  (speed, throttle, brake, gear, RPM, normalised) + corner index

## Transformer

- TraceNet, same family as the prototype: d=64, 2 encoder layers, 4 heads,
  dropout 0.2, mean-pool, AdamW lr 3e-3, wd 1e-2, batch 256
- **Subsampling: YES, stated plainly.** Training traces capped at **250,001**
  of the 427,700-trace train pool, stratified by driver. 4 epochs.
- Epoch times 417 / 412 / 420 / 457s, **~586 traces/s**. Train loss 2.67 → 1.79
  (chance ln(20) = 3.00). Checkpoint saved every epoch to
  `trace_full_checkpoint.pt` (not committed).

## Baseline (labelled)

- **Flattened-trace RandomForest**: each trace flattened to 135 values,
  200 trees, trained on a 60,001-trace subsample of the same train pool
  (85s to train). Same split, same full test set. This is a raw-trace
  baseline, not the engineered corner-feature model.

## Results

| Model | Valid seg | Valid lap | Test 2026 seg | Test 2026 lap |
|---|---|---|---|---|
| Transformer (250k, 4 ep) | 30.4% | **57.1%** | 8.5% | 10.0% |
| Flat RandomForest (60k) | **32.6%** | 55.2% | **14.7%** | **21.3%** |
| Chance (20 drivers) | 5.0% | 5.0% | 5.0% | 5.0% |

Valid = 16,245 segments / 2,141 laps. Test 2026 = 163,351 segments / 21,451 laps.

## Honest verdict

- **Scale worked, within its era.** The 600-segment prototype scored 12.5%
  per segment on held-out laps and 11.6% per lap cross-session. On unseen
  2025 sessions the full model hits 30.4% per segment and 57.1% per lap.
  That is a real driver fingerprint for the 2023-25 cars.
- **The transformer did not win its fair fight.** The flattened RF matches
  it on held-out 2025 sessions (32.6/55.2 vs 30.4/57.1, a dead heat) and
  beats it clearly on 2026 (14.7/21.3 vs 8.5/10.0), while training in
  85 seconds against the transformer's ~28 minutes.
- **2026 remains a wall for both.** New regulations, new cars, active aero:
  transfer from 2023-25 collapses toward chance. The transformer suffers
  most, which fits it leaning harder on era-specific trace shapes.
- Likely limiters, in order: corner index is not the same corner across
  tracks, so the corner embedding is mostly noise outside one circuit;
  the speed channel lets both models use car/track signatures that do
  not transfer; 4 epochs at lr 3e-3 is a light training schedule, so the
  transformer may still be undertrained relative to its capacity.
- Next honest steps if this continues: per-circuit corner alignment or no
  corner embedding, inputs-only channels (drop speed/RPM), more epochs,
  and a train era that includes 2026 data with 2026 held out by session
  instead of by year.
