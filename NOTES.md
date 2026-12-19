# F1 driver fingerprint — multi-session expansion (Dec 19, 2026)

Built locally, CPU only, $0. Source: OpenF1 historical (free, no key),
requests spaced 2.1s. Zero 429s, zero sessions skipped.
Scripts: `build_multi.py` (pull + features, per-session cache in `cache/`),
`train_multi.py` (models). Data: `lap_features_multi.csv`. Numbers: `results_multi.json`.

## What was pulled

Same per-lap feature schema as the Abu Dhabi prototype (speed/RPM stats,
throttle/brake/coast %, shifts, gear distribution), flying laps only
(within 7% of session best, no pit-out laps).

| Session | Laps | Telemetry samples |
|---|---|---|
| 2025 Monza Qualifying (9908) | 100 | 349,040 |
| 2025 Silverstone Qualifying (9943) | 91 | 381,880 |
| 2025 Spa-Francorchamps Qualifying (9935) | 85 | 339,614 |
| 2026 Suzuka Qualifying (11249) | 109 | 366,410 |
| 2026 Singapore Qualifying (11384) | 114 | 361,137 |
| 2026 Yas Marina Qualifying (11432, pre-existing) | 96 | 397,848 |
| **Total** | **595 laps, 24 drivers** | **2,195,929** |

Median sample interval 0.24s (~4 Hz) in every session, same as before.

## Results

### All-driver fingerprint (23 drivers with ≥3 laps, chance 4.3%)
- Random stratified CV: **57.8% all features, 56.0% inputs-only**
  (down from 71.2% / 60.6% on the single Abu Dhabi session — more
  circuits and drivers make the pooled task harder, as expected)
- **Leave-one-session-out CV: 10.2% all features, 10.8% inputs-only.**
  This is the honest headline. Held out on an unseen circuit, per-lap
  aggregate features barely beat chance. Speed/gear distributions are
  mostly circuit fingerprints, so the random-CV number is flattered by
  train/test sharing circuits. The fingerprint, as featurised here,
  does not travel across tracks yet.

### Teammate-only binary models (inputs only, chance 50%)
12 team entries qualified (both drivers ≥8 laps), mean **75.5%**:

| Team (as named in data) | Pair | Laps | Inputs-only |
|---|---|---|---|
| Haas F1 Team | BEA / OCO | 48 | 90.0% |
| Red Bull Racing | VER / TSU | 46 | 89.1% |
| Kick Sauber (2025) | BOR / HUL | 28 | 85.3% |
| Ferrari | LEC / HAM | 71 | 84.5% |
| Racing Bulls | LAW / LIN | 46 | 80.2% |
| Mercedes | RUS / ANT | 67 | 77.3% |
| Audi (2026) | BOR / HUL | 32 | 71.9% |
| Alpine | GAS / COL | 49 | 71.6% |
| Williams | SAI / ALB | 53 | 70.0% |
| McLaren | NOR / PIA | 77 | 63.6% |
| Cadillac | PER / BOT | 16 | 61.7% |
| Aston Martin | ALO / STR | 38 | 60.4% |

Same car, same circuits in train and test, so these are within-pool
numbers — but unlike the all-driver model, the car-performance leak is
mostly designed out (inputs only, shared car). McLaren's pair being
hardest to separate and Haas's easiest is a plausible style signal,
not yet a verdict.

## Caveats, straight

- Small samples: teammate sets are 16–77 laps. Cadillac is 8 laps per
  driver from a single session (Abu Dhabi 2026) — its 61.7% is noise-grade.
  Treat every teammate number as ±10 points or worse.
- Pooling crosses seasons. Team names are as reported per session, so
  BOR/HUL appear twice: as Kick Sauber (2025 laps) and Audi (2026 laps) —
  same pair, disjoint lap sets, counted as two entries in the mean.
- Red Bull's pooled top-2 is VER/TSU; VER's 2026 teammate (HAD, 22 laps)
  is a different pairing that a per-season split would model separately.
- Random CV mixes circuits between train/test everywhere above except
  the LOSO rows. LOSO says: don't trust cross-circuit generalisation
  from these aggregate features. Next real step is corner-segment
  sequence features normalised per circuit, or per-circuit models.
- ~4 Hz telemetry: braking points and throttle pickup shapes, yes;
  fine pedal timing, no. Brake is on/off, no pressure, no steering —
  same limits as the prototype README.
