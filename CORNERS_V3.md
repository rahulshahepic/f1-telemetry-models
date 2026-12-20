# Corner features v3 — geometry + lap context enrichment

Built 2026-12-19. Question: v2 replaced the corner *index* with physics
descriptors from the trace itself, and pooled across all tracks it still
died on the 2026 transfer test (5.5% seg / 6.3% lap vs 4.5% chance).
Does describing the *actual corner* (radius, direction, elevation,
length) plus the lap context (tyre, temperatures, session type) rescue it?

**Answer: no. Enrichment delta is noise.** Details below.

## Method

Enrichment pull (`enrich_corners.py`, OpenF1 free, no key, 2.1 s spacing,
zero 429s, per-session cached, resumable — it survived a runtime restart
by relaunch):

1. **Corner geometry** (`cache/corner_geo_<session>.csv`): for each
   session, take the fastest valid lap and its driver; pull `/location`
   and `/car_data` for that lap window only. Resample car data to the
   harvest's 4 Hz grid, interpolate location onto it, calibrate the
   position scale against car speed (came out ≈0.102 m/unit — the feed
   is in decimetres), smooth, derive heading rate ω. Radius =
   median(v/|ω|) around the speed minimum, direction = sign of median ω,
   corner length = integrated distance over the braking window
   (onset −0.5 s … +6.0 s), elevation = median-filtered z change across
   the window (capped ±80 m, else NaN — raw z has step jumps).
   Sanity: reconstructed lap distances land within ~1% of real circuit
   lengths (Monza 5754 m vs 5793, Spa 6953 vs 7004, Sakhir 5354 vs 5412);
   Monza radii 49–270 m, flat elevation; Spa's climbing corner shows +7 m.
   Corner index is only the join key, never a feature.
2. **Lap context** (`cache/lap_ctx_<session>.csv`): `/laps` + `/stints`
   + `/weather` per session → compound, tyre age at lap, stint number,
   nearest air/track temperature per lap, lap number, session type, year.

Training (`train_corner_v3.py`): per segment = 17 v2 descriptors +
4 geometry + 4 context numerics + compound/session-type one-hots (35
features). HistGradientBoosting (handles NaN natively), 150 k train
subsample of the 479,954 train-pool segments, depth via 63 leaves.
Same honest split as every run today: train 2023–2025, test all of
2026 (174,297 segments, 22,922 laps), 22 common drivers, chance 4.55%.
Ablation: identical HGB and split on v2 descriptors only.

## Coverage

- Sessions enriched: **209/209** with lap context (143,173 laps,
  compound present ~100%); **208/209** with geometry (1,499
  session-corners, radius present 100%, direction split 781/718).
  Only failure: 2026 Monte Carlo Race — location too messy to calibrate,
  fell back to no-geo for that session, as designed.
- Segment-level joins: geometry matched **95.2%** of 724,233 segments
  (the rest are laps whose braking count exceeds the reference lap's —
  extra braking events get NaN geo), context matched **100%**.

## Results, 2026 test (chance 4.55%)

| Model | Segment | Lap-vote |
|---|---|---|
| **v3 full (desc + geo + ctx, HGB)** | **5.5%** | **5.7%** |
| Ablation: v2 descriptors only, same HGB | 5.4% | 6.0% |
| v2 descriptors only, RandomForest | 5.5% | 6.3% |
| Transformer on raw traces | 8.5% | 10.0% |
| Flat-trace RandomForest | **14.7%** | **21.3%** |

Permutation importance (20 k test subsample) is uniformly tiny — the
largest single feature is worth 0.4 pp — because the model is near
chance on 2026. Top: brake_duration 0.004, throttle_pickup 0.003,
max_decel 0.003, entry_speed 0.003. Best geometry feature is
corner_length_m at 0.0018; radius_m and direction 0.0004 each,
elevation_change_m ≈ 0. Best context features: cmp_HARD 0.002,
track_temperature 0.001. Nothing in the enrichment carries
cross-regime signal.

## Honest caveats

- The enrichment delta vs the same-model ablation is +0.15 pp segment /
  −0.26 pp lap: **noise**. Geometry and context, as featurised here, do
  not fix 2026 transfer. Every descriptor-family model sits at
  5.4–6.3% on 2026; the raw-trace shape (flat RF, 21.3% lap) still
  transfers best, which suggests the hand-compressed per-corner numbers
  throw away exactly the trace shape that survives the regime change.
- This says nothing about within-era value: the same descriptor family
  scored far higher inside 2023–2025 in earlier runs (structured Monza
  LOSO 29% lap; full-trace model's within-era validation 57.1% lap).
  v3 was only scored on the cross-era test, by design.
- Geometry comes from ONE reference lap per session. Braking order on
  other laps can misalign the join (traffic, defensive lines, extra
  braking zones); 4.8% of segments got no geometry at all.
- Radius from ~4 Hz location with heavy smoothing is an approximation,
  and z/elevation remains the weakest channel despite median filtering.
- Direction is a consistent sign from the feed's axes, not a surveyed
  left/right; a global flip would change nothing for the model.
- HGB saw 150 k of 480 k train segments (VM memory/CPU); the v2 RF
  comparison used 120 k and a different model class — the same-model
  ablation is the clean enrichment delta.

## Files

- `enrich_corners.py` — the puller (cached, resumable)
- `train_corner_v3.py` — frame build + HGB + ablation + importances
- `corner_features_v3_results.json` — all numbers
- Cache (not in git): `cache/corner_geo_*.csv`, `cache/lap_ctx_*.csv`,
  status in `enrich_status.json`
