# Changelog

## 0.11.0

- Tail exceedance report: coverage and per-quantile calibration
  count breaches, so a `p90` promise broken on 10% of deliveries
  reads the same whether those deliveries land 2 minutes or 40
  minutes past the promise. `tail_exceedance_report` prices the
  breaches of the two outermost predicted quantiles: breach rate
  against its nominal rate (0.10 for `p90`, 0.10 for `p10`) with a
  Wilson score interval and a status flag
  (`breaches_more_often_than_nominal`,
  `breaches_less_often_than_nominal`, `consistent_with_nominal`,
  or `insufficient_data` under 100 rows), the excess distribution
  among breaches only (mean, median, 90th percentile, and maximum
  minutes past the bound, zero when nothing breaches), and
  `expected_excess_minutes`, the total excess spread over every
  delivery, which is the breach rate times the conditional mean
  excess and stays comparable between forecasts whose breach
  rates differ. The status judges frequency only: what severity
  is acceptable is an operations decision, not a calibration
  claim, and a calibrated `p90` with a large mean excess is an
  honest promise about a genuinely heavy tail. `dtq evaluate
  --tail-exceedance` prints it. Measured on synthetic data
  (benchmarks/tail_exceedance.py, 4 seeds, 4,000 train / 1,000
  calibration / 3,000 test chronological rows): the model broke
  its `p90` on 9.7% of deliveries by a mean of 5.7 minutes
  (expected excess 0.55 minutes per delivery), a
  constant-quantile forecast broke its `p90` at nearly the same
  rate, 9.4%, but by a mean of 13.9 minutes (expected excess
  1.32), and shifting every quantile down 8 minutes broke `p90`
  on 47.5% of deliveries at a similar conditional mean excess of
  5.4 minutes (expected excess 2.55). Synthetic, not a real
  network.

## 0.10.0

- Paired score comparison: two mean scores on one test set always
  differ, and the smaller one is not thereby the better forecast,
  because hard deliveries inflate both scores and easy ones
  deflate both. `paired_score_difference` compares two forecasts
  on identical rows through the per-row score difference, which
  cancels row difficulty, and bootstraps rows to put an interval
  on the mean difference. The score is the weighted interval
  score by default, or the outer interval score, or median
  absolute error; both forecasts must carry the same quantile
  columns, since comparing different quantile claims under one
  score changes what the score measures. The verdict is
  `a_better` or `b_better` only when the whole interval sits on
  one side of zero, `inconclusive` when it straddles zero, and
  `insufficient_data` under 30 rows. Identical forecasts return a
  difference of exactly zero and `inconclusive`. `block_size`
  above 1 resamples circular blocks of consecutive rows, for
  outcomes correlated in time (one storm, one city, one hour)
  where single-row resampling understates the uncertainty. The
  interval does not repair selection on the test set: comparing
  many variants and reporting the winner still overstates the
  winner. Measured on synthetic data
  (benchmarks/paired_comparison.py, 4 seeds, 4,000 train / 1,000
  calibration / 3,000 test chronological rows): shifting every
  quantile down 8 minutes lost by 2.569 weighted interval score
  minutes against the model (95% interval 2.452 to 2.690) and
  halving the half-widths lost by 0.310 (0.265 to 0.356), both
  `a_better` on all 4 seeds, and the biased forecast still lost
  clearly on the first 150 test rows alone (2.940, interval 2.417
  to 3.459). Widening the half-widths by 2 percent also read
  `a_better` on all 4 seeds at a mean difference of 0.004
  minutes, which is the caution the report is built around: a
  clear verdict is not a material difference. Synthetic, not a
  real network.

## 0.9.0

- PIT histogram diagnostics: per-quantile calibration checks each
  `pXX` on its own, but a forecast claims a whole distribution,
  and the shape of its failure is information no single quantile
  carries. `pit_values` places each outcome in the distribution
  its row claimed (0.5 at the predicted median, 0.9 at the
  predicted `p90`, linear interpolation between quantiles, tail
  slope extended and clipped outside the outermost pair), and
  `pit_histogram_report` bins those values against the uniform
  histogram honest forecasts produce, with Wilson intervals per
  bin and `ks_statistic`, `mean_pit`, `pit_variance` against the
  uniform 1/12, and an effect-size `diagnosis` in the frame
  attributes (`consistent_with_uniform`,
  `underdispersed_intervals_too_narrow`,
  `overdispersed_intervals_too_wide`, `forecasts_biased_low`,
  `forecasts_biased_high`, `insufficient_data`). The diagnosis
  uses effect-size thresholds rather than bin significance
  alone, because with thousands of rows and three predicted
  quantiles, interpolation alone bends the histogram enough to
  reject uniformity for a sound forecast. `dtq evaluate
  --pit-histogram` prints it. Measured on synthetic data
  (benchmarks/pit_histogram.py, 4 seeds, 4,000 train / 1,000
  calibration / 3,000 test chronological rows): the model read
  `consistent_with_uniform` on all 4 seeds (coverage 0.805, KS
  0.077, mean PIT 0.486, PIT variance 0.078), an 8-minute
  downward shift of every quantile read `forecasts_biased_low`
  on all 4 (mean PIT 0.830, KS 0.469, coverage 0.524), halved
  half-widths read `underdispersed_intervals_too_narrow` on all
  4 (variance 0.146, coverage 0.494), and doubled half-widths
  read `overdispersed_intervals_too_wide` on all 4 (variance
  0.026) while coverage rose to 0.974, which marginal coverage
  alone reads as better than nominal. Synthetic, not a real
  network.

## 0.8.0

- Per-quantile calibration and weighted interval score: interval
  coverage checks the outer pair together, so an interval whose
  asymmetry is flipped can cover at close to the nominal rate
  while its `p90` promise breaks far more often than the label
  allows, and no marginal number shows which side the misses land
  on. `quantile_calibration_report` checks each `pXX` on its own:
  the observed share of outcomes at or below the predicted
  quantile against its nominal rate, a Wilson score interval,
  mean pinball loss at that level, and a status flag
  (`forecasts_too_low`, `forecasts_too_high`,
  `consistent_with_nominal`, `insufficient_data` under `min_rows`
  rows, default 100). `dtq evaluate --quantile-calibration`
  prints it.
- `weighted_interval_score` is the proper score for a set of
  quantile forecasts rather than one interval: each symmetric
  pair around the median contributes its interval score weighted
  by `alpha / 2`, the median contributes half its absolute error,
  and the total is divided by `pairs + 0.5`. An unpaired quantile
  or a crossed row raises instead of being silently dropped or
  scored; `evaluate` reports it as
  `weighted_interval_score_minutes` when the predictions carry a
  `p50` and symmetric pairs, and omits the key otherwise.
  Measured on synthetic data (benchmarks/quantile_calibration.py,
  4 seeds, 4,000 train / 1,000 calibration / 3,000 test
  chronological rows): mirroring the model interval (same median,
  same width, half-widths swapped) moved coverage from 0.805 to
  0.783 at identical 16.9-minute mean width, but the observed
  rate at `p90` fell from 0.903 to 0.850 (15.0% of deliveries
  past the promise against the 10% allowed) and at `p10` from
  0.098 to 0.066, and weighted interval score rose from 3.312 to
  3.413. A constant-quantile forecast had the smallest
  per-quantile calibration gap of the three (0.016, coverage
  0.796) and the worst score by far (7.165 against 3.312),
  because its interval is 35.3 minutes wide for every delivery:
  calibration without sharpness is not a forecast. Synthetic, not
  a real network.

## 0.7.0

- Conditional coverage diagnostics and interval score: conformal
  calibration promises marginal coverage, so an interval too wide
  for easy deliveries and too narrow for hard ones can hit the
  nominal level overall while the hard rows absorb the misses, and
  every marginal metric reads fine. `conditional_coverage_report`
  splits labelled rows into equal-count bins by predicted interval
  width (`by="width"`) or predicted median (`by="median"`), easiest
  bin first, and reports per bin the conditioning range, row count,
  empirical coverage, a Wilson score interval, below/above miss
  rates, mean width, mean interval score, and a status flag with
  the same rules as `segment_coverage_report` (flagged only when
  the Wilson interval excludes the nominal level,
  `insufficient_data` under `min_bin` rows, default 100).
  Conditional coverage has no exact finite-sample guarantee for
  conformal intervals, so a flagged bin shows where the interval
  is misshaped rather than proving a calibration bug.
  `dtq evaluate --conditional-by width` prints the report.
- `interval_score` is the Winkler score, mean width plus 2/alpha
  per minute of miss, the proper scoring rule for ranking
  intervals that claim the same coverage; `evaluate` now reports
  it as `interval_score_minutes`. Measured on synthetic data
  (benchmarks/conditional_coverage.py, 4 seeds, 4,000 train /
  1,000 calibration / 3,000 test chronological rows, nominal
  0.80): a constant-width interval (median plus or minus one
  conformal half-width) calibrated on the same slice as the model
  interval covered 0.823 overall at 16.5 minutes mean width against
  the model interval at 0.805 and 16.9 minutes, but by
  predicted-width bin it covered 0.970 / 0.932 / 0.852 / 0.766 /
  0.592 from easiest to hardest fifth (spread 0.377), where the
  model interval covered 0.776 / 0.825 / 0.799 / 0.805 / 0.818
  (spread 0.066). Interval score was 26.429 constant against
  24.074 model, so the score penalises the misshape that marginal
  coverage and mean width both hide. Synthetic, not a real
  network.

## 0.6.0

- Adaptive conformal calibration for drift: split-conformal coverage
  holds under the calibration distribution, so a network that slows
  down after calibration undercovers until someone recalibrates on a
  fresh batch. `model.adapt_online(labelled_df)` folds labelled
  outcomes in as they arrive instead: rows are processed in
  `pickup_time` order, each outcome is scored against the interval
  currently promised, the miscoverage level moves by
  `step_size * (target_alpha - miss)` (adaptive conformal
  inference), and the adjustment is the conformal quantile of a
  rolling buffer of the most recent `buffer_size` conformity scores
  (default 2,000), seeded from the last `fit` or `calibrate_on`.
  The interval widens after misses and narrows after hits; the
  median forecast never moves. `step_size` defaults to 0.01 and is
  capped at 0.1, since larger steps oscillate instead of tracking.
  `calibration_summary()` now reports `adaptive_alpha`,
  `adaptive_updates`, and `calibration_scores_buffered`, and
  `calibrate_on` resets the adaptation. Global only: a model with
  `segment_column` set raises rather than leaving per-segment
  adjustments stale, and an uncalibrated model raises until
  `calibrate_on` has run. No exact coverage guarantee under
  arbitrary drift; a sustained `rolling_coverage` flag still means
  investigate. Measured on synthetic data
  (benchmarks/adaptive_conformal.py, 4 seeds, train 4,000 rows,
  2,500-row stream predicted in 100-row blocks before each block is
  folded in, 2,500-row holdout, nominal 0.80): an abrupt 1.35x
  slowdown dropped static stream coverage to 0.509 where adaptation
  held 0.794, and holdout coverage was 0.515 static against 0.766
  adapted, at a width cost of 17.0 to 30.1 minutes. With no drift,
  stream coverage was 0.805 static and 0.799 adapted at
  near-identical width (16.9 against 16.9 minutes). When the
  outcome spread halved, static stream coverage rose to 0.865 and
  adaptation brought it to 0.799, narrowing holdout width from 17.0
  to 15.7 minutes at 0.816 holdout coverage against 0.862 static.
  Slowdown stream coverage stayed between 0.777 and 0.794 for step
  sizes from 0.002 to 0.05. Synthetic, not a real network.

## 0.5.0

- Opt-in hourly weather features: `join_hourly_weather` appended
  `temperature_c` and `precipitation_mm`, but the feature builder
  ignored them, so joined data produced silently identical
  predictions. Now, when the training frame carries both columns,
  they are numeric features under those names, including through
  `dtq train` on a CSV with both columns. Training data with exactly
  one of the two raises instead of silently ignoring it; training
  data with neither keeps the previous feature set exactly, and
  weather columns that only appear at prediction time are ignored
  because the fitted model has no weights for them. A model fitted
  with weather requires both columns at prediction time and raises a
  clear error when they are missing. Missing measurements within the
  columns stay missing rather than becoming zero, since 0 mm and
  0 degrees are real measurements and an unmatched city/hour is not
  evidence for either; the gradient-boosted models handle missing
  values natively. Non-numeric or infinite weather values raise.
  Retrospective weather may not have been available at prediction
  time; docs/datasets.md keeps that caution. Measured on synthetic
  data (benchmarks/weather_features.py, hourly weather joined by
  city and hour, precipitation slows deliveries 6% per mm by
  construction, temperature has no effect, 4 seeds, 6,000 rows per
  seed, chronological split, nominal 0.80): MAE was 5.870 minutes
  without weather, 5.509 with weather, and 5.597 with both weather
  columns blanked on a random 20% of training and test rows; mean
  interval width was 19.003 / 18.110 / 18.222 minutes at coverage
  0.796 / 0.795 / 0.796. Coverage barely moves because conformal
  calibration already targets the nominal level; the gain shows up
  as sharper intervals and lower MAE. Synthetic, not a real network
  or a real weather effect.

## 0.4.0

- Segment coverage diagnostics: `segment_coverage_report` reports
  per-segment row count, empirical interval coverage, a Wilson score
  interval, below/above miss rates, mean width, and a status flag,
  sorted worst coverage gap first. A segment is flagged
  `undercovering` or `overcovering` only when the Wilson interval
  excludes the nominal level; segments under `min_segment` rows
  (default 100) report `insufficient_data` and are never flagged, so
  a small segment's noisy point estimate is not read as evidence.
  Missing segment values are their own row. This is the per-segment
  counterpart of `rolling_coverage`; `evaluate_by_segment` point
  estimates are unchanged. `dtq evaluate --segment-column city`
  prints the report.
- Small-segment partial pooling (opt-in): `segment_shrinkage=k`
  replaces the hard fallback below `min_segment_calibration` with a
  blend, weight n/(n+k) on the segment's own adjustment and the rest
  on the global one, for segments with at least 10 calibration rows.
  Default 0 keeps the previous behaviour exactly.
  `calibration_summary()` now reports each segment's
  `shrinkage_weight` (1.0 own, 0.0 fallback) and the configured
  shrinkage. A blended adjustment has no exact conformal guarantee.
  Measured on synthetic data (benchmarks/small_segment_calibration.py,
  volatile city outcomes scaled by 1.8 in calibration and test,
  4 seeds, 30 calibration draws each, nominal 0.80): a volatile
  segment with 40 calibration rows covered 0.137 under the hard
  fallback, 0.726 with shrinkage k=10, and 0.806 with its own
  adjustment; a steady segment among volatile ones covered
  0.997 / 0.957 / 0.798. The own adjustment from a few dozen rows
  (a lower `min_segment_calibration`) was closest to nominal in both
  scenarios and had the highest variance across calibration draws;
  shrinkage trades that variance for bias toward the pooled value
  and matched or beat the own adjustment on mean absolute gap per
  draw at several small sizes under a milder 1.25 scale. Synthetic,
  not a real network. `dtq train --segment-shrinkage 10` wires it
  through the CLI.

## 0.3.0

- Mondrian (per-segment) conformal calibration:
  `QuantileDeliveryModel(segment_column="city")` computes the
  split-conformal adjustment per segment instead of pooling every
  segment into one adjustment that overcovers steady segments and
  undercovers volatile ones. A segment with fewer than
  `min_segment_calibration` calibration rows (default 100), a
  segment unseen in calibration, and a missing segment value all
  fall back to the global adjustment.
  `model.calibration_summary()` reports each segment's calibration
  row count, the adjustment it actually gets, and whether that is
  the global fallback, so a segment that is not really
  Mondrian-calibrated cannot pass as one. `calibrate_on`
  recomputes the per-segment adjustments on local data with the
  same fallback, and `dtq train --segment-column city` wires it
  through the CLI. Per-segment coverage still only holds under
  that segment's calibration distribution; drift within a segment
  needs `rolling_coverage` monitoring and recalibration, same as
  the global adjustment. On synthetic data with one city's
  outcomes scaled by 1.8 in calibration and test (seed 42),
  per-city coverage was 0.756 / 0.833 / 0.802 against the 0.80
  nominal level, where the same model with one pooled adjustment
  covered 0.422 / 0.988 / 0.984; synthetic, not a real network.
- Coverage drift monitoring: `rolling_coverage` groups labelled
  outcomes into chronological windows and reports empirical interval
  coverage with a Wilson score interval, below/above miss rates, and
  mean width per window. Windows are flagged `undercovering` or
  `overcovering` only when the Wilson interval excludes the nominal
  level; windows below `min_window` rows (default 100) report
  `insufficient_data` and are never flagged.
- Local recalibration: `QuantileDeliveryModel.calibrate_on` recomputes
  the split-conformal adjustment on labelled local data without
  refitting, for launching a model trained elsewhere in a new city.
- Calibration-set size curve (`run_calibration_curve`,
  benchmarks/calibration_curve.py): coverage and width against 0 to
  10,000 calibration rows in chronological and cross-city settings.
  On public LaDe data (Jilin and Yantai, 5 seeds), 500 local rows
  bring cross-city coverage within about 0.01 of the 0.80 nominal
  level in both directions; small sets are unstable across seeds.
  Full method, tables, and limits in docs/benchmark.md.

## 0.2.0

- Conformal benchmark harness (`run_benchmark`, `summarise`,
  `constant_quantile_predictions`) comparing constant-quantile,
  uncalibrated, and split-conformal methods on chronological and
  cross-city splits over multiple seeds, with a coverage-width curve
  and per-segment breakdowns. Results on public LaDe data (Jilin and
  Yantai) and labelled synthetic data in docs/benchmark.md, reproduced
  by benchmarks/conformal_benchmark.py.
- LaDe adapter now handles the published LaDe-D CSV shape: accept GPS
  coordinates, bare lat/lng stop coordinates, aoi_id zones, and
  yearless timestamps (placeholder year). Optional
  `drop_incomplete=True` drops rows missing coordinates or timestamps.
- `QuantileDeliveryModel(calibrate=False)` for the uncalibrated
  quantile-regression baseline.

## 0.1.0

- Initial release: schema validation, synthetic data generator, feature
  engineering (distance, time-of-day, load, zone density), gradient-boosted
  quantile regression with split-conformal interval calibration, evaluation
  (pinball loss, coverage, MAE by segment, chronological and cross-city
  splits), Amazon Last Mile and LaDe adapters, and the `dtq` CLI.
