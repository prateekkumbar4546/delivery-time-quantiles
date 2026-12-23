# Changelog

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
