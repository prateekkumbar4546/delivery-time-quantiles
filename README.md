# delivery-time-quantiles: calibrated last-mile delivery time forecasts

Calibrated quantile forecasts for last-mile delivery time. Instead of a
single "estimated 32 minutes" promise, predict a distribution, p10 / p50 /
p90, and measure whether the interval actually contains the truth as
often as it claims.

Built for researchers and practitioners working on fulfilment and
last-mile delivery-time prediction with **public data only**. No data is
bundled; a synthetic generator makes the quickstart run offline.

## Why quantiles?

Delivery promises are asymmetric: promising 30 minutes and taking 55 is
far worse than promising 40 and taking 35. Quantile regression optimises
the right loss for each promise level, and split-conformal calibration
adjusts the interval so its empirical coverage matches its nominal level.
This toolkit pairs the model with the evaluation discipline that usually
goes missing: pinball loss per quantile, interval coverage and width, MAE
by segment, chronological splits, and cross-city generalisation tests.

## Quickstart

```bash
git clone https://github.com/prateekkumbar4546/delivery-time-quantiles.git
cd delivery-time-quantiles
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/dtq demo
```

The demo trains on synthetic data, tests on future rows, breaks metrics
down by city, and runs a cross-city holdout. Example output (synthetic
data, seed 42, not a real delivery network):

```
Trained on 3000 rows, tested on 1000 future rows.
Overall:
  mae_minutes: 5.612
  median_absolute_error_minutes: 3.787
  mean_actual_minutes: 29.113
  pinball_p50: 2.806
  interval_coverage: 0.769
  mean_interval_width_minutes: 15.719
  interval_score_minutes: 26.494
  weighted_interval_score_minutes: 3.637
Cross-city generalisation (held out city_c):
  mae_minutes: 5.559
  interval_coverage: 0.698
```

Coverage below the nominal 0.80 on future and held-out-city data is the
point of measuring it: calibration holds under the training distribution,
and drift or a new city breaks it in ways MAE alone never shows.

## Library use

```python
from delivery_time_quantiles import QuantileDeliveryModel, evaluate, generate_synthetic
from delivery_time_quantiles.evaluate import time_split

df = generate_synthetic(n=4000, seed=42)   # or load your own CSV
train, test = time_split(df)
model = QuantileDeliveryModel(quantiles=(0.1, 0.5, 0.9)).fit(train)
predictions = model.predict(test)          # p10 / p50 / p90 columns
print(evaluate(test, predictions))
```

## CLI

```bash
dtq demo                                   # offline synthetic demo
dtq train    --csv orders.csv --out model.pkl
dtq predict  --model model.pkl --csv new_orders.csv --out predictions.csv
dtq evaluate --model model.pkl --csv labelled.csv --segment-column city --conditional-by width --quantile-calibration
```

## Input schema

One row per delivery stop / order:

| Column | Meaning |
|---|---|
| `order_id` | Unique id |
| `city` | City / market identifier |
| `pickup_lat`, `pickup_lon` | Pickup coordinates (decimal degrees) |
| `dropoff_lat`, `dropoff_lon` | Dropoff coordinates |
| `pickup_time` | Pickup timestamp (ISO 8601) |
| `package_weight_kg`, `package_volume_l`, `items_count` | Load |
| `zone_id` | Delivery zone identifier |
| `zone_density` | Optional: orders per zone-hour |
| `temperature_c`, `precipitation_mm` | Optional pair: hourly weather, opt-in features when both are present in training data |
| `delivery_minutes` | Target (required for training/evaluation) |

`delivery_time_quantiles.validate(df)` returns schema problems as a list
of strings. Adapters for Amazon Last Mile Routing Challenge route records
and LaDe style parcel CSVs live in `delivery_time_quantiles.data`; see
[docs/datasets.md](docs/datasets.md) for sources and licences.

## Features and model

- Haversine distance, log distance, cyclical hour, rush-hour and weekend
  flags, package load, load per item, zone density (learned from training
  data when not supplied), zone id, city indicators (unseen cities map to
  all-zero, enabling cross-city evaluation).
- Opt-in hourly weather: when training data carries both
  `temperature_c` and `precipitation_mm` (see
  [docs/datasets.md](docs/datasets.md) for the offline join), they are
  numeric features; training data with exactly one of them raises
  instead of silently ignoring it, and training data with neither keeps
  the feature set above exactly. Missing measurements stay missing
  rather than becoming zero, since 0 mm and 0 degrees are real values,
  and the gradient-boosted models handle missing values natively. A
  model fitted with weather requires both columns at prediction time.
  Retrospective weather may not have been available at prediction time,
  so verify availability before treating joined observations as live
  features. In the synthetic harness in
  benchmarks/weather_features.py (precipitation slows deliveries 6%
  per mm by construction, temperature has no effect, 4 seeds,
  chronological split), adding weather cut MAE from 5.870 to 5.509
  minutes and mean interval width from 19.003 to 18.110 at the same
  roughly 0.795 coverage against the 0.80 nominal level; blanking
  both weather columns on 20% of rows gave MAE 5.597 and width
  18.222. Synthetic, not a real network or a real weather effect.
- One `HistGradientBoostingRegressor` per quantile (scikit-learn),
  quantile-crossing removal, and split-conformal calibration of the outer
  interval on a held-out slice. `model.calibrate_on(local_df)` resets
  the adjustment on labelled local data without refitting, for a model
  arriving in a new city.
- Adaptive conformal calibration for drift after calibration:
  `model.adapt_online(labelled_df)` folds labelled outcomes in as they
  arrive (rows are processed in `pickup_time` order), moving the
  miscoverage level down after a miss and up after a hit and taking
  the adjustment from a rolling buffer of recent conformity scores,
  so the promised interval widens when outcomes start missing it
  and narrows when they bunch up inside it, instead of waiting for
  a recalibration batch. It changes only the interval width, never the median, and
  carries no exact coverage guarantee under arbitrary drift.
  `step_size` (default 0.01) trades reaction speed against width
  oscillation, and `calibration_summary()` reports the current level
  and update count. Global only: a model with `segment_column` set
  raises rather than leaving per-segment adjustments stale, and
  `calibrate_on` resets the adaptation. In the synthetic harness in
  benchmarks/adaptive_conformal.py (4 seeds, train 4,000 rows, then a
  2,500-row stream predicted in 100-row blocks before each block is
  folded in, then a 2,500-row holdout, nominal 0.80), an abrupt 1.35x
  slowdown dropped static stream coverage to 0.509 where adaptation
  held 0.794, and holdout coverage was 0.515 static against 0.766
  adapted, at a width cost of 17.0 to 30.1 minutes, which is the
  honest price of covering a slower network with an unchanged
  median. With no drift, stream coverage was 0.805 static and 0.799
  adapted at near-identical width. When the outcome spread halved,
  static coverage rose to 0.865 on the stream and adaptation brought
  it to 0.799 while narrowing holdout width from 17.0 to 15.7
  minutes. Stream coverage in the slowdown stayed between 0.777 and
  0.794 for step sizes from 0.002 to 0.05, so the default is a
  middle setting, not a tuned optimum. Synthetic, not a real
  network.
- Mondrian calibration with `QuantileDeliveryModel(segment_column="city")`:
  the conformal adjustment is computed per segment, so a volatile city
  gets a wider interval and a steady city a narrower one instead of
  both sharing a pooled adjustment that undercovers one and overcovers
  the other. Segments with fewer than `min_segment_calibration`
  calibration rows (default 100), unseen segments, and missing segment
  values fall back to the global adjustment, and
  `model.calibration_summary()` states per segment which adjustment it
  actually gets and whether that is the fallback. `dtq train
  --segment-column city` enables it from the CLI. Per-segment coverage
  still only holds under that segment's calibration distribution. On
  synthetic data with one city's outcomes scaled by 1.8 in calibration
  and test (seed 42, not a real network), per-city coverage was
  0.756 / 0.833 / 0.802 against the 0.80 nominal level, where the same
  model with one pooled adjustment covered 0.422 / 0.988 / 0.984.
- Small-segment partial pooling with `segment_shrinkage` (opt-in,
  default off): the fallback above is a cliff, so a segment just below
  `min_segment_calibration` gets the pooled adjustment even when its
  own rows say it behaves differently. With `segment_shrinkage=k`, a
  segment with n calibration rows (at least 10) gets weight n/(n+k)
  on its own adjustment and the rest on the global one, and
  `calibration_summary()` reports the weight. A blended adjustment has
  no exact conformal guarantee. In the synthetic harness in
  benchmarks/small_segment_calibration.py (volatile city scaled by
  1.8, 4 seeds, 30 calibration draws each), a volatile segment with
  40 calibration rows covered 0.137 under the hard fallback, 0.726
  with shrinkage k=10, and 0.806 with its own adjustment; a steady
  segment among volatile ones covered 0.997 / 0.957 / 0.798. When
  segments truly differ, the own adjustment from a few dozen rows
  (a lower `min_segment_calibration`) is closest to nominal, at the
  highest variance across calibration draws; shrinkage is the
  stability trade when segments are broadly similar (at a milder 1.25
  scale its mean absolute coverage gap per draw matched or beat the
  own adjustment at several small sizes). Synthetic, not a real
  network.
- Dependencies: numpy, pandas, scikit-learn only.

## Evaluation

- `pinball_loss` per quantile, the proper scoring rule for quantile
  forecasts.
- `coverage` and mean interval width, is the promise honest, and how
  sharp is it?
- `interval_score`, the Winkler score: mean width plus a penalty of
  2/alpha per minute of miss (10 minutes of width per minute missed
  at the 0.80 level). It is the proper scoring rule for an interval,
  so it ranks intervals claiming the same coverage without rewarding
  one that is merely wider or merely sharper. `evaluate` reports it
  as `interval_score_minutes`.
- `quantile_calibration_report`, per-quantile calibration: the
  share of outcomes at or below each predicted `pXX` against its
  nominal rate, with a Wilson score interval, mean pinball loss,
  and a status flag (`forecasts_too_low` when outcomes exceed the
  quantile more often than promised, `forecasts_too_high` when
  they fall below it more often, `insufficient_data` under
  `min_rows` rows, default 100). Interval coverage checks the
  outer pair together, so an interval with its asymmetry flipped
  can cover at close to the nominal rate while its `p90` promise
  is broken far more often than the label allows; this report is
  the check that separates the two. `dtq evaluate
  --quantile-calibration` prints it.
- `weighted_interval_score`, the proper score for a whole set of
  quantile forecasts: each symmetric pair around the median
  contributes its interval score weighted by `alpha / 2`, the
  median contributes half its absolute error, and the total is
  divided by `pairs + 0.5`. `evaluate` reports it as
  `weighted_interval_score_minutes` when the predictions carry a
  `p50` and symmetric pairs. In the synthetic harness in
  benchmarks/quantile_calibration.py (4 seeds, 4,000 train /
  1,000 calibration / 3,000 test chronological rows), mirroring
  the model interval (same median, same width, half-widths
  swapped) moved coverage only from 0.805 to 0.783 at identical
  16.9-minute mean width, but the observed rate at `p90` fell
  from 0.903 to 0.850, so 15.0% of deliveries broke the `p90`
  promise against the 10% the label allows, and at `p10` from
  0.098 to 0.066; weighted interval score rose from 3.312 to
  3.413. A constant-quantile forecast was the best calibrated of
  the three (largest per-quantile gap 0.016, coverage 0.796) and
  still scored 7.165, more than double the model, because
  calibration bought with a 35.3-minute interval for every
  delivery is not sharpness. Synthetic, not a real network.
- `pit_histogram_report`, the PIT histogram of the whole claimed
  distribution: each outcome is placed in the distribution its row
  claimed (0.5 at the predicted median, 0.9 at the predicted
  `p90`, linear interpolation between quantiles), and honest
  forecasts give a flat histogram over [0, 1]. The shape names
  the failure: mass at both ends means intervals too narrow, a
  hump in the middle means too wide, mass rising to one end means
  biased forecasts. The report carries bin shares with Wilson
  intervals plus `ks_statistic`, `mean_pit`, `pit_variance`
  against the uniform 1/12, and an effect-size `diagnosis` label
  in its attributes. `dtq evaluate --pit-histogram` prints it.
  In the synthetic harness in benchmarks/pit_histogram.py (4
  seeds, 4,000 train / 1,000 calibration / 3,000 test
  chronological rows), the model read `consistent_with_uniform`
  on every seed (coverage 0.805, KS 0.077, mean PIT 0.486),
  while shifting every quantile down 8 minutes read
  `forecasts_biased_low` (mean PIT 0.830, KS 0.469), halving the
  half-widths read `underdispersed_intervals_too_narrow` (PIT
  variance 0.146 against the uniform 0.083), and doubling them
  read `overdispersed_intervals_too_wide` (variance 0.026) even
  though coverage rose to 0.974, which marginal coverage alone
  reads as better than nominal. With only `p10`/`p50`/`p90` the
  interpolation is coarse, so the shape is a diagnostic, not a
  formal uniformity test. Synthetic, not a real network.
- `paired_score_difference`, whether one forecast actually beats
  another on the same rows: the per-row score difference (weighted
  interval score by default, or interval score, or median absolute
  error) cancels row difficulty that inflates or deflates both
  scores together, and a bootstrap over rows puts an interval on
  the mean difference, with a verdict of `a_better`, `b_better`,
  `inconclusive`, or `insufficient_data` under 30 rows. Identical
  forecasts return a difference of exactly zero and
  `inconclusive`, never a win. `block_size` above 1 resamples
  circular blocks of consecutive rows for time-correlated outcomes
  (one storm moving many deliveries at once), where resampling
  single rows would understate the uncertainty. In the synthetic
  harness in benchmarks/paired_comparison.py (4 seeds, 4,000 train
  / 1,000 calibration / 3,000 test chronological rows), shifting
  every quantile down 8 minutes lost by 2.569 weighted interval
  score minutes (95% interval 2.452 to 2.690) and halving the
  half-widths lost by 0.310 (0.265 to 0.356), both `a_better` on
  every seed, while widening the half-widths by 2 percent also
  read `a_better` on every seed at a difference of only 0.004
  minutes: a statistically clear win can be too small to matter,
  so read the difference against the mean scores, not just the
  verdict. Synthetic, not a real network.
- `tail_exceedance_report`, how badly the outer quantiles break,
  not just how often: for each of the two outermost predicted
  quantiles, the breach rate against its nominal rate (0.10 for
  `p90`, 0.10 for `p10`) with a Wilson score interval and a status
  flag, plus the excess distribution among breaches only (mean,
  median, 90th percentile, and maximum minutes past the bound) and
  `expected_excess_minutes`, the total excess spread over every
  delivery so forecasts with different breach rates stay
  comparable. Coverage counts a breach 2 minutes past the `p90`
  promise the same as one 40 minutes past it; this report separates
  the two. The status flag judges frequency only, because what
  severity is acceptable is an operations decision, not a
  calibration claim. `dtq evaluate --tail-exceedance` prints it. In
  the synthetic harness in benchmarks/tail_exceedance.py (4 seeds,
  4,000 train / 1,000 calibration / 3,000 test chronological rows),
  the model broke its `p90` on 9.7% of deliveries by a mean of
  5.7 minutes (expected excess 0.55 minutes per delivery), while a
  constant-quantile forecast broke its `p90` at nearly the same
  rate, 9.4%, but by a mean of 13.9 minutes (expected excess 1.32),
  because its breaches land on the hardest deliveries. Shifting
  every quantile down 8 minutes broke `p90` on 47.5% of deliveries
  at a similar conditional mean excess of 5.4 minutes, which the
  expected excess of 2.55 minutes per delivery is what exposes.
  Synthetic, not a real network.
- `coverage_width_curve`, empirical coverage and mean width for
  intervals at several nominal levels, for plotting the sharpness and
  coverage tradeoff.
- `evaluate_by_segment`, MAE/coverage by city, rush hour, or any column.
- `segment_coverage_report`, per-segment coverage with the uncertainty
  a point estimate hides: row count, empirical coverage, a Wilson
  score interval, below/above miss rates, mean width, and a status
  flag, sorted worst coverage gap first. A segment is flagged
  `undercovering` or `overcovering` only when the Wilson interval
  excludes the nominal level, and segments under `min_segment` rows
  (default 100) report `insufficient_data`, so 0.67 coverage on 30
  rows is not read the same way as 0.76 on 2,000. Missing segment
  values are reported as their own row. `dtq evaluate
  --segment-column city` prints it.
- `rolling_coverage`, coverage drift monitoring after calibration:
  labelled outcomes are grouped into chronological windows, each with
  empirical coverage, a Wilson score interval, the share of outcomes
  below and above the interval, and a status flag. A window is flagged
  `undercovering` or `overcovering` only when the Wilson interval
  excludes the nominal level, and windows under `min_window` rows
  (default 100) report `insufficient_data` instead of a flag, so small
  samples do not raise drift alarms. Outcomes above the interval are
  deliveries slower than promised; a sustained flag is the prompt to
  recalibrate on recent local data with `model.calibrate_on`, or to
  fold outcomes in continuously with `model.adapt_online`.
  Run the [coverage monitoring example](examples/coverage_monitoring.py)
  after the quickstart install:

  ```bash
  .venv/bin/python examples/coverage_monitoring.py
  ```

- `conditional_coverage_report`, coverage conditional on predicted
  difficulty: labelled rows split into equal-count bins by predicted
  interval width (`by="width"`, the model's own difficulty estimate)
  or predicted median (`by="median"`), each bin with coverage, a
  Wilson score interval, below/above miss rates, mean width, mean
  interval score, and a status flag, easiest bin first. Conformal
  calibration promises marginal coverage only, so an interval too
  wide for easy deliveries and too narrow for hard ones can hit the
  nominal level overall while the hard rows absorb the misses; this
  is the report that shows it. Bins under `min_bin` rows (default
  100) report `insufficient_data`. `dtq evaluate --conditional-by
  width` prints it. In the synthetic harness in
  benchmarks/conditional_coverage.py (4 seeds, 4,000 train /
  1,000 calibration / 3,000 test chronological rows, nominal 0.80),
  a constant-width interval calibrated on the same slice as the
  model interval covered 0.823 overall at 16.5 minutes mean width,
  close to the model interval at 0.805 and 16.9 minutes, but by
  predicted-width bin it covered 0.970 on the easiest fifth and
  0.592 on the hardest, a spread of 0.377, where the model interval
  stayed between 0.776 and 0.825 (spread 0.066). The interval score
  prices that misshape in one number: 26.429 for the constant
  interval against 24.074 for the model interval, even though the
  constant interval was slightly narrower on average. Synthetic,
  not a real network.
- `time_split`, train on the past, test on the future.
- `cross_city_split`, train on other cities, test on a city the model
  has never seen.

## Benchmark

A fixed conformal benchmark compares a constant-quantile baseline,
uncalibrated quantile regression, and split-conformal calibration on
chronological and cross-city splits over 5 seeds. On public LaDe data
(Jilin and Yantai, 40,000 rows, accept-to-completion minutes) the
conformal interval covers 0.799 against its 0.80 nominal level on
future data, where the uncalibrated interval covers 0.770; cross-city
coverage breaks in both directions (0.874 and 0.727), which is the
failure mode worth measuring before promising times in a new city.
Recalibrating on local data without refitting repairs that coverage:
500 labelled rows from the new city bring coverage within about 0.01
of nominal in both directions, and 2,500 rows make it stable across
seeds, at a width cost where the arriving model was overconfident.
Full tables, cleaning rules, and reproduction commands:
[docs/benchmark.md](docs/benchmark.md).

## Roadmap

- Traffic-speed feature adapters for public feeds.
- Route-sequence features (stop position, remaining stops) for
  multi-stop routes.
- Benchmarks on the remaining LaDe cities and Amazon Last Mile routes.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Public data only; synthetic
results must be labelled synthetic.

## Citation

If you use this software, please cite it:

```bibtex
@software{deliverytimequantiles2026,
  author = {Kumbar, Prateek Kumar},
  title = {delivery-time-quantiles},
  version = {0.11.0},
  year = {2026},
  url = {https://github.com/prateekkumbar4546/delivery-time-quantiles}
}
```

## License

MIT, see [LICENSE](LICENSE).
