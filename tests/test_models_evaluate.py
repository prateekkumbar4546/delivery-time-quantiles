import copy
import unittest

import numpy as np
import pandas as pd

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    conditional_coverage_report,
    coverage,
    coverage_width_curve,
    evaluate,
    evaluate_by_segment,
    generate_synthetic,
    interval_score,
    paired_score_difference,
    pinball_loss,
    pit_histogram_report,
    pit_values,
    quantile_calibration_report,
    rolling_coverage,
    segment_coverage_report,
    tail_exceedance_report,
    weighted_interval_score,
)
from delivery_time_quantiles.evaluate import cross_city_split, time_split


class TestMetrics(unittest.TestCase):
    def test_pinball_loss_optimum_and_symmetry(self):
        y = np.array([10.0, 20.0, 30.0])
        self.assertAlmostEqual(pinball_loss(y, y, 0.5), 0.0)
        # Under-prediction hurts more at high quantiles.
        self.assertGreater(
            pinball_loss(y, y - 5, 0.9), pinball_loss(y, y - 5, 0.1)
        )

    def test_coverage(self):
        self.assertEqual(coverage([1, 2, 3], [0, 0, 4], [2, 2, 5]), 2 / 3)

    def test_coverage_width_curve_on_synthetic_data(self):
        # Synthetic data only: wider intervals must cover at least as
        # much and be wider, and rows come back sorted by level.
        df = generate_synthetic(n=500, seed=7)
        y = df["delivery_minutes"].to_numpy(dtype=float)
        centre = np.median(y)
        curve = coverage_width_curve(
            y,
            {
                0.9: (np.full_like(y, centre - 30), np.full_like(y, centre + 30)),
                0.5: (np.full_like(y, centre - 5), np.full_like(y, centre + 5)),
            },
        )
        self.assertEqual(list(curve["nominal_coverage"]), [0.5, 0.9])
        self.assertEqual(list(curve["mean_width_minutes"]), [10.0, 60.0])
        self.assertLessEqual(curve.loc[0, "coverage"], curve.loc[1, "coverage"])
        self.assertTrue((curve["n"] == len(y)).all())

    def test_coverage_width_curve_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0], {})
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0], {1.5: ([0.0], [2.0])})
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0, 2.0], {0.8: ([0.0], [2.0])})
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0], {0.8: ([2.0], [0.0])})


def _monitor_frame(outcomes):
    """Labelled rows against a fixed 20 to 40 minute interval."""
    n = len(outcomes)
    df = pd.DataFrame(
        {
            "pickup_time": pd.date_range(
                "2026-01-01", periods=n, freq="h", tz="UTC"
            ),
            "delivery_minutes": np.asarray(outcomes, dtype=float),
        }
    )
    predictions = pd.DataFrame(
        {"p10": 20.0, "p50": 30.0, "p90": 40.0}, index=df.index
    )
    return df, predictions


class TestRollingCoverage(unittest.TestCase):
    def test_flags_coverage_drift_in_chronological_windows(self):
        # First window: 160 of 200 inside (nominal 0.80 from p10/p90),
        # misses split evenly. Second window: half the deliveries land
        # above the interval, the late-delivery failure mode.
        outcomes = [30.0] * 160 + [10.0] * 20 + [50.0] * 20
        outcomes += [30.0] * 100 + [50.0] * 100
        df, predictions = _monitor_frame(outcomes)
        # Reverse the input order: windows must follow pickup time,
        # not row order, and predictions must stay with their rows.
        order = df.index[::-1]
        monitor = rolling_coverage(
            df.loc[order], predictions.loc[order], window_size=200
        )
        self.assertEqual(list(monitor["n"]), [200, 200])
        self.assertTrue((monitor["nominal_coverage"] == 0.8).all())
        self.assertAlmostEqual(monitor.loc[0, "coverage"], 0.8)
        self.assertEqual(monitor.loc[0, "status"], "consistent_with_nominal")
        self.assertAlmostEqual(monitor.loc[0, "below_interval_rate"], 0.1)
        self.assertAlmostEqual(monitor.loc[0, "above_interval_rate"], 0.1)
        self.assertAlmostEqual(monitor.loc[1, "coverage"], 0.5)
        self.assertAlmostEqual(monitor.loc[1, "coverage_gap"], -0.3)
        self.assertAlmostEqual(monitor.loc[1, "above_interval_rate"], 0.5)
        self.assertEqual(monitor.loc[1, "status"], "undercovering")
        self.assertLess(monitor.loc[1, "coverage_ci_high"], 0.8)
        self.assertTrue(
            (monitor["coverage_ci_low"] <= monitor["coverage"]).all()
        )
        self.assertTrue(
            (monitor["coverage"] <= monitor["coverage_ci_high"]).all()
        )
        self.assertTrue((monitor["mean_width_minutes"] == 20.0).all())
        self.assertLess(
            monitor.loc[0, "window_end"], monitor.loc[1, "window_start"]
        )

    def test_flags_overcoverage_and_small_windows(self):
        df, predictions = _monitor_frame([30.0] * 200)
        monitor = rolling_coverage(df, predictions, window_size=200)
        self.assertEqual(monitor.loc[0, "status"], "overcovering")
        self.assertGreater(monitor.loc[0, "coverage_ci_low"], 0.8)

        # A small window never raises a drift flag, even when every
        # outcome misses: the sample cannot support the conclusion.
        df, predictions = _monitor_frame([50.0] * 50)
        monitor = rolling_coverage(df, predictions, window_size=200)
        self.assertEqual(monitor.loc[0, "n"], 50)
        self.assertEqual(monitor.loc[0, "coverage"], 0.0)
        self.assertEqual(monitor.loc[0, "status"], "insufficient_data")

    def test_overlapping_windows_and_nominal_override(self):
        df, predictions = _monitor_frame([30.0] * 300)
        monitor = rolling_coverage(
            df,
            predictions,
            nominal_coverage=0.5,
            window_size=200,
            step_size=100,
        )
        self.assertEqual(list(monitor["n"]), [200, 200])
        self.assertTrue((monitor["nominal_coverage"] == 0.5).all())

    def test_rejects_bad_inputs(self):
        df, predictions = _monitor_frame([30.0] * 10)
        with self.assertRaises(ValueError):
            rolling_coverage(df, predictions, window_size=0)
        with self.assertRaises(ValueError):
            rolling_coverage(df, predictions, nominal_coverage=1.5)
        with self.assertRaises(ValueError):
            rolling_coverage(df, predictions.iloc[:5])
        crossed = predictions.copy()
        crossed["p10"] = 45.0
        with self.assertRaises(ValueError):
            rolling_coverage(df, crossed)
        with self.assertRaises(ValueError):
            rolling_coverage(df.drop(columns=["delivery_minutes"]), predictions)
        bad_time = df.copy()
        bad_time["pickup_time"] = "not a time"
        with self.assertRaises(ValueError):
            rolling_coverage(bad_time, predictions)
        unnamed = predictions.rename(
            columns={"p10": "low", "p50": "mid", "p90": "high"}
        )
        with self.assertRaises(ValueError):
            rolling_coverage(df, unnamed)
        # The same bounds work once the nominal level is stated.
        monitor = rolling_coverage(
            df, unnamed, nominal_coverage=0.8, window_size=10, min_window=5
        )
        self.assertEqual(monitor.loc[0, "n"], 10)


class TestSegmentCoverageReport(unittest.TestCase):
    def _frame(self):
        # Fixed 20 to 40 minute interval (nominal 0.80 from p10/p90).
        segments = (
            ["city_ok"] * 200 + ["city_bad"] * 200 + ["city_wide"] * 200
            + ["city_small"] * 30 + [None] * 10
        )
        outcomes = (
            [30.0] * 160 + [10.0] * 20 + [50.0] * 20   # city_ok: 0.80
            + [30.0] * 100 + [50.0] * 100              # city_bad: 0.50
            + [30.0] * 200                             # city_wide: 1.00
            + [50.0] * 30                              # city_small: 0.00
            + [30.0] * 10                              # missing: 1.00
        )
        df = pd.DataFrame(
            {"city": segments, "delivery_minutes": outcomes}
        )
        predictions = pd.DataFrame(
            {"p10": 20.0, "p50": 30.0, "p90": 40.0}, index=df.index
        )
        return df, predictions

    def test_report_flags_segments_worst_gap_first(self):
        df, predictions = self._frame()
        report = segment_coverage_report(df, predictions, "city")
        # Worst coverage gap first; the missing-value rows are kept
        # as their own segment instead of being dropped.
        self.assertEqual(list(report.index[:2]), ["city_small", "city_bad"])
        self.assertEqual(len(report), 5)
        self.assertTrue(report.index.isna().any())
        self.assertTrue((report["nominal_coverage"] == 0.8).all())
        self.assertTrue((report["mean_width_minutes"] == 20.0).all())
        self.assertTrue(
            (report["coverage_ci_low"] <= report["coverage"]).all()
        )
        self.assertTrue(
            (report["coverage"] <= report["coverage_ci_high"]).all()
        )

        bad = report.loc["city_bad"]
        self.assertEqual(bad["n"], 200)
        self.assertAlmostEqual(bad["coverage"], 0.5)
        self.assertAlmostEqual(bad["coverage_gap"], -0.3)
        self.assertAlmostEqual(bad["above_interval_rate"], 0.5)
        self.assertEqual(bad["status"], "undercovering")
        self.assertLess(bad["coverage_ci_high"], 0.8)

        self.assertEqual(
            report.loc["city_ok", "status"], "consistent_with_nominal"
        )
        self.assertAlmostEqual(
            report.loc["city_ok", "below_interval_rate"], 0.1
        )
        self.assertEqual(report.loc["city_wide", "status"], "overcovering")
        # 30 rows all missing is still not a flag: the Wilson
        # interval is wide and min_segment gates the conclusion.
        small = report.loc["city_small"]
        self.assertEqual(small["coverage"], 0.0)
        self.assertEqual(small["status"], "insufficient_data")

    def test_predictions_matched_by_index(self):
        df = pd.DataFrame(
            {
                "city": ["a"] * 100 + ["b"] * 100,
                "delivery_minutes": [30.0] * 200,
            }
        )
        predictions = pd.DataFrame(
            {
                "p10": [20.0] * 100 + [25.0] * 100,
                "p90": [40.0] * 100 + [35.0] * 100,
            },
            index=df.index,
        )
        report = segment_coverage_report(
            df, predictions.iloc[::-1], "city"
        )
        self.assertEqual(report.loc["a", "mean_width_minutes"], 20.0)
        self.assertEqual(report.loc["b", "mean_width_minutes"], 10.0)

    def test_rejects_bad_inputs(self):
        df, predictions = self._frame()
        with self.assertRaises(ValueError):
            segment_coverage_report(df, predictions, "nowhere")
        with self.assertRaises(ValueError):
            segment_coverage_report(df, predictions, "city", min_segment=0)
        with self.assertRaises(ValueError):
            segment_coverage_report(df, predictions, "city", confidence=1.5)
        with self.assertRaises(ValueError):
            segment_coverage_report(df, predictions.iloc[:5], "city")
        crossed = predictions.copy()
        crossed["p10"] = 45.0
        with self.assertRaises(ValueError):
            segment_coverage_report(df, crossed, "city")
        unnamed = predictions.rename(
            columns={"p10": "low", "p50": "mid", "p90": "high"}
        )
        with self.assertRaises(ValueError):
            segment_coverage_report(df, unnamed, "city")
        report = segment_coverage_report(
            df, unnamed, "city", nominal_coverage=0.8
        )
        self.assertEqual(len(report), 5)


class TestIntervalScore(unittest.TestCase):
    def test_exact_score_and_miss_penalty(self):
        # Width 20 for every row. The inside row pays 20; each miss
        # is 10 minutes outside, and at nominal 0.80 a minute of
        # miss costs 2 / 0.2 = 10 minutes of width, so each miss
        # pays 20 + 100 = 120.
        score = interval_score(
            [30.0, 50.0, 10.0], [20.0] * 3, [40.0] * 3, 0.8
        )
        self.assertAlmostEqual(score, (20.0 + 120.0 + 120.0) / 3)
        # Widening to cover the misses exactly pays the new width
        # and nothing else, which beats paying the penalty here.
        self.assertAlmostEqual(
            interval_score([30.0, 50.0, 10.0], [10.0] * 3, [50.0] * 3, 0.8),
            40.0,
        )

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            interval_score([1.0], [0.0], [2.0], 1.0)
        with self.assertRaises(ValueError):
            interval_score([], [], [], 0.8)
        with self.assertRaises(ValueError):
            interval_score([1.0, 2.0], [0.0], [2.0, 3.0], 0.8)
        with self.assertRaises(ValueError):
            interval_score([1.0], [2.0], [0.0], 0.8)
        with self.assertRaises(ValueError):
            interval_score([float("nan")], [0.0], [2.0], 0.8)


class TestConditionalCoverageReport(unittest.TestCase):
    def _frame(self):
        # 1,000 rows in five width groups of 200. Marginal coverage
        # is exactly 0.80, but the narrowest group covers everything
        # and the widest covers under half: the conditional failure a
        # marginal metric cannot see.
        widths = np.repeat([10.0, 15.0, 20.0, 25.0, 30.0], 200)
        outcomes = np.concatenate(
            [
                [30.0] * 200,                    # bin 0: 1.00
                [30.0] * 170 + [60.0] * 30,      # bin 1: 0.85
                [30.0] * 170 + [60.0] * 30,      # bin 2: 0.85
                [30.0] * 170 + [60.0] * 30,      # bin 3: 0.85
                [30.0] * 90 + [60.0] * 110,      # bin 4: 0.45
            ]
        )
        df = pd.DataFrame({"delivery_minutes": outcomes})
        predictions = pd.DataFrame(
            {
                "p10": 30.0 - widths / 2,
                "p50": 30.0,
                "p90": 30.0 + widths / 2,
            },
            index=df.index,
        )
        return df, predictions

    def test_flags_conditional_failure_at_nominal_marginal(self):
        df, predictions = self._frame()
        self.assertAlmostEqual(
            coverage(
                df["delivery_minutes"], predictions["p10"], predictions["p90"]
            ),
            0.8,
        )
        report = conditional_coverage_report(df, predictions)
        self.assertEqual(list(report.index), [0, 1, 2, 3, 4])
        self.assertTrue((report["n"] == 200).all())
        self.assertTrue((report["condition"] == "width").all())
        self.assertEqual(
            list(report["bin_min_minutes"]), [10.0, 15.0, 20.0, 25.0, 30.0]
        )
        self.assertEqual(
            list(report["status"]),
            [
                "overcovering",
                "consistent_with_nominal",
                "consistent_with_nominal",
                "consistent_with_nominal",
                "undercovering",
            ],
        )
        self.assertAlmostEqual(report.loc[4, "coverage"], 0.45)
        self.assertAlmostEqual(report.loc[4, "above_interval_rate"], 0.55)
        # The hard bin also carries the worst interval score, even
        # though it was given the widest intervals.
        self.assertEqual(
            report["mean_interval_score_minutes"].idxmax(), 4
        )
        self.assertTrue(
            (report["coverage_ci_low"] <= report["coverage"]).all()
        )
        self.assertTrue(
            (report["coverage"] <= report["coverage_ci_high"]).all()
        )

    def test_by_median_and_index_matching(self):
        # Predicted median rises across rows; the longest deliveries
        # all land above their interval.
        medians = np.linspace(15.0, 60.0, 500)
        outcomes = medians.copy()
        outcomes[-100:] += 30.0
        df = pd.DataFrame({"delivery_minutes": outcomes})
        predictions = pd.DataFrame(
            {
                "p10": medians - 5.0,
                "p50": medians,
                "p90": medians + 5.0,
            },
            index=df.index,
        )
        report = conditional_coverage_report(
            df, predictions.iloc[::-1], by="median"
        )
        self.assertTrue((report["condition"] == "median").all())
        self.assertLess(
            report.loc[0, "bin_max_minutes"], report.loc[4, "bin_min_minutes"]
        )
        self.assertAlmostEqual(report.loc[0, "coverage"], 1.0)
        self.assertAlmostEqual(report.loc[4, "coverage"], 0.0)
        self.assertEqual(report.loc[4, "status"], "undercovering")

    def test_small_bins_are_not_flagged(self):
        df, predictions = self._frame()
        report = conditional_coverage_report(
            df.iloc[:100], predictions.iloc[:100], bins=5
        )
        self.assertTrue((report["n"] == 20).all())
        self.assertTrue((report["status"] == "insufficient_data").all())

    def test_rejects_bad_inputs(self):
        df, predictions = self._frame()
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, predictions, by="city")
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, predictions, bins=1)
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, predictions, bins=len(df) + 1)
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, predictions, min_bin=0)
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, predictions, confidence=1.5)
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, predictions.iloc[:5])
        crossed = predictions.copy()
        crossed["p10"] = 99.0
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, crossed)
        unnamed = predictions.rename(
            columns={"p10": "low", "p50": "mid", "p90": "high"}
        )
        with self.assertRaises(ValueError):
            conditional_coverage_report(df, unnamed)
        report = conditional_coverage_report(
            df, unnamed, nominal_coverage=0.8
        )
        self.assertEqual(len(report), 5)
        with self.assertRaises(ValueError):
            conditional_coverage_report(
                df, predictions[["p10", "p90"]], by="median"
            )


class TestQuantileCalibrationReport(unittest.TestCase):
    def _frame(self, shift=0.0):
        # 1,000 outcomes spread evenly over 0 to 100 minutes, with
        # constant quantile forecasts at the true levels. Shifting
        # every forecast up by the same amount keeps the p10/p90
        # interval covering the same share of outcomes while each
        # quantile stops meaning what it says.
        outcomes = np.tile(np.arange(0.5, 100.0), 10)
        df = pd.DataFrame({"delivery_minutes": outcomes})
        predictions = pd.DataFrame(
            {
                "p10": 10.0 + shift,
                "p50": 50.0 + shift,
                "p90": 90.0 + shift,
            },
            index=df.index,
        )
        return df, predictions

    def test_exact_quantiles_are_consistent(self):
        df, predictions = self._frame()
        report = quantile_calibration_report(df, predictions)
        self.assertEqual(list(report.index), ["p10", "p50", "p90"])
        self.assertEqual(
            list(report["observed_rate"]), [0.10, 0.50, 0.90]
        )
        self.assertTrue(
            (report["status"] == "consistent_with_nominal").all()
        )
        self.assertTrue((report["n"] == 1000).all())
        self.assertAlmostEqual(
            report.loc["p50", "mean_pinball_minutes"],
            pinball_loss(df["delivery_minutes"], predictions["p50"], 0.5),
        )

    def test_shifted_interval_hides_behind_nominal_coverage(self):
        df, predictions = self._frame(shift=8.0)
        # The interval still covers exactly 80% of outcomes...
        self.assertAlmostEqual(
            coverage(
                df["delivery_minutes"],
                predictions["p10"],
                predictions["p90"],
            ),
            0.80,
        )
        # ...but every quantile is really 8 points higher than its
        # label: the p90 promise is broken for 2% of deliveries,
        # not the 10% the label allows, and 18% land below p10.
        report = quantile_calibration_report(df, predictions)
        self.assertEqual(
            list(report["observed_rate"]), [0.18, 0.58, 0.98]
        )
        self.assertTrue(
            (report["status"] == "forecasts_too_high").all()
        )

    def test_forecasts_too_low_and_small_samples(self):
        df, predictions = self._frame(shift=-8.0)
        report = quantile_calibration_report(df, predictions)
        self.assertTrue(
            (report["status"] == "forecasts_too_low").all()
        )
        small = quantile_calibration_report(
            df.iloc[:50], predictions.iloc[:50]
        )
        self.assertTrue((small["status"] == "insufficient_data").all())

    def test_rejects_bad_inputs(self):
        df, predictions = self._frame()
        with self.assertRaises(ValueError):
            quantile_calibration_report(df, predictions, min_rows=0)
        with self.assertRaises(ValueError):
            quantile_calibration_report(df, predictions, confidence=1.5)
        with self.assertRaises(ValueError):
            quantile_calibration_report(df, predictions.iloc[:5])
        unnamed = predictions.rename(columns={"p10": "low"})
        with self.assertRaises(ValueError):
            quantile_calibration_report(df, unnamed)
        duplicated = predictions.rename(columns={"p50": "p10"})
        with self.assertRaises(ValueError):
            quantile_calibration_report(df, duplicated)


class TestWeightedIntervalScore(unittest.TestCase):
    def test_exact_score(self):
        # One interval pair (alpha 0.2, weight 0.1) plus the median
        # (weight 0.5), divided by 1.5. Outcomes 30/50/10 against
        # p10 20, p50 30, p90 40: interval score is
        # (20 + 120 + 120) / 3 and median absolute error is
        # (0 + 20 + 20) / 3.
        predictions = pd.DataFrame(
            {"p10": [20.0] * 3, "p50": [30.0] * 3, "p90": [40.0] * 3}
        )
        expected = (
            0.1 * (260.0 / 3) + 0.5 * (40.0 / 3)
        ) / 1.5
        self.assertAlmostEqual(
            weighted_interval_score([30.0, 50.0, 10.0], predictions),
            expected,
        )

    def test_inner_interval_and_median_both_count(self):
        # Same outer interval and median, worse inner interval:
        # the outer interval score cannot tell these apart, WIS can.
        y = [30.0] * 100
        sharp = pd.DataFrame(
            {
                "p10": [10.0] * 100, "p25": [25.0] * 100,
                "p50": [30.0] * 100, "p75": [35.0] * 100,
                "p90": [50.0] * 100,
            }
        )
        sloppy = sharp.copy()
        sloppy["p25"] = 12.0
        sloppy["p75"] = 48.0
        self.assertLess(
            weighted_interval_score(y, sharp),
            weighted_interval_score(y, sloppy),
        )
        biased = sharp.copy()
        biased["p50"] = 34.0
        self.assertLess(
            weighted_interval_score(y, sharp),
            weighted_interval_score(y, biased),
        )

    def test_evaluate_reports_it_only_when_defined(self):
        df = pd.DataFrame({"delivery_minutes": [30.0, 50.0, 10.0]})
        predictions = pd.DataFrame(
            {"p10": [20.0] * 3, "p50": [30.0] * 3, "p90": [40.0] * 3}
        )
        metrics = evaluate(df, predictions)
        self.assertAlmostEqual(
            metrics["weighted_interval_score_minutes"],
            weighted_interval_score(df["delivery_minutes"], predictions),
        )
        unpaired = predictions.drop(columns=["p50"])
        self.assertNotIn(
            "weighted_interval_score_minutes", evaluate(df, unpaired)
        )

    def test_rejects_bad_inputs(self):
        y = [30.0, 40.0]
        good = pd.DataFrame(
            {"p10": [20.0] * 2, "p50": [30.0] * 2, "p90": [40.0] * 2}
        )
        with self.assertRaises(ValueError):
            weighted_interval_score([], good.iloc[:0])
        with self.assertRaises(ValueError):
            weighted_interval_score(y, good.drop(columns=["p50"]))
        with self.assertRaises(ValueError):
            weighted_interval_score(y, good.drop(columns=["p90"]))
        crossed = good.copy()
        crossed["p10"] = 99.0
        with self.assertRaises(ValueError):
            weighted_interval_score(y, crossed)
        with self.assertRaises(ValueError):
            weighted_interval_score([30.0], good)


class TestPairedScoreDifference(unittest.TestCase):
    def _forecasts(self, n=400, seed=3):
        rng = np.random.default_rng(seed)
        y = rng.normal(30.0, 6.0, n)
        good = pd.DataFrame(
            {"p10": y - 8.0, "p50": y + rng.normal(0.0, 1.0, n),
             "p90": y + 8.0}
        )
        good["p50"] = good["p50"].clip(good["p10"], good["p90"])
        return y, good

    def test_means_match_the_scalar_scores(self):
        y, good = self._forecasts()
        shifted = good - 4.0
        result = paired_score_difference(y, good, shifted)
        self.assertAlmostEqual(
            result["mean_score_a_minutes"],
            weighted_interval_score(y, good),
        )
        self.assertAlmostEqual(
            result["mean_score_b_minutes"],
            weighted_interval_score(y, shifted),
        )
        self.assertAlmostEqual(
            result["difference_b_minus_a_minutes"],
            result["mean_score_b_minutes"]
            - result["mean_score_a_minutes"],
        )
        interval = paired_score_difference(
            y, good, shifted, score="interval_score"
        )
        self.assertAlmostEqual(
            interval["mean_score_a_minutes"],
            interval_score(y, good["p10"], good["p90"], 0.8),
        )

    def test_clearly_worse_forecast_loses_and_better_wins(self):
        y, good = self._forecasts()
        worse = paired_score_difference(y, good, good - 4.0)
        self.assertEqual(worse["verdict"], "a_better")
        self.assertGreater(worse["difference_ci_low_minutes"], 0.0)
        self.assertLess(worse["bootstrap_share_b_better"], 0.05)
        better = paired_score_difference(y, good - 4.0, good)
        self.assertEqual(better["verdict"], "b_better")
        self.assertLess(better["difference_ci_high_minutes"], 0.0)

    def test_identical_forecasts_are_never_a_win(self):
        y, good = self._forecasts()
        result = paired_score_difference(y, good, good.copy())
        self.assertEqual(result["difference_b_minus_a_minutes"], 0.0)
        self.assertEqual(result["difference_ci_low_minutes"], 0.0)
        self.assertEqual(result["difference_ci_high_minutes"], 0.0)
        self.assertEqual(result["verdict"], "inconclusive")

    def test_small_samples_report_insufficient_data(self):
        y, good = self._forecasts(n=20)
        result = paired_score_difference(y, good, good - 4.0)
        self.assertEqual(result["verdict"], "insufficient_data")
        self.assertEqual(result["n"], 20)

    def test_pairing_cancels_row_difficulty(self):
        # Both forecasts share the same large row-to-row score
        # swings; only a small constant separates them. An unpaired
        # comparison would drown that constant in the shared swings,
        # the paired interval must not.
        rng = np.random.default_rng(5)
        n = 300
        y = rng.normal(30.0, 25.0, n)
        base = pd.DataFrame(
            {"p10": [22.0] * n, "p50": [30.0] * n, "p90": [38.0] * n}
        )
        result = paired_score_difference(y, base, base + 0.5)
        width = (
            result["difference_ci_high_minutes"]
            - result["difference_ci_low_minutes"]
        )
        self.assertLess(width, 1.0)

    def test_block_bootstrap_runs_and_is_reproducible(self):
        y, good = self._forecasts()
        first = paired_score_difference(
            y, good, good - 1.0, block_size=20, seed=7
        )
        second = paired_score_difference(
            y, good, good - 1.0, block_size=20, seed=7
        )
        self.assertEqual(first, second)
        self.assertEqual(first["block_size"], 20)
        self.assertLessEqual(
            first["difference_ci_low_minutes"],
            first["difference_ci_high_minutes"],
        )

    def test_index_alignment_and_column_order(self):
        y, good = self._forecasts(n=100)
        shuffled = (good - 4.0).iloc[::-1][["p90", "p50", "p10"]]
        result = paired_score_difference(y, good, shuffled)
        self.assertAlmostEqual(
            result["mean_score_b_minutes"],
            weighted_interval_score(y, good - 4.0),
        )

    def test_rejects_bad_inputs(self):
        y, good = self._forecasts(n=100)
        with self.assertRaises(ValueError):
            paired_score_difference(y, good, good.drop(columns=["p90"]))
        with self.assertRaises(ValueError):
            paired_score_difference(y, good, good, score="mae")
        with self.assertRaises(ValueError):
            paired_score_difference(y, good, good, n_bootstrap=10)
        with self.assertRaises(ValueError):
            paired_score_difference(y, good, good, block_size=0)
        with self.assertRaises(ValueError):
            paired_score_difference(y, good, good, confidence=1.0)
        with self.assertRaises(ValueError):
            paired_score_difference(y[:-1], good, good)
        crossed = good.copy()
        crossed["p10"] = crossed["p90"] + 1.0
        with self.assertRaises(ValueError):
            paired_score_difference(y, good, crossed)
        with self.assertRaises(ValueError):
            paired_score_difference(
                y, good.drop(columns=["p50"]),
                good.drop(columns=["p50"]),
                score="median_absolute_error",
            )


class TestPitHistogram(unittest.TestCase):
    def _frame(self, y):
        return pd.DataFrame({"delivery_minutes": np.asarray(y, dtype=float)})

    def _predictions(self, n, p10=20.0, p50=30.0, p90=40.0):
        return pd.DataFrame(
            {"p10": [p10] * n, "p50": [p50] * n, "p90": [p90] * n}
        )

    def test_pit_values_at_and_between_quantiles(self):
        predictions = self._predictions(5)
        pit = pit_values([20.0, 25.0, 30.0, 35.0, 40.0], predictions)
        np.testing.assert_allclose(pit, [0.1, 0.3, 0.5, 0.7, 0.9])

    def test_pit_values_saturate_in_far_tails(self):
        predictions = self._predictions(2)
        pit = pit_values([-100.0, 200.0], predictions)
        np.testing.assert_allclose(pit, [0.0, 1.0])

    def test_uniform_outcomes_read_as_consistent(self):
        # Outcomes spread evenly across the claimed distribution:
        # PIT values are uniform by construction.
        rng = np.random.default_rng(3)
        u = rng.uniform(0.0, 1.0, size=4000)
        # Map u through the p10/p50/p90 sketch: below p10 and above
        # p90 the linear extension gives the same slope, so y built
        # from u in [0, 1] with kinks at the quantiles inverts it.
        y = np.piecewise(
            u,
            [u < 0.1, (u >= 0.1) & (u < 0.5), (u >= 0.5) & (u < 0.9), u >= 0.9],
            [
                lambda t: 20.0 - (0.1 - t) * 25.0,
                lambda t: 20.0 + (t - 0.1) * 25.0,
                lambda t: 30.0 + (t - 0.5) * 25.0,
                lambda t: 40.0 + (t - 0.9) * 25.0,
            ],
        )
        report = pit_histogram_report(self._frame(y), self._predictions(len(y)))
        self.assertEqual(report.attrs["diagnosis"], "consistent_with_uniform")
        self.assertLess(report.attrs["ks_statistic"], 0.03)
        self.assertAlmostEqual(report.attrs["mean_pit"], 0.5, delta=0.02)
        self.assertAlmostEqual(
            float(report["observed_share"].sum()), 1.0, places=9
        )

    def test_biased_low_forecasts_are_named(self):
        rng = np.random.default_rng(4)
        y = rng.normal(38.0, 5.0, size=2000)
        report = pit_histogram_report(self._frame(y), self._predictions(len(y)))
        self.assertEqual(report.attrs["diagnosis"], "forecasts_biased_low")
        self.assertGreater(report.attrs["mean_pit"], 0.65)

    def test_narrow_intervals_read_underdispersed(self):
        rng = np.random.default_rng(5)
        y = rng.normal(30.0, 10.0, size=2000)
        report = pit_histogram_report(
            self._frame(y), self._predictions(len(y), 28.0, 30.0, 32.0)
        )
        self.assertEqual(
            report.attrs["diagnosis"],
            "underdispersed_intervals_too_narrow",
        )
        self.assertGreater(
            report.attrs["pit_variance"], report.attrs["uniform_variance"]
        )

    def test_wide_intervals_read_overdispersed(self):
        rng = np.random.default_rng(6)
        y = rng.normal(30.0, 2.0, size=2000)
        report = pit_histogram_report(
            self._frame(y), self._predictions(len(y), 5.0, 30.0, 55.0)
        )
        self.assertEqual(
            report.attrs["diagnosis"], "overdispersed_intervals_too_wide"
        )

    def test_small_sample_is_insufficient_data(self):
        y = np.linspace(15.0, 45.0, 50)
        report = pit_histogram_report(self._frame(y), self._predictions(50))
        self.assertEqual(report.attrs["diagnosis"], "insufficient_data")

    def test_rejects_bad_inputs(self):
        predictions = self._predictions(3)
        with self.assertRaises(ValueError):
            pit_values([], predictions.iloc[:0])
        with self.assertRaises(ValueError):
            pit_values([30.0], predictions)
        with self.assertRaises(ValueError):
            pit_values([30.0] * 3, predictions.drop(columns=["p10", "p90"]))
        crossed = predictions.copy()
        crossed["p10"] = 99.0
        with self.assertRaises(ValueError):
            pit_values([30.0] * 3, crossed)
        with self.assertRaises(ValueError):
            pit_histogram_report(
                self._frame([30.0] * 3), predictions, bins=1
            )
        with self.assertRaises(ValueError):
            pit_histogram_report(
                self._frame([30.0] * 3), predictions, min_rows=0
            )
        with self.assertRaises(ValueError):
            pit_histogram_report(
                pd.DataFrame({"other": [1.0] * 3}), predictions
            )


class TestTailExceedanceReport(unittest.TestCase):
    def _frame(self, y):
        return pd.DataFrame(
            {"delivery_minutes": np.asarray(y, dtype=float)}
        )

    def _predictions(self, n, p10=20.0, p50=30.0, p90=40.0):
        return pd.DataFrame(
            {"p10": [p10] * n, "p50": [p50] * n, "p90": [p90] * n}
        )

    def test_hand_computed_breach_rate_and_excess(self):
        # 200 rows: 20 land 10 minutes below p10, 160 inside, 10 land
        # 2 minutes above p90 and 10 land 20 minutes above it. Both
        # tails breach at exactly the nominal 10 percent.
        y = [10.0] * 20 + [30.0] * 160 + [42.0] * 10 + [60.0] * 10
        report = tail_exceedance_report(
            self._frame(y), self._predictions(200)
        )
        upper = report.loc["upper"]
        self.assertEqual(upper["quantile"], "p90")
        self.assertAlmostEqual(upper["nominal_breach_rate"], 0.10)
        self.assertAlmostEqual(upper["breach_rate"], 0.10)
        self.assertEqual(upper["breach_count"], 20)
        self.assertEqual(upper["n"], 200)
        self.assertAlmostEqual(upper["mean_excess_minutes"], 11.0)
        self.assertAlmostEqual(upper["median_excess_minutes"], 11.0)
        self.assertAlmostEqual(upper["p90_excess_minutes"], 20.0)
        self.assertAlmostEqual(upper["max_excess_minutes"], 20.0)
        self.assertAlmostEqual(upper["expected_excess_minutes"], 1.1)
        self.assertEqual(upper["status"], "consistent_with_nominal")
        lower = report.loc["lower"]
        self.assertEqual(lower["quantile"], "p10")
        self.assertAlmostEqual(lower["breach_rate"], 0.10)
        self.assertAlmostEqual(lower["mean_excess_minutes"], 10.0)
        self.assertAlmostEqual(lower["expected_excess_minutes"], 1.0)
        self.assertEqual(lower["status"], "consistent_with_nominal")

    def test_expected_excess_is_rate_times_conditional_mean(self):
        rng = np.random.default_rng(11)
        y = rng.normal(34.0, 9.0, size=2000)
        report = tail_exceedance_report(
            self._frame(y), self._predictions(2000)
        )
        for _, row in report.iterrows():
            self.assertAlmostEqual(
                row["expected_excess_minutes"],
                row["breach_rate"] * row["mean_excess_minutes"],
            )
            self.assertLessEqual(
                row["breach_rate_ci_low"], row["breach_rate"]
            )
            self.assertGreaterEqual(
                row["breach_rate_ci_high"], row["breach_rate"]
            )

    def test_same_breach_rate_different_severity_is_separated(self):
        # Both forecasts break p90 on exactly 10 percent of rows, so
        # coverage and calibration read them as identical. One misses
        # by 2 minutes, the other by 40; the excess columns must not.
        mild = [30.0] * 180 + [42.0] * 20
        severe = [30.0] * 180 + [80.0] * 20
        mild_report = tail_exceedance_report(
            self._frame(mild), self._predictions(200)
        ).loc["upper"]
        severe_report = tail_exceedance_report(
            self._frame(severe), self._predictions(200)
        ).loc["upper"]
        self.assertEqual(
            mild_report["breach_rate"], severe_report["breach_rate"]
        )
        self.assertAlmostEqual(mild_report["mean_excess_minutes"], 2.0)
        self.assertAlmostEqual(severe_report["mean_excess_minutes"], 40.0)
        self.assertAlmostEqual(
            severe_report["expected_excess_minutes"],
            20 * mild_report["expected_excess_minutes"],
        )

    def test_breach_frequency_statuses_and_zero_breaches(self):
        # Every outcome above p90: the upper tail breaches far more
        # often than nominal and the lower tail never breaches, which
        # reports zero excesses rather than missing values.
        report = tail_exceedance_report(
            self._frame([50.0] * 200), self._predictions(200)
        )
        self.assertEqual(
            report.loc["upper", "status"],
            "breaches_more_often_than_nominal",
        )
        self.assertAlmostEqual(report.loc["upper", "breach_rate"], 1.0)
        self.assertAlmostEqual(
            report.loc["upper", "mean_excess_minutes"], 10.0
        )
        self.assertEqual(
            report.loc["lower", "status"],
            "breaches_less_often_than_nominal",
        )
        self.assertEqual(report.loc["lower", "breach_count"], 0)
        self.assertEqual(report.loc["lower", "mean_excess_minutes"], 0.0)
        self.assertEqual(
            report.loc["lower", "expected_excess_minutes"], 0.0
        )

    def test_small_sample_is_insufficient_data(self):
        report = tail_exceedance_report(
            self._frame([50.0] * 50), self._predictions(50)
        )
        self.assertTrue(
            (report["status"] == "insufficient_data").all()
        )

    def test_index_alignment(self):
        # Predictions shuffled by row but carrying the frame index
        # must be matched by index, not position.
        frame = self._frame([30.0, 90.0])
        predictions = pd.DataFrame(
            {"p10": [20.0, 20.0], "p50": [30.0, 30.0],
             "p90": [40.0, 100.0]}
        ).iloc[::-1]
        report = tail_exceedance_report(frame, predictions, min_rows=1)
        self.assertEqual(report.loc["upper", "breach_count"], 0)

    def test_rejects_bad_inputs(self):
        predictions = self._predictions(3)
        frame = self._frame([30.0] * 3)
        with self.assertRaises(ValueError):
            tail_exceedance_report(frame, predictions, min_rows=0)
        with self.assertRaises(ValueError):
            tail_exceedance_report(frame, predictions, confidence=1.0)
        with self.assertRaises(ValueError):
            tail_exceedance_report(
                self._frame([]), predictions.iloc[:0]
            )
        with self.assertRaises(ValueError):
            tail_exceedance_report(
                pd.DataFrame({"other": [1.0] * 3}), predictions
            )
        with self.assertRaises(ValueError):
            tail_exceedance_report(frame, predictions.iloc[:2])
        with self.assertRaises(ValueError):
            tail_exceedance_report(
                frame, predictions.drop(columns=["p10", "p90"])
            )
        crossed = predictions.copy()
        crossed["p10"] = 99.0
        with self.assertRaises(ValueError):
            tail_exceedance_report(frame, crossed)
        with self.assertRaises(ValueError):
            tail_exceedance_report(
                self._frame([30.0, float("nan"), 30.0]), predictions
            )
        renamed = predictions.rename(columns={"p90": "upper"})
        with self.assertRaises(ValueError):
            tail_exceedance_report(frame, renamed)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic(n=2500, seed=42)
        cls.train, cls.test = time_split(cls.df)
        cls.model = QuantileDeliveryModel().fit(cls.train)
        cls.predictions = cls.model.predict(cls.test)

    def test_predictions_ordered_and_positive(self):
        values = self.predictions.to_numpy()
        self.assertTrue((values > 0).all())
        self.assertTrue((values[:, 0] <= values[:, 1]).all())
        self.assertTrue((values[:, 1] <= values[:, 2]).all())

    def test_interval_coverage_near_nominal(self):
        metrics = evaluate(self.test, self.predictions)
        self.assertGreater(metrics["interval_coverage"], 0.70)
        self.assertAlmostEqual(
            metrics["interval_score_minutes"],
            interval_score(
                self.test["delivery_minutes"],
                self.predictions["p10"],
                self.predictions["p90"],
                0.8,
            ),
        )
        self.assertLess(metrics["interval_coverage"], 0.92)
        # Median forecast should be much better than predicting the mean.
        naive_mae = np.mean(
            np.abs(self.test["delivery_minutes"] - self.train["delivery_minutes"].mean())
        )
        self.assertLess(metrics["mae_minutes"], naive_mae)

    def test_evaluate_by_segment(self):
        by_city = evaluate_by_segment(self.test, self.predictions, "city")
        self.assertEqual(len(by_city), 3)
        self.assertIn("pinball_p50", by_city.columns)

    def test_cross_city_split(self):
        train, test = cross_city_split(self.df, "city_c")
        self.assertNotIn("city_c", set(train["city"]))
        model = QuantileDeliveryModel().fit(train)
        metrics = evaluate(test, model.predict(test))
        self.assertGreater(metrics["mae_minutes"], 0)
        with self.assertRaises(ValueError):
            cross_city_split(self.df, "nowhere")


class TestMondrianCalibration(unittest.TestCase):
    """Per-segment conformal calibration under a city shift.

    Synthetic data only. city_a outcomes are scaled up in both the
    calibration and test slices, so its spread is far wider than
    the other cities: a single pooled adjustment must undercover
    city_a and overcover the rest, while per-city adjustments can
    be right in each city at once. The global comparison uses the
    same fitted quantile models with the segment adjustments
    cleared, so the only difference is the calibration.
    """

    @classmethod
    def setUpClass(cls):
        df = generate_synthetic(n=6000, seed=42)
        train, rest = time_split(df, test_fraction=0.5)
        cls.cal = rest.iloc[:1500].copy()
        cls.test = rest.iloc[1500:].copy()
        for frame in (cls.cal, cls.test):
            mask = frame["city"] == "city_a"
            frame.loc[mask, "delivery_minutes"] *= 1.8
        cls.model = QuantileDeliveryModel(
            segment_column="city", max_iter=40
        ).fit(train)
        cls.model.calibrate_on(cls.cal)

    def global_only(self):
        model = copy.deepcopy(self.model)
        model.segment_adjustments_ = {}
        return model

    def test_segment_adjustments_reflect_segment_spread(self):
        summary = self.model.calibration_summary()
        self.assertEqual(summary["segment_column"], "city")
        self.assertEqual(
            sum(
                seg["calibration_rows"]
                for seg in summary["segments"].values()
            ),
            len(self.cal),
        )
        for seg in summary["segments"].values():
            self.assertFalse(seg["fallback"])
        city_a = summary["segments"]["city_a"]["adjustment_minutes"]
        others = [
            summary["segments"][city]["adjustment_minutes"]
            for city in ("city_b", "city_c")
        ]
        self.assertGreater(city_a, summary["global_adjustment_minutes"])
        self.assertTrue(
            all(
                adj < summary["global_adjustment_minutes"]
                for adj in others
            )
        )

    def test_per_segment_coverage_closer_to_nominal_than_global(self):
        mondrian = evaluate_by_segment(
            self.test, self.model.predict(self.test), "city"
        )
        pooled = evaluate_by_segment(
            self.test, self.global_only().predict(self.test), "city"
        )
        mondrian_gap = (mondrian["interval_coverage"] - 0.8).abs()
        pooled_gap = (pooled["interval_coverage"] - 0.8).abs()
        self.assertLess(mondrian_gap.mean(), pooled_gap.mean())
        self.assertLess(mondrian_gap.loc["city_a"],
                        pooled_gap.loc["city_a"])
        # The shifted city is the one the pooled adjustment fails.
        self.assertLess(pooled.loc["city_a", "interval_coverage"], 0.8)

    def test_small_segment_falls_back_to_global(self):
        model = copy.deepcopy(self.model)
        small_cal = pd.concat(
            [
                self.cal[self.cal["city"] != "city_c"],
                self.cal[self.cal["city"] == "city_c"].head(20),
            ]
        )
        model.calibrate_on(small_cal)
        summary = model.calibration_summary()
        self.assertTrue(summary["segments"]["city_c"]["fallback"])
        self.assertEqual(
            summary["segments"]["city_c"]["calibration_rows"], 20
        )
        self.assertEqual(
            summary["segments"]["city_c"]["adjustment_minutes"],
            summary["global_adjustment_minutes"],
        )
        self.assertFalse(summary["segments"]["city_a"]["fallback"])

    def test_shrinkage_blends_small_segment_adjustment(self):
        # city_a is the volatile segment; with only 40 calibration
        # rows the hard fallback gives it the pooled adjustment and
        # it covers far below nominal. Partial pooling with k=10
        # puts weight 40/50 on its own adjustment, landing between
        # the fallback and the own adjustment, and coverage moves
        # most of the way to nominal. Synthetic data only.
        small_cal = pd.concat(
            [
                self.cal[self.cal["city"] != "city_a"],
                self.cal[self.cal["city"] == "city_a"].head(40),
            ]
        )
        cliff = copy.deepcopy(self.model)
        cliff.calibrate_on(small_cal)
        shrunk = copy.deepcopy(self.model)
        shrunk.segment_shrinkage = 10.0
        shrunk.calibrate_on(small_cal)
        own = copy.deepcopy(self.model)
        own.min_segment_calibration = 10
        own.calibrate_on(small_cal)

        summary = shrunk.calibration_summary()
        self.assertEqual(summary["segment_shrinkage"], 10.0)
        city_a = summary["segments"]["city_a"]
        self.assertEqual(city_a["calibration_rows"], 40)
        self.assertAlmostEqual(city_a["shrinkage_weight"], 0.8)
        self.assertFalse(city_a["fallback"])
        global_adj = summary["global_adjustment_minutes"]
        own_adj = own.calibration_summary()["segments"]["city_a"][
            "adjustment_minutes"
        ]
        self.assertLess(global_adj, city_a["adjustment_minutes"])
        self.assertLess(city_a["adjustment_minutes"], own_adj)
        # Large segments keep nearly their own adjustment.
        city_b = summary["segments"]["city_b"]
        self.assertAlmostEqual(
            city_b["shrinkage_weight"],
            city_b["calibration_rows"] / (city_b["calibration_rows"] + 10),
        )

        def city_a_gap(model):
            by_city = evaluate_by_segment(
                self.test, model.predict(self.test), "city"
            )
            return abs(by_city.loc["city_a", "interval_coverage"] - 0.8)

        self.assertLess(city_a_gap(shrunk), city_a_gap(cliff))

    def test_shrinkage_still_falls_back_below_ten_rows(self):
        model = copy.deepcopy(self.model)
        model.segment_shrinkage = 10.0
        tiny_cal = pd.concat(
            [
                self.cal[self.cal["city"] != "city_c"],
                self.cal[self.cal["city"] == "city_c"].head(5),
            ]
        )
        model.calibrate_on(tiny_cal)
        summary = model.calibration_summary()
        self.assertTrue(summary["segments"]["city_c"]["fallback"])
        self.assertEqual(
            summary["segments"]["city_c"]["shrinkage_weight"], 0.0
        )
        self.assertEqual(
            summary["segments"]["city_c"]["adjustment_minutes"],
            summary["global_adjustment_minutes"],
        )

    def test_unseen_and_missing_segments_fall_back(self):
        rows = self.test.head(30).copy()
        rows["city"] = ["city_new"] * 15 + [None] * 15
        mondrian = self.model.predict(rows)
        pooled = self.global_only().predict(rows)
        pd.testing.assert_frame_equal(mondrian, pooled)

    def test_missing_segment_column_raises(self):
        with self.assertRaises(ValueError):
            self.model.predict(self.test.drop(columns=["city"]))
        with self.assertRaises(ValueError):
            self.model.calibrate_on(self.cal.drop(columns=["city"]))

    def test_bad_segment_arguments_raise(self):
        with self.assertRaises(ValueError):
            QuantileDeliveryModel(segment_column="")
        with self.assertRaises(ValueError):
            QuantileDeliveryModel(segment_column="city",
                                  min_segment_calibration=5)
        with self.assertRaises(ValueError):
            QuantileDeliveryModel(segment_column="city",
                                  min_segment_calibration=True)
        with self.assertRaises(ValueError):
            QuantileDeliveryModel(segment_column="city",
                                  segment_shrinkage=-1)
        with self.assertRaises(ValueError):
            QuantileDeliveryModel(segment_column="city",
                                  segment_shrinkage=float("nan"))
        with self.assertRaises(ValueError):
            QuantileDeliveryModel(segment_column="city",
                                  segment_shrinkage=True)

    def test_uncalibrated_model_has_no_segment_adjustments(self):
        model = copy.deepcopy(self.model)
        model.segment_adjustments_ = {}
        model.segment_calibration_counts_ = {}
        summary = model.calibration_summary()
        self.assertEqual(summary["segments"], {})


class TestAdaptiveConformal(unittest.TestCase):
    """Online adaptation under drift after calibration.

    Synthetic data only. The stream and holdout outcomes are shifted
    after training, which is the network changing under a model
    calibrated on the old distribution: the static adjustment must
    undercover after a slowdown (or overcover at the old width when
    the spread shrinks), and folding the stream outcomes in with
    adapt_online must pull holdout coverage back toward nominal.
    The holdout is never adapted on, so its coverage is out of
    sample.
    """

    @classmethod
    def setUpClass(cls):
        df = generate_synthetic(n=7000, seed=42)
        df = df.sort_values("pickup_time").reset_index(drop=True)
        cls.train = df.iloc[:3500]
        cls.stream = df.iloc[3500:5500]
        cls.holdout = df.iloc[5500:]
        cls.model = QuantileDeliveryModel(max_iter=60).fit(cls.train)

    def _scaled(self, frame, scale):
        return frame.assign(
            delivery_minutes=frame["delivery_minutes"] * scale
        )

    def test_adaptation_repairs_slowdown_coverage(self):
        stream = self._scaled(self.stream, 1.4)
        holdout = self._scaled(self.holdout, 1.4)
        static = evaluate(holdout, self.model.predict(holdout))
        model = copy.deepcopy(self.model)
        model.adapt_online(stream)
        adapted = evaluate(holdout, model.predict(holdout))
        self.assertLess(static["interval_coverage"], 0.65)
        self.assertGreater(
            adapted["interval_coverage"],
            static["interval_coverage"] + 0.15,
        )
        self.assertLess(
            abs(adapted["interval_coverage"] - 0.80),
            abs(static["interval_coverage"] - 0.80),
        )
        self.assertGreater(
            adapted["mean_interval_width_minutes"],
            static["mean_interval_width_minutes"],
        )

    def test_no_drift_adaptation_keeps_coverage_and_width(self):
        static = evaluate(self.holdout, self.model.predict(self.holdout))
        model = copy.deepcopy(self.model)
        model.adapt_online(self.stream)
        adapted = evaluate(self.holdout, model.predict(self.holdout))
        self.assertGreater(adapted["interval_coverage"], 0.70)
        self.assertLess(adapted["interval_coverage"], 0.90)
        self.assertLess(
            adapted["mean_interval_width_minutes"],
            static["mean_interval_width_minutes"] * 1.15,
        )

    def test_spread_shrink_narrows_the_interval(self):
        # Outcomes bunch up around the typical delivery time: the
        # static interval overcovers at the old width, and
        # adaptation should narrow it back toward nominal. (A pure
        # location shift the other way, every delivery faster by a
        # fixed share, misses below the interval instead and needs
        # a wider adjustment, same as a slowdown.)
        centre = self.train["delivery_minutes"].median()

        def shrink(frame):
            return frame.assign(
                delivery_minutes=centre
                + 0.5 * (frame["delivery_minutes"] - centre)
            )

        stream = shrink(self.stream)
        holdout = shrink(self.holdout)
        static = evaluate(holdout, self.model.predict(holdout))
        model = copy.deepcopy(self.model)
        model.adapt_online(stream)
        adapted = evaluate(holdout, model.predict(holdout))
        self.assertGreater(static["interval_coverage"], 0.85)
        self.assertLess(
            adapted["mean_interval_width_minutes"],
            static["mean_interval_width_minutes"],
        )
        self.assertLess(
            abs(adapted["interval_coverage"] - 0.80),
            abs(static["interval_coverage"] - 0.80),
        )

    def test_summary_state_and_calibrate_on_resets_it(self):
        model = copy.deepcopy(self.model)
        model.adapt_online(self._scaled(self.stream, 1.4))
        summary = model.calibration_summary()
        self.assertEqual(summary["adaptive_updates"], len(self.stream))
        self.assertLess(summary["adaptive_alpha"], 0.20)
        self.assertLessEqual(summary["calibration_scores_buffered"], 2000)
        model.calibrate_on(self.train.iloc[-500:])
        summary = model.calibration_summary()
        self.assertEqual(summary["adaptive_updates"], 0)
        self.assertAlmostEqual(summary["adaptive_alpha"], 0.20)

    def test_row_order_does_not_change_adaptation(self):
        # Rows are processed in pickup_time order, so a shuffled
        # batch adapts to the same adjustment as the sorted batch.
        stream = self._scaled(self.stream, 1.4)
        shuffled = stream.sample(frac=1.0, random_state=7)
        first = copy.deepcopy(self.model)
        second = copy.deepcopy(self.model)
        self.assertAlmostEqual(
            first.adapt_online(stream), second.adapt_online(shuffled)
        )

    def test_buffer_size_caps_the_score_buffer(self):
        model = copy.deepcopy(self.model)
        model.adapt_online(self.stream.iloc[:500], buffer_size=100)
        summary = model.calibration_summary()
        self.assertEqual(summary["calibration_scores_buffered"], 100)

    def test_adapt_online_rejects_bad_arguments_and_states(self):
        model = copy.deepcopy(self.model)
        for bad_step in (0, -0.01, 0.5, float("nan"), True):
            with self.assertRaises(ValueError):
                model.adapt_online(self.stream, step_size=bad_step)
        for bad_buffer in (10, True, 100.5):
            with self.assertRaises(ValueError):
                model.adapt_online(self.stream, buffer_size=bad_buffer)
        segmented = copy.deepcopy(self.model)
        segmented.segment_column = "city"
        with self.assertRaisesRegex(ValueError, "segment_column"):
            segmented.adapt_online(self.stream)
        uncalibrated = copy.deepcopy(self.model)
        uncalibrated.calibration_scores_ = []
        with self.assertRaisesRegex(RuntimeError, "calibrate_on"):
            uncalibrated.adapt_online(self.stream)


class TestWeatherModel(unittest.TestCase):
    """Synthetic only: precipitation slows deliveries by construction."""

    @classmethod
    def setUpClass(cls):
        df = generate_synthetic(n=4000, seed=42)
        rng = np.random.default_rng(42)
        precipitation = np.where(
            rng.random(len(df)) < 0.6, 0.0, rng.gamma(2.0, 2.0, len(df))
        )
        cls.df = df.assign(
            temperature_c=rng.normal(10.0, 5.0, len(df)),
            precipitation_mm=precipitation,
            delivery_minutes=(
                df["delivery_minutes"] * (1.0 + 0.08 * precipitation)
            ).round(2),
        )
        cls.train, cls.test = time_split(cls.df)
        cls.model = QuantileDeliveryModel(max_iter=80).fit(cls.train)

    def test_weather_is_used_and_missing_values_predict(self):
        self.assertEqual(
            self.model.features_.weather_columns_,
            ["temperature_c", "precipitation_mm"],
        )
        dry = self.test.assign(precipitation_mm=0.0)
        wet = self.test.assign(precipitation_mm=8.0)
        self.assertGreater(
            self.model.predict(wet)["p50"].mean(),
            self.model.predict(dry)["p50"].mean() + 1.0,
        )
        missing = self.test.assign(
            temperature_c=np.nan, precipitation_mm=np.nan
        )
        predictions = self.model.predict(missing)
        self.assertTrue(np.isfinite(predictions.to_numpy()).all())

    def test_predict_without_weather_columns_raises_clearly(self):
        with self.assertRaisesRegex(ValueError, "weather"):
            self.model.predict(
                self.test.drop(
                    columns=["temperature_c", "precipitation_mm"]
                )
            )


if __name__ == "__main__":
    unittest.main()
