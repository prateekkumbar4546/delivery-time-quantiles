import copy
import unittest

import numpy as np
import pandas as pd

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    coverage,
    coverage_width_curve,
    evaluate,
    evaluate_by_segment,
    generate_synthetic,
    pinball_loss,
    rolling_coverage,
    segment_coverage_report,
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
