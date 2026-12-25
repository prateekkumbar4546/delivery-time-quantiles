import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from delivery_time_quantiles import generate_synthetic


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "delivery_time_quantiles.cli", *args],
            capture_output=True, text=True, timeout=300,
        )

    def test_demo_runs(self):
        result = self.run_cli("demo", "--n", "1200")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("interval_coverage", result.stdout)
        self.assertIn("Cross-city", result.stdout)

    def test_train_predict_evaluate_roundtrip(self):
        df = generate_synthetic(n=1200, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "data.csv"
            df.to_csv(csv, index=False)
            model = tmp / "model.pkl"
            result = self.run_cli("train", "--csv", str(csv), "--out", str(model))
            self.assertEqual(result.returncode, 0, result.stderr)
            out = tmp / "preds.csv"
            result = self.run_cli(
                "predict", "--model", str(model), "--csv", str(csv),
                "--out", str(out),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("p50", out.read_text().splitlines()[0])
            result = self.run_cli(
                "evaluate", "--model", str(model), "--csv", str(csv),
                "--conditional-by", "width", "--quantile-calibration",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mae_minutes", result.stdout)
            self.assertIn("interval_score_minutes", result.stdout)
            self.assertIn("Coverage by predicted width bin", result.stdout)
            self.assertIn("weighted_interval_score_minutes", result.stdout)
            self.assertIn("Quantile calibration", result.stdout)

    def test_train_with_segment_column_calibrates_per_city(self):
        df = generate_synthetic(n=3000, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "data.csv"
            df.to_csv(csv, index=False)
            model_path = tmp / "model.pkl"
            result = self.run_cli(
                "train", "--csv", str(csv), "--out", str(model_path),
                "--segment-column", "city",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(model_path, "rb") as fh:
                model = pickle.load(fh)
            self.assertEqual(model.segment_column, "city")
            self.assertEqual(
                set(model.segment_adjustments_),
                {"city_a", "city_b", "city_c"},
            )
            summary = model.calibration_summary()
            self.assertTrue(
                all(
                    not seg["fallback"]
                    for seg in summary["segments"].values()
                )
            )


if __name__ == "__main__":
    unittest.main()
