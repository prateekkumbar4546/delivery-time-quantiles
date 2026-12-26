"""Smoke test for the offline coverage monitoring example."""

import subprocess
import sys
import unittest
from pathlib import Path


class CoverageMonitoringExampleTest(unittest.TestCase):
    def test_reports_future_windows_and_insufficient_data(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(root / "examples" / "coverage_monitoring.py")],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        self.assertIn("Synthetic data only", result.stdout)
        self.assertIn("monitoring: 1000 future rows", result.stdout)
        self.assertIn("pinball_p50:", result.stdout)
        self.assertIn("coverage_ci_low", result.stdout)
        self.assertIn("coverage_ci_high", result.stdout)
        rows = [
            line.split() for line in result.stdout.splitlines()
            if line.startswith("2026-")
        ]
        self.assertEqual(len(rows), 4)
        self.assertEqual([int(row[-5]) for row in rows], [320, 320, 320, 40])
        self.assertEqual(rows[-1][-1], "insufficient_data")
        for row in rows:
            coverage, lower, upper = map(float, row[-4:-1])
            self.assertLessEqual(0, lower)
            self.assertLessEqual(lower, coverage)
            self.assertLessEqual(coverage, upper)
            self.assertLessEqual(upper, 1)


if __name__ == "__main__":
    unittest.main()
