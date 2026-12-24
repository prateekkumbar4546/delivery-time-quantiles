"""Conditional coverage: can marginal coverage hide hard-row misses?

Synthetic only; results demonstrate the diagnostics, not any real
delivery network:

    python benchmarks/conditional_coverage.py

Each seed splits 8,000 chronological synthetic rows into 4,000
training rows, a 1,000-row calibration slice, and a 3,000-row test
slice. Two intervals claim the same nominal 0.80 coverage on the
same median forecast, and both are calibrated on the same slice:

- ``model``: the quantile model interval, recalibrated on the
  calibration slice with ``calibrate_on``. Its width varies with
  predicted difficulty.
- ``constant_width``: the median plus or minus one half-width for
  every delivery, the split-conformal half-width of the median
  residuals on the calibration slice. Its width never varies.

Marginal coverage and mean width cannot separate them well, because
both are calibrated to the same level on the same data. The tables
that can are ``conditional_coverage_report`` binned by the model
interval width (the difficulty estimate both intervals are judged
against) and the interval score, which prices width and misses in
one proper scoring rule. The question is whether the constant
interval buys its marginal coverage by overcovering easy deliveries
and undercovering hard ones, and what that costs in score.
All variants use ``max_iter=60`` to keep the harness quick; the
setting is the same for every variant.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles import (  # noqa: E402
    QuantileDeliveryModel,
    conditional_coverage_report,
    evaluate,
    generate_synthetic,
)

NOMINAL = 0.8


def constant_width_predictions(model, calibration, test):
    """Median plus or minus one conformal half-width for every row."""
    calibration_predictions = model.predict(calibration)
    residuals = np.abs(
        calibration["delivery_minutes"].to_numpy(dtype=float)
        - calibration_predictions["p50"].to_numpy(dtype=float)
    )
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * NOMINAL) / n)
    half_width = np.quantile(residuals, level, method="higher")
    median = model.predict(test)["p50"]
    return pd.DataFrame(
        {
            "p10": median - half_width,
            "p50": median,
            "p90": median + half_width,
        },
        index=test.index,
    )


def run_seed(seed: int) -> list[dict]:
    df = (
        generate_synthetic(n=8000, seed=seed)
        .sort_values("pickup_time")
        .reset_index(drop=True)
    )
    train, calibration, test = df.iloc[:4000], df.iloc[4000:5000], df.iloc[5000:]
    model = QuantileDeliveryModel(max_iter=60).fit(train)
    model.calibrate_on(calibration)
    variants = {
        "model": model.predict(test),
        "constant_width": constant_width_predictions(model, calibration, test),
    }
    # Judge both against the model width bins: judging the constant
    # interval by its own width would put every row in one bin.
    difficulty = variants["model"]["p90"] - variants["model"]["p10"]
    rows = []
    for name, predictions in variants.items():
        metrics = evaluate(test, predictions)
        # The constant interval has one width, so its own width
        # bins would be meaningless; bin its rows by model width
        # rank instead, matching the model report bin for bin.
        if name == "model":
            report = conditional_coverage_report(test, predictions, bins=5)
            bin_coverage = report["coverage"].to_numpy()
        else:
            order = np.argsort(difficulty.to_numpy(), kind="stable")
            assignment = np.empty(len(test), dtype=int)
            assignment[order] = (np.arange(len(test)) * 5) // len(test)
            y = test["delivery_minutes"].to_numpy(dtype=float)
            lower = predictions["p10"].to_numpy(dtype=float)
            upper = predictions["p90"].to_numpy(dtype=float)
            bin_coverage = np.array(
                [
                    np.mean(
                        (y[assignment == b] >= lower[assignment == b])
                        & (y[assignment == b] <= upper[assignment == b])
                    )
                    for b in range(5)
                ]
            )
        rows.append(
            {
                "seed": seed,
                "variant": name,
                "coverage": metrics["interval_coverage"],
                "mean_width_minutes": metrics["mean_interval_width_minutes"],
                "interval_score_minutes": metrics["interval_score_minutes"],
                "bin_coverage_spread": float(
                    bin_coverage.max() - bin_coverage.min()
                ),
                **{
                    f"bin_{b}_coverage": float(bin_coverage[b])
                    for b in range(5)
                },
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    rows = [row for seed in range(args.seeds) for row in run_seed(seed)]
    frame = pd.DataFrame(rows)
    print("Per seed (synthetic, nominal 0.80):")
    print(frame.round(3).to_string(index=False))
    print()
    print(f"Mean over {args.seeds} seeds:")
    print(
        frame.groupby("variant").mean(numeric_only=True).drop(
            columns=["seed"]
        ).round(3).to_string()
    )


if __name__ == "__main__":
    main()
