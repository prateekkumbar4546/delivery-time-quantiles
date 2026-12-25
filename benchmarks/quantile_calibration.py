"""Quantile calibration: can nominal coverage hide a broken promise?

Synthetic only; results demonstrate the diagnostics, not any real
delivery network:

    python benchmarks/quantile_calibration.py

Each seed splits 8,000 chronological synthetic rows into 4,000
training rows, a 1,000-row calibration slice, and a 3,000-row test
slice. Three forecasts are judged on the same test rows:

- ``model``: the quantile model, recalibrated on the calibration
  slice with ``calibrate_on``.
- ``mirrored_interval``: the same median and the same interval
  width on every row, but with the two half-widths swapped, so the
  long upper tail the model predicts becomes a long lower tail
  instead. Coverage and mean width barely move; what changes is
  which side the misses land on.
- ``constant_quantile``: the training-set quantiles for every row,
  no features at all. Its quantiles are honest on average and its
  coverage is nominal, which is exactly why calibration alone is
  not a forecast: the weighted interval score prices the width it
  pays for that honesty.

The question is whether ``quantile_calibration_report`` separates
the mirrored interval from the model when marginal coverage cannot,
and whether the weighted interval score separates the constant
forecast from both. All variants use ``max_iter=60`` to keep the
harness quick; the setting is the same for every variant.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles import (  # noqa: E402
    QuantileDeliveryModel,
    constant_quantile_predictions,
    evaluate,
    generate_synthetic,
    quantile_calibration_report,
)


def mirrored_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Same median and width, half-widths swapped between sides."""
    median = predictions["p50"]
    return pd.DataFrame(
        {
            "p10": median - (predictions["p90"] - median),
            "p50": median,
            "p90": median + (median - predictions["p10"]),
        },
        index=predictions.index,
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
    base = model.predict(test)
    variants = {
        "model": base,
        "mirrored_interval": mirrored_predictions(base),
        "constant_quantile": constant_quantile_predictions(train, test),
    }
    rows = []
    for name, predictions in variants.items():
        metrics = evaluate(test, predictions)
        report = quantile_calibration_report(test, predictions)
        rows.append(
            {
                "seed": seed,
                "variant": name,
                "coverage": metrics["interval_coverage"],
                "mean_width_minutes": metrics[
                    "mean_interval_width_minutes"
                ],
                "interval_score_minutes": metrics[
                    "interval_score_minutes"
                ],
                "weighted_interval_score_minutes": metrics[
                    "weighted_interval_score_minutes"
                ],
                "p10_observed_rate": report.loc["p10", "observed_rate"],
                "p50_observed_rate": report.loc["p50", "observed_rate"],
                "p90_observed_rate": report.loc["p90", "observed_rate"],
                "max_abs_calibration_gap": float(
                    report["calibration_gap"].abs().max()
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    rows = [row for seed in range(args.seeds) for row in run_seed(seed)]
    frame = pd.DataFrame(rows)
    print("Per seed (synthetic, nominal p10/p50/p90 = 0.10/0.50/0.90):")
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
