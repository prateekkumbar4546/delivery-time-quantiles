"""PIT histogram: can coverage pass while the distribution is wrong?

Synthetic only; results demonstrate the diagnostic, not any real
delivery network:

    python benchmarks/pit_histogram.py

Each seed splits 8,000 chronological synthetic rows into 4,000
training rows, a 1,000-row calibration slice, and a 3,000-row test
slice. Four forecasts are judged on the same test rows:

- ``model``: the quantile model, recalibrated on the calibration
  slice with ``calibrate_on``.
- ``biased_low``: every predicted quantile shifted down by
  8 minutes, so deliveries systematically land high in the
  claimed distribution.
- ``narrowed``: the interval half-widths halved around the same
  median, so outcomes pile up outside the claimed tails.
- ``widened``: the half-widths doubled, so outcomes pile up in
  the middle of the claimed distribution.

The question is whether ``pit_histogram_report`` names each
failure from the histogram shape (mean PIT, variance against the
uniform 1/12, KS statistic) while marginal coverage alone only
says that something is off, and in the widened case reads as
better than nominal. All variants use ``max_iter=60`` to keep the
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
    evaluate,
    generate_synthetic,
    pit_histogram_report,
)


def scaled_predictions(
    predictions: pd.DataFrame, factor: float
) -> pd.DataFrame:
    """Same median, half-widths scaled by ``factor``."""
    median = predictions["p50"]
    return pd.DataFrame(
        {
            "p10": median - factor * (median - predictions["p10"]),
            "p50": median,
            "p90": median + factor * (predictions["p90"] - median),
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
        "biased_low": base - 8.0,
        "narrowed": scaled_predictions(base, 0.5),
        "widened": scaled_predictions(base, 2.0),
    }
    rows = []
    for name, predictions in variants.items():
        metrics = evaluate(test, predictions)
        report = pit_histogram_report(test, predictions)
        rows.append(
            {
                "seed": seed,
                "variant": name,
                "coverage": metrics["interval_coverage"],
                "mean_width_minutes": metrics[
                    "mean_interval_width_minutes"
                ],
                "ks_statistic": report.attrs["ks_statistic"],
                "mean_pit": report.attrs["mean_pit"],
                "pit_variance": report.attrs["pit_variance"],
                "diagnosis": report.attrs["diagnosis"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    rows = [row for seed in range(args.seeds) for row in run_seed(seed)]
    frame = pd.DataFrame(rows)
    print("Per seed (synthetic, nominal coverage 0.80, uniform PIT "
          "mean 0.5, variance 0.083):")
    print(frame.round(3).to_string(index=False))
    print()
    print(f"Mean over {args.seeds} seeds:")
    print(
        frame.groupby("variant").mean(numeric_only=True).drop(
            columns=["seed"]
        ).round(3).to_string()
    )
    print()
    print("Diagnosis by variant and seed:")
    print(
        frame.pivot(index="variant", columns="seed",
                    values="diagnosis").to_string()
    )


if __name__ == "__main__":
    main()
