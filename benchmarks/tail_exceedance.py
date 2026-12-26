"""Tail exceedance: how badly does the p90 promise break?

Synthetic only; results demonstrate the report, not any real
delivery network:

    python benchmarks/tail_exceedance.py

Each seed splits 8,000 chronological synthetic rows into 4,000
training rows, a 1,000-row calibration slice, and a 3,000-row test
slice. Four forecasts are judged on the same test rows:

- ``model``: the calibrated model forecast.
- ``biased_low``: every predicted quantile shifted down by
  8 minutes, so the promise breaks more often.
- ``narrowed``: the interval half-widths halved around the same
  median, so the promise breaks more often and by more.
- ``constant``: the calibration-slice quantiles for every row,
  which can breach at close to the nominal rate while the breaches
  land on the hardest deliveries and run far past the bound.

Coverage and per-quantile calibration count the breaches. The
question is whether ``tail_exceedance_report`` separates how often
the upper quantile breaks from how many minutes late those
deliveries are against it. All variants use ``max_iter=60`` to
keep the harness quick; the setting is the same for every variant.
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
    generate_synthetic,
    tail_exceedance_report,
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
        "constant": constant_quantile_predictions(calibration, test),
    }
    rows = []
    for name, predictions in variants.items():
        report = tail_exceedance_report(test, predictions)
        for tail in ("lower", "upper"):
            row = report.loc[tail]
            rows.append(
                {
                    "seed": seed,
                    "variant": name,
                    "tail": tail,
                    "quantile": row["quantile"],
                    "nominal_breach_rate": row["nominal_breach_rate"],
                    "breach_rate": row["breach_rate"],
                    "breach_count": row["breach_count"],
                    "mean_excess_minutes": row["mean_excess_minutes"],
                    "median_excess_minutes": row["median_excess_minutes"],
                    "p90_excess_minutes": row["p90_excess_minutes"],
                    "expected_excess_minutes": (
                        row["expected_excess_minutes"]
                    ),
                    "status": row["status"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    rows = [row for seed in range(args.seeds) for row in run_seed(seed)]
    frame = pd.DataFrame(rows)
    print("Per seed (synthetic, excess is minutes past the outer "
          "quantile among breaches):")
    print(frame.round(3).to_string(index=False))
    print()
    print(f"Mean over {args.seeds} seeds:")
    print(
        frame.groupby(["variant", "tail"]).mean(numeric_only=True)
        .drop(columns=["seed"]).round(3).to_string()
    )
    print()
    print("Upper-tail status by variant and seed:")
    upper = frame[frame["tail"] == "upper"]
    print(
        upper.pivot(index="variant", columns="seed",
                    values="status").to_string()
    )


if __name__ == "__main__":
    main()
