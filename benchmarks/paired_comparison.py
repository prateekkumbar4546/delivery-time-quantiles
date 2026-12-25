"""Paired score comparison: is the better mean score a real win?

Synthetic only; results demonstrate the comparison, not any real
delivery network:

    python benchmarks/paired_comparison.py

Each seed splits 8,000 chronological synthetic rows into 4,000
training rows, a 1,000-row calibration slice, and a 3,000-row test
slice. The model forecast is forecast A. Four variants are forecast
B on the same test rows:

- ``biased_low``: every predicted quantile shifted down by
  8 minutes.
- ``narrowed``: the interval half-widths halved around the same
  median.
- ``widened_2pct``: the interval half-widths widened by 2 percent,
  a near tie by construction.
- ``identical``: the model forecast itself, which must never read
  as a win for either side.

``biased_low_150_rows`` repeats the biased comparison on the first
150 test rows only, where the same failure has far less evidence
behind it. The question is whether ``paired_score_difference``
separates a clear loss from a near tie and from too little data,
instead of ranking mean scores and stopping. All variants use
``max_iter=60`` to keep the harness quick; the setting is the same
for every variant.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles import (  # noqa: E402
    QuantileDeliveryModel,
    generate_synthetic,
    paired_score_difference,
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
    y = test["delivery_minutes"].to_numpy(dtype=float)
    variants = {
        "biased_low": (y, base, base - 8.0),
        "narrowed": (y, base, scaled_predictions(base, 0.5)),
        "widened_2pct": (y, base, scaled_predictions(base, 1.02)),
        "identical": (y, base, base.copy()),
        "biased_low_150_rows": (y[:150], base.iloc[:150],
                                base.iloc[:150] - 8.0),
    }
    rows = []
    for name, (outcomes, forecast_a, forecast_b) in variants.items():
        result = paired_score_difference(
            outcomes, forecast_a, forecast_b, seed=seed
        )
        rows.append(
            {
                "seed": seed,
                "variant_b": name,
                "n": result["n"],
                "mean_wis_a": result["mean_score_a_minutes"],
                "mean_wis_b": result["mean_score_b_minutes"],
                "difference_b_minus_a": (
                    result["difference_b_minus_a_minutes"]
                ),
                "ci_low": result["difference_ci_low_minutes"],
                "ci_high": result["difference_ci_high_minutes"],
                "verdict": result["verdict"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    rows = [row for seed in range(args.seeds) for row in run_seed(seed)]
    frame = pd.DataFrame(rows)
    print("Per seed (synthetic, weighted interval score in minutes, "
          "difference is B minus A so positive means B is worse):")
    print(frame.round(3).to_string(index=False))
    print()
    print(f"Mean over {args.seeds} seeds:")
    print(
        frame.groupby("variant_b").mean(numeric_only=True).drop(
            columns=["seed"]
        ).round(3).to_string()
    )
    print()
    print("Verdict by variant and seed:")
    print(
        frame.pivot(index="variant_b", columns="seed",
                    values="verdict").to_string()
    )


if __name__ == "__main__":
    main()
