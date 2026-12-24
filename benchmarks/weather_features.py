"""Weather features: does joining hourly weather change predictions?

Synthetic only; results demonstrate the feature wiring, not any real
delivery network or any real weather effect:

    python benchmarks/weather_features.py

Each seed generates synthetic deliveries, builds a synthetic hourly
weather table per city, joins it with ``join_hourly_weather``, and
slows deliveries by 6% per millimetre of precipitation at the pickup
hour (temperature is a noise column with no effect by construction).
Three models train on the same chronological training rows and are
scored on the same future rows: one without the weather columns, one
with them, and one with both weather columns blanked on a random 20%
of rows in training and test, which is the unmatched city/hour case
the join produces. All variants use ``max_iter=60`` to keep the
harness quick; the setting is the same for every variant, so the
comparison is about the feature set, not the iteration count. The
comparison that matters is whether the weather model recovers part
of the injected precipitation signal, and how much of that survives
missing measurements. Real weather joined
retrospectively may not have been available at prediction time; see
docs/datasets.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    evaluate,
    generate_synthetic,
)
from delivery_time_quantiles.data import join_hourly_weather
from delivery_time_quantiles.evaluate import time_split

WEATHER = ["temperature_c", "precipitation_mm"]
VARIANTS = ["no_weather", "weather", "weather_20pct_missing"]


def add_synthetic_weather(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Join synthetic city/hour weather and inject a precipitation effect."""
    rng = np.random.default_rng(seed + 10_000)
    hours = pd.date_range("2026-01-05", periods=29 * 24, freq="h", tz="UTC")
    rows = []
    for city in sorted(df["city"].unique()):
        wet = rng.random(len(hours)) >= 0.7
        rows.append(
            pd.DataFrame(
                {
                    "city": city,
                    "hour": hours,
                    "temperature_c": rng.normal(10.0, 5.0, len(hours)),
                    "precipitation_mm": np.where(
                        wet, rng.gamma(2.0, 1.5, len(hours)), 0.0
                    ),
                }
            )
        )
    joined = join_hourly_weather(df, pd.concat(rows, ignore_index=True))
    if joined[WEATHER].isna().any().any():
        raise AssertionError("synthetic weather table left unmatched rows")
    joined["delivery_minutes"] = (
        joined["delivery_minutes"]
        * (1.0 + 0.06 * joined["precipitation_mm"])
    ).round(2)
    return joined


def blank_weather(df: pd.DataFrame, seed: int, fraction: float = 0.2):
    out = df.copy()
    rng = np.random.default_rng(seed + 20_000)
    mask = rng.random(len(out)) < fraction
    out.loc[mask, WEATHER] = np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="42,7,123,2024")
    parser.add_argument("--n", type=int, default=6000)
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())

    rows = []
    for seed in seeds:
        df = add_synthetic_weather(generate_synthetic(n=args.n, seed=seed), seed)
        train, test = time_split(df)
        frames = {
            "no_weather": (
                train.drop(columns=WEATHER), test.drop(columns=WEATHER)
            ),
            "weather": (train, test),
            "weather_20pct_missing": (
                blank_weather(train, seed), blank_weather(test, seed + 1)
            ),
        }
        for variant in VARIANTS:
            variant_train, variant_test = frames[variant]
            model = QuantileDeliveryModel(max_iter=60).fit(variant_train)
            metrics = evaluate(variant_test, model.predict(variant_test))
            rows.append({"seed": seed, "variant": variant, **metrics})
        print(f"seed {seed} done", flush=True)

    results = pd.DataFrame(rows)
    summary = (
        results.groupby("variant")
        .agg(
            mae_minutes=("mae_minutes", "mean"),
            mae_sd=("mae_minutes", "std"),
            pinball_p50=("pinball_p50", "mean"),
            interval_coverage=("interval_coverage", "mean"),
            mean_width=("mean_interval_width_minutes", "mean"),
        )
        .reindex(VARIANTS)
    )
    print(
        f"\nSynthetic data, {len(seeds)} seeds, n={args.n} per seed, "
        "chronological split, nominal coverage 0.80. Precipitation "
        "slows deliveries 6% per mm by construction; temperature has "
        "no effect."
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
