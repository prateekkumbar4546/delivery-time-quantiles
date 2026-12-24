"""Small-segment calibration: hard fallback vs own vs shrinkage.

Synthetic only; results demonstrate the calibration rules, not any
real delivery network:

    python benchmarks/small_segment_calibration.py
    python benchmarks/small_segment_calibration.py --scale 1.25

One city's outcomes are scaled in calibration and test, so its spread
differs from the pooled average, and that city (volatile scenario) or
a steady city among scaled ones (steady scenario) is given only m
calibration rows. Four rules set its conformal adjustment: the hard
fallback to the global adjustment below 100 rows (the default), the
segment's own adjustment at any m (a low
``min_segment_calibration``), and partial pooling with shrinkage
strength k=10 or k=25 (``segment_shrinkage``). Each seed fits one
model; calibration subsamples are redrawn per repetition, and the
table reports mean test coverage of the small segment plus the mean
absolute coverage gap per draw, which is where calibration-draw
variance shows up. The adjustment formula mirrors
``QuantileDeliveryModel._adjustment_for`` applied to conformity
scores from the uncalibrated model's outer interval.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles import QuantileDeliveryModel, generate_synthetic
from delivery_time_quantiles.evaluate import time_split

NOMINAL = 0.8
RULES = ["hard_fallback", "own", "shrink_k10", "shrink_k25"]


def adjustment(scores: np.ndarray) -> float:
    level = min(1.0, np.ceil((len(scores) + 1) * NOMINAL) / len(scores))
    return float(np.quantile(scores, level))


def scenario_rows(raw_cal, y_cal, city_cal, raw_test, y_test, city_test,
                  scaled, small, scale, seed, sizes, reps):
    y_cal = y_cal.copy()
    y_test = y_test.copy()
    for city in scaled:
        y_cal[city_cal == city] *= scale
        y_test[city_test == city] *= scale
    cal_scores = np.maximum(raw_cal[:, 0] - y_cal, y_cal - raw_cal[:, -1])
    test_scores = np.maximum(raw_test[:, 0] - y_test, y_test - raw_test[:, -1])
    test_mask = city_test == small
    small_idx = np.flatnonzero(city_cal == small)
    other_idx = np.flatnonzero(city_cal != small)
    rng = np.random.default_rng(seed)
    rows = []
    for m in sizes:
        for _ in range(reps):
            take = rng.choice(small_idx, size=m, replace=False)
            global_adj = adjustment(
                cal_scores[np.concatenate([other_idx, take])]
            )
            own_adj = adjustment(cal_scores[take])
            rules = {
                "hard_fallback": global_adj if m < 100 else own_adj,
                "own": own_adj,
            }
            for k in (10, 25):
                weight = m / (m + k)
                rules[f"shrink_k{k}"] = (
                    weight * own_adj + (1 - weight) * global_adj
                )
            for rule, adj in rules.items():
                rows.append(
                    {
                        "m": m,
                        "rule": rule,
                        "coverage": float(
                            np.mean(test_scores[test_mask] <= adj)
                        ),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="42,7,123,2024")
    parser.add_argument("--sizes", default="15,25,40,60,99,150,300")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument(
        "--scale", type=float, default=1.8,
        help="outcome scale for the volatile cities (default 1.8)",
    )
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())

    scenarios = {
        "volatile small segment (city_a scaled, city_a small)": (
            ("city_a",), "city_a"
        ),
        "steady small segment (city_a+city_c scaled, city_b small)": (
            ("city_a", "city_c"), "city_b"
        ),
    }
    all_rows = {name: [] for name in scenarios}
    for seed in seeds:
        df = generate_synthetic(n=9000, seed=seed)
        train, rest = time_split(df, test_fraction=0.5)
        cal, test = rest.iloc[:2250], rest.iloc[2250:]
        model = QuantileDeliveryModel(
            calibrate=False, max_iter=40
        ).fit(train)
        raw_cal = model.predict(cal)[["p10", "p90"]].to_numpy()
        raw_test = model.predict(test)[["p10", "p90"]].to_numpy()
        for name, (scaled, small) in scenarios.items():
            all_rows[name] += scenario_rows(
                raw_cal,
                cal["delivery_minutes"].to_numpy(dtype=float),
                cal["city"].to_numpy(),
                raw_test,
                test["delivery_minutes"].to_numpy(dtype=float),
                test["city"].to_numpy(),
                scaled, small, args.scale, seed, sizes, args.reps,
            )
        print(f"seed {seed} done", flush=True)

    print(f"\nSynthetic data, scale {args.scale}, nominal {NOMINAL}, "
          f"{len(seeds)} seeds x {args.reps} calibration draws.")
    for name, rows in all_rows.items():
        out = pd.DataFrame(rows)
        out["abs_gap"] = (out["coverage"] - NOMINAL).abs()
        summary = (
            out.groupby(["m", "rule"])
            .agg(coverage=("coverage", "mean"),
                 abs_gap=("abs_gap", "mean"))
            .reset_index()
        )
        print(f"\n{name}\nmean coverage:")
        print(summary.pivot(index="m", columns="rule",
                            values="coverage")[RULES].round(3).to_string())
        print("mean absolute coverage gap per draw:")
        print(summary.pivot(index="m", columns="rule",
                            values="abs_gap")[RULES].round(3).to_string())


if __name__ == "__main__":
    main()
