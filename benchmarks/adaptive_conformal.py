"""Adaptive conformal: does online adaptation repair drift coverage?

Synthetic only; results demonstrate the adaptation wiring, not any
real delivery network:

    python benchmarks/adaptive_conformal.py

Each seed trains on the first 4,000 chronological rows, then a
2,500-row stream arrives under one of three scenarios: no drift,
an abrupt slowdown (every delivery time scaled by 1.35 from the
first stream row), and an abrupt spread shrink (outcomes pulled
halfway toward the training median, so deliveries bunch up around
the typical time). The
static variant keeps the calibration adjustment from training.
The adaptive variant predicts each 100-row block before folding
that block's outcomes in with ``adapt_online``, so no outcome is
ever scored by an interval that has already seen it. A final
2,500-row holdout under the same scenario checks where each
variant ends up after the stream. All variants use
``max_iter=60`` to keep the harness quick; the setting is the
same for every variant, so the comparison is about calibration,
not the iteration count.

The comparison that matters is coverage against the 0.80 nominal
level at what width: adaptation should pull drifted coverage back
toward nominal, narrow the interval when the spread shrinks
instead of overcovering at the old width, and leave the no-drift
stream
near nominal without inflating width. A second table repeats the
slowdown at several step sizes, which is where the default step
size comes from.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles import (  # noqa: E402
    QuantileDeliveryModel,
    evaluate,
    generate_synthetic,
)

SCENARIOS = ["no_drift", "slowdown_1.35", "spread_halved"]


def apply_scenario(frame, scenario, centre):
    if scenario == "slowdown_1.35":
        return frame.assign(
            delivery_minutes=frame["delivery_minutes"] * 1.35
        )
    if scenario == "spread_halved":
        return frame.assign(
            delivery_minutes=centre
            + 0.5 * (frame["delivery_minutes"] - centre)
        )
    return frame
BLOCK = 100


def run_stream(model, stream, adapt: bool, step_size: float):
    """Predict the stream block by block, adapting after each block."""
    predictions = []
    for start in range(0, len(stream), BLOCK):
        block = stream.iloc[start:start + BLOCK]
        predictions.append(model.predict(block))
        if adapt:
            model.adapt_online(block, step_size=step_size)
    return pd.concat(predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="42,7,123,2024")
    parser.add_argument("--n", type=int, default=9000)
    parser.add_argument("--step-sizes", default="0.002,0.005,0.01,0.02,0.05")
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    step_sizes = tuple(
        float(s) for s in args.step_sizes.split(",") if s.strip()
    )

    rows = []
    step_rows = []
    for seed in seeds:
        df = generate_synthetic(n=args.n, seed=seed)
        df = df.sort_values("pickup_time").reset_index(drop=True)
        train, stream, holdout = (
            df.iloc[:4000], df.iloc[4000:6500], df.iloc[6500:9000]
        )
        base = QuantileDeliveryModel(max_iter=60).fit(train)
        centre = train["delivery_minutes"].median()
        for scenario in SCENARIOS:
            scaled_stream = apply_scenario(stream, scenario, centre)
            scaled_holdout = apply_scenario(holdout, scenario, centre)
            for variant, adapt in (("static", False), ("adaptive", True)):
                model = copy.deepcopy(base)
                stream_metrics = evaluate(
                    scaled_stream,
                    run_stream(model, scaled_stream, adapt, 0.01),
                )
                holdout_metrics = evaluate(
                    scaled_holdout, model.predict(scaled_holdout)
                )
                rows.append(
                    {
                        "seed": seed,
                        "scenario": scenario,
                        "variant": variant,
                        "stream_coverage": stream_metrics[
                            "interval_coverage"
                        ],
                        "stream_width": stream_metrics[
                            "mean_interval_width_minutes"
                        ],
                        "holdout_coverage": holdout_metrics[
                            "interval_coverage"
                        ],
                        "holdout_width": holdout_metrics[
                            "mean_interval_width_minutes"
                        ],
                    }
                )
            if scenario == "slowdown_1.35":
                for step_size in step_sizes:
                    model = copy.deepcopy(base)
                    stream_metrics = evaluate(
                        scaled_stream,
                        run_stream(model, scaled_stream, True, step_size),
                    )
                    holdout_metrics = evaluate(
                        scaled_holdout, model.predict(scaled_holdout)
                    )
                    step_rows.append(
                        {
                            "seed": seed,
                            "step_size": step_size,
                            "stream_coverage": stream_metrics[
                                "interval_coverage"
                            ],
                            "holdout_coverage": holdout_metrics[
                                "interval_coverage"
                            ],
                            "holdout_width": holdout_metrics[
                                "mean_interval_width_minutes"
                            ],
                        }
                    )
        print(f"seed {seed} done", flush=True)

    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["scenario", "variant"])
        .agg(
            stream_coverage=("stream_coverage", "mean"),
            stream_width=("stream_width", "mean"),
            holdout_coverage=("holdout_coverage", "mean"),
            holdout_width=("holdout_width", "mean"),
        )
        .reindex(
            pd.MultiIndex.from_product(
                [SCENARIOS, ["static", "adaptive"]]
            )
        )
    )
    print(
        f"\nSynthetic data, {len(seeds)} seeds, train 4,000 rows, "
        "stream 2,500 rows in 100-row blocks (predict, then adapt), "
        "holdout 2,500 rows, nominal coverage 0.80, step size 0.01."
    )
    print(summary.round(3).to_string())

    steps = pd.DataFrame(step_rows)
    step_summary = steps.groupby("step_size").agg(
        stream_coverage=("stream_coverage", "mean"),
        holdout_coverage=("holdout_coverage", "mean"),
        holdout_width=("holdout_width", "mean"),
    )
    print("\nSlowdown scenario by step size:")
    print(step_summary.round(3).to_string())


if __name__ == "__main__":
    main()
