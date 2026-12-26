"""Command line interface: ``dtq demo|train|predict|evaluate``."""

from __future__ import annotations

import argparse
import json
import pickle
import sys

import pandas as pd

from .data import load_csv
from .evaluate import (
    conditional_coverage_report,
    cross_city_split,
    evaluate,
    evaluate_by_segment,
    pit_histogram_report,
    quantile_calibration_report,
    segment_coverage_report,
    tail_exceedance_report,
    time_split,
)
from .models import QuantileDeliveryModel
from .synthetic import generate_synthetic


def _print_metrics(metrics: dict) -> None:
    for key, value in metrics.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


def cmd_demo(args: argparse.Namespace) -> int:
    print("Synthetic demo data (not a real delivery network).")
    df = generate_synthetic(n=args.n, seed=args.seed)
    train, test = time_split(df)
    model = QuantileDeliveryModel().fit(train)
    predictions = model.predict(test)
    print(f"Trained on {len(train)} rows, tested on {len(test)} future rows.")
    print("Overall:")
    _print_metrics(evaluate(test, predictions))
    print("By city:")
    print(evaluate_by_segment(test, predictions, "city").round(3).to_string())
    held_out = sorted(df["city"].unique())[-1]
    train_x, test_x = cross_city_split(df, held_out)
    model_x = QuantileDeliveryModel().fit(train_x)
    print(f"Cross-city generalisation (held out {held_out}):")
    _print_metrics(evaluate(test_x, model_x.predict(test_x)))
    print("Sample predictions (minutes):")
    sample = pd.concat(
        [test[["city", "delivery_minutes"]].head(5).reset_index(drop=True),
         predictions.head(5).round(1).reset_index(drop=True)],
        axis=1,
    )
    print(sample.to_string(index=False))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    df = load_csv(args.csv, require_target=True)
    model = QuantileDeliveryModel(
        segment_column=args.segment_column,
        min_segment_calibration=args.min_segment_calibration,
        segment_shrinkage=args.segment_shrinkage,
    ).fit(df)
    with open(args.out, "wb") as fh:
        pickle.dump(model, fh)
    print(f"Trained on {len(df)} rows; model saved to {args.out}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    with open(args.model, "rb") as fh:
        model = pickle.load(fh)
    df = load_csv(args.csv)
    out = pd.concat([df[["order_id"]].reset_index(drop=True),
                     model.predict(df).round(2).reset_index(drop=True)], axis=1)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} predictions to {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    with open(args.model, "rb") as fh:
        model = pickle.load(fh)
    df = load_csv(args.csv, require_target=True)
    predictions = model.predict(df)
    metrics = evaluate(df, predictions)
    print(json.dumps(metrics, indent=2))
    if args.segment_column:
        print(f"Coverage by {args.segment_column} (worst gap first):")
        report = segment_coverage_report(
            df, predictions, args.segment_column
        )
        print(report.round(3).to_string())
    if args.quantile_calibration:
        print("Quantile calibration (observed share at or below "
              "each predicted quantile):")
        report = quantile_calibration_report(df, predictions)
        print(report.round(3).to_string())
    if args.pit_histogram:
        print("PIT histogram (observed share per bin against the "
              "uniform share):")
        report = pit_histogram_report(df, predictions)
        print(report.round(3).to_string(index=False))
        print(f"  ks_statistic: {report.attrs['ks_statistic']:.3f}")
        print(f"  mean_pit: {report.attrs['mean_pit']:.3f}")
        print(f"  pit_variance: {report.attrs['pit_variance']:.3f} "
              f"(uniform {report.attrs['uniform_variance']:.3f})")
        print(f"  diagnosis: {report.attrs['diagnosis']}")
    if args.tail_exceedance:
        print("Tail exceedance (breach rate and excess minutes past "
              "each outer quantile):")
        report = tail_exceedance_report(df, predictions)
        print(report.round(3).to_string())
    if args.conditional_by:
        print(
            f"Coverage by predicted {args.conditional_by} bin "
            "(easiest first):"
        )
        report = conditional_coverage_report(
            df, predictions, by=args.conditional_by
        )
        print(report.round(3).to_string())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dtq",
        description="Calibrated quantile forecasts for last-mile delivery time.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the offline synthetic demo")
    demo.add_argument("--n", type=int, default=4000)
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(func=cmd_demo)

    train = sub.add_parser("train", help="train on a toolkit-schema CSV")
    train.add_argument("--csv", required=True)
    train.add_argument("--out", required=True)
    train.add_argument(
        "--segment-column", default=None,
        help="calibrate the conformal adjustment per segment "
             "(Mondrian), for example city; small or unseen "
             "segments fall back to the global adjustment",
    )
    train.add_argument(
        "--min-segment-calibration", type=int, default=100,
        help="minimum calibration rows for a segment to get its "
             "own adjustment (default 100)",
    )
    train.add_argument(
        "--segment-shrinkage", type=float, default=0.0,
        help="partial pooling strength for segment calibration: "
             "a segment with n calibration rows gets weight "
             "n/(n+shrinkage) on its own adjustment and the rest "
             "on the global one, instead of the hard fallback "
             "below --min-segment-calibration (default 0, off)",
    )
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="predict quantiles for a CSV")
    predict.add_argument("--model", required=True)
    predict.add_argument("--csv", required=True)
    predict.add_argument("--out", required=True)
    predict.set_defaults(func=cmd_predict)

    evaluate_cmd = sub.add_parser("evaluate", help="evaluate a model on a CSV")
    evaluate_cmd.add_argument("--model", required=True)
    evaluate_cmd.add_argument("--csv", required=True)
    evaluate_cmd.add_argument(
        "--conditional-by", choices=["width", "median"], default=None,
        help="also print coverage conditional on predicted "
             "interval width or predicted median, in equal-count "
             "bins, easiest first",
    )
    evaluate_cmd.add_argument(
        "--quantile-calibration", action="store_true",
        help="also print per-quantile calibration: the observed "
             "share of outcomes at or below each predicted pXX "
             "against its nominal rate, with a Wilson interval "
             "and status flag",
    )
    evaluate_cmd.add_argument(
        "--pit-histogram", action="store_true",
        help="also print the PIT histogram of the claimed "
             "distribution: bin shares against uniform, KS "
             "statistic, mean PIT, variance and shape diagnosis",
    )
    evaluate_cmd.add_argument(
        "--tail-exceedance", action="store_true",
        help="also print tail exceedance: how often outcomes break "
             "each outer quantile against its nominal breach rate, "
             "and by how many minutes when they do",
    )
    evaluate_cmd.add_argument(
        "--segment-column", default=None,
        help="also print per-segment coverage with a Wilson "
             "interval and status flag, for example city",
    )
    evaluate_cmd.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
