"""Monitor calibrated delivery intervals on future synthetic data."""

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    evaluate,
    generate_synthetic,
    rolling_coverage,
)
from delivery_time_quantiles.evaluate import time_split


def main() -> None:
    train, future = time_split(generate_synthetic(n=4000, seed=42))
    # The model calibrates on a held-out slice of the past, not on future rows.
    model = QuantileDeliveryModel().fit(train)
    predictions = model.predict(future)

    print("Synthetic data only - not a real delivery network.")
    print(f"Fit/calibration: {len(train)} past rows; monitoring: {len(future)} future rows.")
    metrics = evaluate(future, predictions)
    for column in ("pinball_p10", "pinball_p50", "pinball_p90", "interval_coverage"):
        print(f"{column}: {metrics[column]:.3f}")

    # Default 500-row windows divide this holdout exactly. Use smaller
    # windows to demonstrate a 40-row final window below min_window=100,
    # even if the default windows do not flag drift on a given installation.
    # Keep the synthetic data and predictions unchanged.
    report = rolling_coverage(future, predictions, window_size=320)
    columns = [
        "window_start", "window_end", "n", "coverage",
        "coverage_ci_low", "coverage_ci_high", "status",
    ]
    print("\nNominal coverage: 0.80; Wilson confidence level: 0.95")
    print(report[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\ninsufficient_data: fewer than 100 outcomes; descriptive only.")
    print("A coverage flag is a reason to investigate, not proof of drift.")


if __name__ == "__main__":
    main()
