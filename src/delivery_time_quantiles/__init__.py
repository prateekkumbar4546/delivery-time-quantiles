"""Calibrated quantile forecasts for last-mile delivery time."""

from .benchmark import (
    constant_quantile_predictions,
    run_benchmark,
    run_calibration_curve,
    summarise,
)
from .evaluate import (
    conditional_coverage_report,
    coverage,
    coverage_width_curve,
    evaluate,
    evaluate_by_segment,
    interval_score,
    paired_score_difference,
    pinball_loss,
    pit_histogram_report,
    pit_values,
    quantile_calibration_report,
    rolling_coverage,
    segment_coverage_report,
    tail_exceedance_report,
    weighted_interval_score,
)
from .features import FeatureBuilder, haversine_km
from .models import QuantileDeliveryModel
from .schema import validate
from .synthetic import generate_synthetic

__version__ = "0.11.0"
__all__ = [
    "FeatureBuilder",
    "constant_quantile_predictions",
    "QuantileDeliveryModel",
    "conditional_coverage_report",
    "coverage",
    "coverage_width_curve",
    "evaluate",
    "evaluate_by_segment",
    "generate_synthetic",
    "haversine_km",
    "interval_score",
    "paired_score_difference",
    "pinball_loss",
    "pit_histogram_report",
    "pit_values",
    "quantile_calibration_report",
    "rolling_coverage",
    "segment_coverage_report",
    "tail_exceedance_report",
    "run_benchmark",
    "run_calibration_curve",
    "summarise",
    "validate",
    "weighted_interval_score",
]
