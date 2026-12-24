"""Calibrated quantile forecasts for last-mile delivery time."""

from .benchmark import (
    constant_quantile_predictions,
    run_benchmark,
    run_calibration_curve,
    summarise,
)
from .evaluate import (
    coverage,
    coverage_width_curve,
    evaluate,
    evaluate_by_segment,
    pinball_loss,
    rolling_coverage,
    segment_coverage_report,
)
from .features import FeatureBuilder, haversine_km
from .models import QuantileDeliveryModel
from .schema import validate
from .synthetic import generate_synthetic

__version__ = "0.6.0"
__all__ = [
    "FeatureBuilder",
    "constant_quantile_predictions",
    "QuantileDeliveryModel",
    "coverage",
    "coverage_width_curve",
    "evaluate",
    "evaluate_by_segment",
    "generate_synthetic",
    "haversine_km",
    "pinball_loss",
    "rolling_coverage",
    "segment_coverage_report",
    "run_benchmark",
    "run_calibration_curve",
    "summarise",
    "validate",
]
