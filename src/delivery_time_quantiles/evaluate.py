"""Evaluation metrics and honest data splits."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from .schema import TARGET_COLUMN


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    """Pinball (quantile) loss; lower is better, optimum at the quantile."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def coverage(y_true, lower, upper) -> float:
    """Fraction of true values inside [lower, upper]."""
    y_true = np.asarray(y_true, dtype=float)
    inside = (y_true >= np.asarray(lower, dtype=float)) & (
        y_true <= np.asarray(upper, dtype=float)
    )
    return float(np.mean(inside))


def coverage_width_curve(y_true, intervals) -> pd.DataFrame:
    """Coverage and mean width for intervals at several nominal levels.

    ``intervals`` maps a nominal coverage level (for example 0.8 for an
    80% interval) to a ``(lower, upper)`` pair of array-like bounds.
    Returns one row per level, sorted by level, so the sharpness and
    coverage tradeoff can be plotted directly. A well calibrated set of
    intervals has empirical coverage close to the nominal level at the
    smallest mean width.
    """
    y = np.asarray(y_true, dtype=float)
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    if not intervals:
        raise ValueError("intervals must contain at least one level")
    rows = []
    for level, bounds in intervals.items():
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError(f"nominal level must be in (0, 1), got {level}")
        lower, upper = bounds
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if lower.shape != y.shape or upper.shape != y.shape:
            raise ValueError("interval bounds must match y_true in shape")
        if np.any(lower > upper):
            raise ValueError("interval lower bound exceeds upper bound")
        rows.append(
            {
                "nominal_coverage": level,
                "coverage": coverage(y, lower, upper),
                "mean_width_minutes": float(np.mean(upper - lower)),
                "n": int(y.size),
            }
        )
    return pd.DataFrame(rows).sort_values("nominal_coverage").reset_index(drop=True)


def _resolve_nominal(nominal_coverage, columns) -> float:
    """Nominal level, inferred from outer pXX columns when not given."""
    if nominal_coverage is None:
        try:
            low_q = int(str(columns[0])[1:]) / 100
            high_q = int(str(columns[-1])[1:]) / 100
        except (IndexError, ValueError):
            raise ValueError(
                "cannot infer nominal coverage from prediction columns "
                f"{columns}; pass nominal_coverage explicitly"
            ) from None
        nominal_coverage = high_q - low_q
    if not 0.0 < nominal_coverage < 1.0:
        raise ValueError("nominal_coverage must be in (0, 1)")
    return float(nominal_coverage)


def _wilson_interval(successes: int, n: int, confidence: float):
    """Wilson score interval for a binomial proportion."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    half = (
        z
        * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def rolling_coverage(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    nominal_coverage: float | None = None,
    window_size: int = 500,
    step_size: int | None = None,
    min_window: int = 100,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Monitor interval coverage over time for drift after calibration.

    Calibration only promises coverage under the calibration
    distribution. This is the check that keeps running afterwards:
    labelled rows are sorted by ``pickup_time`` and grouped into
    consecutive windows of ``window_size`` rows (``step_size`` rows
    apart, defaulting to ``window_size`` for non-overlapping windows;
    a final partial window is kept, and windows stop once one reaches
    the last row). Each window reports empirical
    coverage of the outer prediction interval, a Wilson score
    interval for that coverage, the share of outcomes below and above
    the interval, and mean width. The miss split matters: outcomes
    above the interval are deliveries slower than promised, outcomes
    below it are faster than the optimistic bound.

    ``status`` is ``undercovering`` or ``overcovering`` only when the
    Wilson interval excludes the nominal level, so ordinary sampling
    noise does not raise a flag; otherwise it is
    ``consistent_with_nominal``. Windows with fewer than
    ``min_window`` rows are ``insufficient_data`` and never flagged:
    at the default nominal 0.80, a 100-row window still carries a
    Wilson half-width of about 0.08, so treat smaller windows as
    descriptive only. ``nominal_coverage`` defaults to the level
    implied by the outer prediction columns (``p10``/``p90`` gives
    0.80); pass it explicitly for other column names.

    Repeated looks and overlapping windows inflate false alarms, so a
    flag is a prompt to investigate and recalibrate on recent local
    data (``QuantileDeliveryModel.calibrate_on``), not proof of drift
    on its own. Predictions are matched to ``df`` by index when the
    indexes agree, and positionally otherwise.
    """
    for name, value in (
        ("window_size", window_size),
        ("step_size", window_size if step_size is None else step_size),
        ("min_window", min_window),
    ):
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    step_size = window_size if step_size is None else step_size
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if len(df) == 0:
        raise ValueError("df must not be empty")
    if len(predictions) != len(df):
        raise ValueError("predictions must have one row per df row")
    if TARGET_COLUMN not in df.columns or "pickup_time" not in df.columns:
        raise ValueError(
            f"df must contain pickup_time and {TARGET_COLUMN} columns"
        )
    columns = list(predictions.columns)
    if len(columns) < 2:
        raise ValueError("predictions must contain at least two columns")
    nominal_coverage = _resolve_nominal(nominal_coverage, columns)

    if predictions.index.equals(df.index) or (
        predictions.index.is_unique
        and df.index.is_unique
        and set(predictions.index) == set(df.index)
    ):
        predictions = predictions.loc[df.index]
    times = pd.to_datetime(df["pickup_time"], errors="coerce", utc=True)
    if times.isna().any():
        raise ValueError("pickup_time contains unparseable timestamps")
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").to_numpy(dtype=float)
    lower = pd.to_numeric(predictions[columns[0]], errors="coerce").to_numpy(
        dtype=float
    )
    upper = pd.to_numeric(predictions[columns[-1]], errors="coerce").to_numpy(
        dtype=float
    )
    if not (np.isfinite(y).all() and np.isfinite(lower).all()
            and np.isfinite(upper).all()):
        raise ValueError("target and interval bounds must be finite numbers")
    if np.any(lower > upper):
        raise ValueError("interval lower bound exceeds upper bound")

    order = np.argsort(times.to_numpy(), kind="stable")
    times = times.iloc[order].reset_index(drop=True)
    y, lower, upper = y[order], lower[order], upper[order]

    rows = []
    for start in range(0, len(y), step_size):
        stop = min(start + window_size, len(y))
        if start > 0 and stop - start == 0:
            break
        window_y = y[start:stop]
        window_low = lower[start:stop]
        window_high = upper[start:stop]
        n = stop - start
        inside = int(np.sum((window_y >= window_low)
                              & (window_y <= window_high)))
        observed = inside / n
        ci_low, ci_high = _wilson_interval(inside, n, confidence)
        if n < min_window:
            status = "insufficient_data"
        elif ci_high < nominal_coverage:
            status = "undercovering"
        elif ci_low > nominal_coverage:
            status = "overcovering"
        else:
            status = "consistent_with_nominal"
        rows.append(
            {
                "window_start": times.iloc[start],
                "window_end": times.iloc[stop - 1],
                "n": n,
                "nominal_coverage": float(nominal_coverage),
                "coverage": observed,
                "coverage_gap": observed - nominal_coverage,
                "coverage_ci_low": ci_low,
                "coverage_ci_high": ci_high,
                "below_interval_rate": float(np.mean(window_y < window_low)),
                "above_interval_rate": float(np.mean(window_y > window_high)),
                "mean_width_minutes": float(
                    np.mean(window_high - window_low)
                ),
                "status": status,
            }
        )
        if stop == len(y):
            break
    return pd.DataFrame(rows)


def segment_coverage_report(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    segment: str,
    nominal_coverage: float | None = None,
    min_segment: int = 100,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Per-segment interval coverage with uncertainty, worst gap first.

    ``evaluate_by_segment`` reports a coverage point estimate per
    segment, which cannot tell a real miss from sampling noise: 0.67
    coverage on 30 rows and 0.76 on 2,000 rows look similar in a
    table, but only the second is evidence the interval is wrong for
    that segment. This report adds the missing pieces per segment:
    row count, empirical coverage of the outer prediction interval, a
    Wilson score interval for that coverage, the share of outcomes
    below and above the interval, and mean width. Rows are sorted by
    coverage gap ascending, so the most undercovering segment is
    first. A missing segment value is reported as its own row rather
    than dropped, because unlabelled rows still received predictions.

    ``status`` follows ``rolling_coverage``: ``undercovering`` or
    ``overcovering`` only when the Wilson interval excludes the
    nominal level, otherwise ``consistent_with_nominal``; segments
    with fewer than ``min_segment`` rows are ``insufficient_data``
    and never flagged. ``nominal_coverage`` defaults to the level
    implied by the outer prediction columns (``p10``/``p90`` gives
    0.80); pass it explicitly for other column names.

    With many segments, some Wilson intervals exclude the nominal
    level by chance, so a flag is a prompt to check that segment's
    calibration (``QuantileDeliveryModel.calibration_summary`` shows
    whether it got its own adjustment or the global fallback) and
    recalibrate, not proof on its own. Predictions are matched to
    ``df`` by index when the indexes agree, and positionally
    otherwise.
    """
    if isinstance(min_segment, bool) or int(min_segment) != min_segment \
            or min_segment < 1:
        raise ValueError("min_segment must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if len(df) == 0:
        raise ValueError("df must not be empty")
    if len(predictions) != len(df):
        raise ValueError("predictions must have one row per df row")
    if segment not in df.columns:
        raise ValueError(f"segment column {segment!r} is not in df")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"df must contain a {TARGET_COLUMN} column")
    columns = list(predictions.columns)
    if len(columns) < 2:
        raise ValueError("predictions must contain at least two columns")
    nominal_coverage = _resolve_nominal(nominal_coverage, columns)

    if predictions.index.equals(df.index) or (
        predictions.index.is_unique
        and df.index.is_unique
        and set(predictions.index) == set(df.index)
    ):
        predictions = predictions.loc[df.index]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").to_numpy(dtype=float)
    lower = pd.to_numeric(predictions[columns[0]], errors="coerce").to_numpy(
        dtype=float
    )
    upper = pd.to_numeric(predictions[columns[-1]], errors="coerce").to_numpy(
        dtype=float
    )
    if not (np.isfinite(y).all() and np.isfinite(lower).all()
            and np.isfinite(upper).all()):
        raise ValueError("target and interval bounds must be finite numbers")
    if np.any(lower > upper):
        raise ValueError("interval lower bound exceeds upper bound")

    frame = pd.DataFrame(
        {
            segment: df[segment].to_numpy(),
            "y": y,
            "lower": lower,
            "upper": upper,
        }
    )
    rows = []
    for value, group in frame.groupby(segment, dropna=False, sort=False):
        n = len(group)
        inside = int(np.sum((group["y"] >= group["lower"])
                              & (group["y"] <= group["upper"])))
        observed = inside / n
        ci_low, ci_high = _wilson_interval(inside, n, confidence)
        if n < min_segment:
            status = "insufficient_data"
        elif ci_high < nominal_coverage:
            status = "undercovering"
        elif ci_low > nominal_coverage:
            status = "overcovering"
        else:
            status = "consistent_with_nominal"
        rows.append(
            {
                segment: value,
                "n": n,
                "nominal_coverage": nominal_coverage,
                "coverage": observed,
                "coverage_gap": observed - nominal_coverage,
                "coverage_ci_low": ci_low,
                "coverage_ci_high": ci_high,
                "below_interval_rate": float(
                    np.mean(group["y"] < group["lower"])
                ),
                "above_interval_rate": float(
                    np.mean(group["y"] > group["upper"])
                ),
                "mean_width_minutes": float(
                    np.mean(group["upper"] - group["lower"])
                ),
                "status": status,
            }
        )
    report = pd.DataFrame(rows).sort_values(
        "coverage_gap", kind="stable"
    )
    return report.set_index(segment)


def evaluate(df: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    """Score predictions (p10/p50/p90 style columns) against the target."""
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    cols = list(predictions.columns)
    median_col = "p50" if "p50" in cols else cols[len(cols) // 2]
    result = {
        "n": int(len(df)),
        "mae_minutes": float(np.mean(np.abs(y - predictions[median_col]))),
        "median_absolute_error_minutes": float(
            np.median(np.abs(y - predictions[median_col]))
        ),
        "mean_actual_minutes": float(np.mean(y)),
    }
    for col in cols:
        q = int(col[1:]) / 100
        result[f"pinball_{col}"] = pinball_loss(y, predictions[col], q)
    if len(cols) >= 2:
        result["interval_coverage"] = coverage(
            y, predictions[cols[0]], predictions[cols[-1]]
        )
        result["mean_interval_width_minutes"] = float(
            np.mean(predictions[cols[-1]] - predictions[cols[0]])
        )
    return result


def evaluate_by_segment(
    df: pd.DataFrame, predictions: pd.DataFrame, segment: str
) -> pd.DataFrame:
    """Evaluate separately per segment value (e.g. city, rush hour)."""
    rows = []
    for value, idx in df.groupby(segment).groups.items():
        metrics = evaluate(df.loc[idx], predictions.loc[idx])
        metrics[segment] = value
        rows.append(metrics)
    return pd.DataFrame(rows).set_index(segment)


def time_split(df: pd.DataFrame, test_fraction: float = 0.25):
    """Chronological split: train on the past, test on the future."""
    ordered = df.sort_values("pickup_time").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_fraction))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def cross_city_split(df: pd.DataFrame, test_city: str):
    """Train on every city except ``test_city``; test only on that city.

    This measures geographic generalisation: can a model trained elsewhere
    promise delivery times in a city it has never seen?
    """
    test = df[df["city"].astype(str) == test_city].copy()
    train = df[df["city"].astype(str) != test_city].copy()
    if train.empty or test.empty:
        raise ValueError(f"cross-city split for {test_city!r} produced an empty side")
    return train, test
