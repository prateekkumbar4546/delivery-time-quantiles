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


def interval_score(y_true, lower, upper, nominal_coverage: float = 0.8) -> float:
    """Mean Winkler interval score; lower is better.

    Coverage and width pull in opposite directions, so comparing two
    intervals on either alone rewards cheating the other: a huge
    interval always covers, a tiny one is always sharp. The interval
    score is the proper scoring rule that prices both at once. Each
    row pays its interval width, plus a penalty of ``2 / alpha``
    per minute the outcome lands outside the interval, where
    ``alpha = 1 - nominal_coverage``. At the 0.80 level a minute of
    miss costs 10 minutes of width, so widening an interval only
    pays when it prevents misses often enough. The expected score
    is minimised by the true central interval at the nominal level,
    which makes it the right single number for ranking intervals
    that claim the same coverage.
    """
    if not 0.0 < nominal_coverage < 1.0:
        raise ValueError("nominal_coverage must be in (0, 1)")
    y = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    if lower.shape != y.shape or upper.shape != y.shape:
        raise ValueError("interval bounds must match y_true in shape")
    if not (np.isfinite(y).all() and np.isfinite(lower).all()
            and np.isfinite(upper).all()):
        raise ValueError("target and interval bounds must be finite numbers")
    if np.any(lower > upper):
        raise ValueError("interval lower bound exceeds upper bound")
    alpha = 1.0 - nominal_coverage
    penalty = (2.0 / alpha) * (
        np.maximum(lower - y, 0.0) + np.maximum(y - upper, 0.0)
    )
    return float(np.mean((upper - lower) + penalty))


def _quantile_columns(predictions: pd.DataFrame) -> list[tuple[float, str]]:
    """``(quantile, column)`` pairs from ``pXX`` columns, sorted.

    Every prediction column must follow the ``pXX`` convention the
    rest of the toolkit emits, with a distinct level in (0, 1): a
    column that cannot be read as a quantile level is a caller
    error, not something to guess at.
    """
    pairs = []
    for column in predictions.columns:
        name = str(column)
        try:
            level = int(name[1:]) / 100
        except (IndexError, ValueError):
            raise ValueError(
                "prediction columns must be pXX quantile columns, "
                f"got {name!r}"
            ) from None
        if not name.startswith("p") or not 0.0 < level < 1.0:
            raise ValueError(
                "prediction columns must be pXX quantile columns "
                f"with a level in (0, 1), got {name!r}"
            )
        pairs.append((level, column))
    levels = [level for level, _ in pairs]
    if len(set(levels)) != len(levels):
        raise ValueError("prediction columns repeat a quantile level")
    return sorted(pairs)


def weighted_interval_score(y_true, predictions: pd.DataFrame) -> float:
    """Weighted interval score (WIS) for a set of quantile forecasts.

    ``interval_score`` prices one interval; a forecast that emits
    several quantiles claims a whole distribution, and scoring only
    the outer interval ignores whether the inner quantiles and the
    median are honest. WIS is the standard proper score for that
    claim: for each symmetric pair around the median (``p10`` /
    ``p90`` is the 80% interval, ``p25`` / ``p75`` the 50% one) it
    takes the interval score at that level, weights it by
    ``alpha / 2``, adds half the median absolute error, and divides
    by ``pairs + 0.5``. Lower is better, in minutes, and a forecast
    cannot improve it by widening one interval while leaving a
    biased median or a misshaped inner interval in place.

    ``predictions`` must carry a ``p50`` column and at least one
    symmetric pair; an unpaired quantile raises rather than being
    silently dropped, because dropping it would change what the
    score claims to measure. Rows must not cross: a lower quantile
    above a higher one is a broken forecast, not a scoreable one.
    """
    y = np.asarray(y_true, dtype=float)
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    if len(predictions) != y.size:
        raise ValueError("predictions must have one row per y_true value")
    pairs = _quantile_columns(predictions)
    by_level = {level: column for level, column in pairs}
    if 0.5 not in by_level:
        raise ValueError(
            "weighted interval score needs a p50 median column"
        )
    intervals = []
    for level, column in pairs:
        if level >= 0.5:
            continue
        upper_level = round(1.0 - level, 2)
        if upper_level not in by_level:
            raise ValueError(
                f"quantile p{int(round(level * 100))} has no symmetric "
                f"partner p{int(round(upper_level * 100))}; weighted "
                "interval score needs symmetric pairs around p50"
            )
        intervals.append((level, column, by_level[upper_level]))
    if not intervals:
        raise ValueError(
            "weighted interval score needs at least one symmetric "
            "quantile pair around p50"
        )
    values = np.column_stack(
        [
            pd.to_numeric(predictions[column], errors="coerce").to_numpy(
                dtype=float
            )
            for _, column in pairs
        ]
    )
    if not (np.isfinite(y).all() and np.isfinite(values).all()):
        raise ValueError("target and predictions must be finite numbers")
    if np.any(np.diff(values, axis=1) < 0):
        raise ValueError(
            "prediction rows cross: a lower quantile exceeds a "
            "higher one"
        )
    return float(np.mean(_weighted_interval_score_rows(y, predictions)))


def _interval_score_rows(y, lower, upper, nominal_coverage):
    """Per-row Winkler interval score; its mean is ``interval_score``."""
    alpha = 1.0 - nominal_coverage
    return (upper - lower) + (2.0 / alpha) * (
        np.maximum(lower - y, 0.0) + np.maximum(y - upper, 0.0)
    )


def _weighted_interval_score_rows(y, predictions):
    """Per-row weighted interval score; its mean is the WIS.

    Assumes the caller has already validated the forecast the way
    ``weighted_interval_score`` does. Kept separate so a paired
    comparison can resample rows without recomputing the score
    definition in a second place.
    """
    pairs = _quantile_columns(predictions)
    by_level = {level: column for level, column in pairs}
    median = pd.to_numeric(
        predictions[by_level[0.5]], errors="coerce"
    ).to_numpy(dtype=float)
    total = 0.5 * np.abs(y - median)
    n_pairs = 0
    for level, column in pairs:
        if level >= 0.5:
            continue
        upper_level = round(1.0 - level, 2)
        lower = pd.to_numeric(
            predictions[column], errors="coerce"
        ).to_numpy(dtype=float)
        upper = pd.to_numeric(
            predictions[by_level[upper_level]], errors="coerce"
        ).to_numpy(dtype=float)
        alpha = 2.0 * level
        total = total + (alpha / 2.0) * _interval_score_rows(
            y, lower, upper, 1.0 - alpha
        )
        n_pairs += 1
    return total / (n_pairs + 0.5)


def _per_row_scores(y, predictions, score):
    """Per-row proper score in minutes for one forecast.

    Validation is delegated to the scalar score where one exists, so
    a forecast the scalar score rejects (crossed rows, an unpaired
    quantile, non-finite values) is rejected here with the same
    error rather than scored under looser rules.
    """
    if score == "weighted_interval_score":
        weighted_interval_score(y, predictions)
        return _weighted_interval_score_rows(y, predictions)
    if score == "interval_score":
        pairs = _quantile_columns(predictions)
        if len(pairs) < 2:
            raise ValueError(
                "interval score needs at least two quantile columns"
            )
        (low_level, low_column), (high_level, high_column) = (
            pairs[0], pairs[-1]
        )
        lower = pd.to_numeric(
            predictions[low_column], errors="coerce"
        ).to_numpy(dtype=float)
        upper = pd.to_numeric(
            predictions[high_column], errors="coerce"
        ).to_numpy(dtype=float)
        nominal = high_level - low_level
        interval_score(y, lower, upper, nominal)
        return _interval_score_rows(y, lower, upper, nominal)
    if score == "median_absolute_error":
        pairs = _quantile_columns(predictions)
        by_level = {level: column for level, column in pairs}
        if 0.5 not in by_level:
            raise ValueError(
                "median absolute error needs a p50 median column"
            )
        median = pd.to_numeric(
            predictions[by_level[0.5]], errors="coerce"
        ).to_numpy(dtype=float)
        if not (np.isfinite(y).all() and np.isfinite(median).all()):
            raise ValueError("target and predictions must be finite numbers")
        return np.abs(y - median)
    raise ValueError(
        "score must be 'weighted_interval_score', 'interval_score', "
        f"or 'median_absolute_error', got {score!r}"
    )


def paired_score_difference(
    y_true,
    predictions_a: pd.DataFrame,
    predictions_b: pd.DataFrame,
    score: str = "weighted_interval_score",
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    block_size: int = 1,
    min_rows: int = 30,
    seed: int = 0,
) -> dict:
    """Is forecast B actually better than A on the same rows?

    Two mean scores on one test set always differ by some amount,
    and the smaller one is not thereby the better forecast: hard
    deliveries inflate both scores, easy ones deflate both, and a
    gap of a few hundredths of a minute can be one storm. Because
    both forecasts are judged on identical rows, the comparison is
    paired: the per-row score difference ``score_b - score_a``
    cancels row difficulty, and a bootstrap over rows (resampling
    the differences with replacement) puts an interval on the mean
    difference. Negative means B scores lower, which for a proper
    score is better. ``verdict`` is ``b_better`` or ``a_better``
    only when the whole interval sits on one side of zero,
    ``inconclusive`` when it straddles zero, and
    ``insufficient_data`` under ``min_rows`` rows, where a bootstrap
    interval would dress up noise as precision. Identical forecasts
    return a difference of exactly zero and ``inconclusive``, never
    a win.

    ``score`` is ``weighted_interval_score`` (the whole claimed
    distribution, and the default), ``interval_score`` (the outer
    pair only), or ``median_absolute_error``. Both forecasts must
    carry the same quantile columns: comparing a p10/p50/p90 claim
    against a p25/p50/p75 claim under one score would change what
    the score measures between the two sides. ``predictions_b`` is
    matched to ``predictions_a`` by index when the indexes agree,
    and positionally otherwise; ``y_true`` is positional against
    ``predictions_a``.

    Rows are resampled one at a time by default, which treats them
    as independent. Delivery rows often are not: one storm, one
    city, one hour moves many outcomes together, and an
    independence bootstrap then understates the uncertainty. Pass
    ``block_size`` above 1 with rows in chronological order to
    resample circular blocks of consecutive rows instead, keeping
    that local correlation inside each resample. The block length
    is a judgement about how long the correlation lasts, not
    something the data here can choose for you.

    The interval is about the mean score difference on rows like
    these, nothing more. It does not repair selection on the test
    set (comparing many variants and reporting the winner still
    overstates the winner), it says nothing about coverage, and a
    statistically clear win can still be too small to matter: read
    ``difference_b_minus_a_minutes`` against the mean scores, not
    just the verdict.
    """
    for name, value, floor in (
        ("n_bootstrap", n_bootstrap, 100),
        ("block_size", block_size, 1),
        ("min_rows", min_rows, 1),
    ):
        if isinstance(value, bool) or int(value) != value \
                or value < floor:
            raise ValueError(
                f"{name} must be an integer of at least {floor}"
            )
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    y = np.asarray(y_true, dtype=float)
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    if len(predictions_a) != y.size or len(predictions_b) != y.size:
        raise ValueError(
            "both forecasts must have one row per y_true value"
        )
    if set(map(str, predictions_a.columns)) != set(
        map(str, predictions_b.columns)
    ):
        raise ValueError(
            "both forecasts must carry the same quantile columns; "
            "a score comparison across different quantile claims "
            "changes what the score measures"
        )
    if predictions_b.index.equals(predictions_a.index) or (
        predictions_b.index.is_unique
        and predictions_a.index.is_unique
        and set(predictions_b.index) == set(predictions_a.index)
    ):
        predictions_b = predictions_b.loc[predictions_a.index]
    predictions_b = predictions_b[list(predictions_a.columns)]

    scores_a = _per_row_scores(y, predictions_a, score)
    scores_b = _per_row_scores(y, predictions_b, score)
    differences = scores_b - scores_a
    n = int(y.size)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=float)
    # Chunked so a large test set times many resamples stays a
    # modest index matrix rather than one giant allocation.
    done = 0
    while done < n_bootstrap:
        take = min(250, n_bootstrap - done)
        if block_size == 1:
            index = rng.integers(0, n, size=(take, n))
        else:
            n_blocks = -(-n // block_size)
            starts = rng.integers(0, n, size=(take, n_blocks))
            offsets = np.arange(block_size)
            index = (
                (starts[:, :, None] + offsets) % n
            ).reshape(take, n_blocks * block_size)[:, :n]
        boot_means[done:done + take] = differences[index].mean(axis=1)
        done += take
    tail = (1.0 - confidence) / 2.0
    ci_low, ci_high = (
        float(value)
        for value in np.quantile(boot_means, [tail, 1.0 - tail])
    )
    if n < min_rows:
        verdict = "insufficient_data"
    elif ci_high < 0.0:
        verdict = "b_better"
    elif ci_low > 0.0:
        verdict = "a_better"
    else:
        verdict = "inconclusive"
    return {
        "score": score,
        "n": n,
        "mean_score_a_minutes": float(np.mean(scores_a)),
        "mean_score_b_minutes": float(np.mean(scores_b)),
        "difference_b_minus_a_minutes": float(np.mean(differences)),
        "difference_ci_low_minutes": ci_low,
        "difference_ci_high_minutes": ci_high,
        "confidence": float(confidence),
        "n_bootstrap": int(n_bootstrap),
        "block_size": int(block_size),
        "bootstrap_share_b_better": float(np.mean(boot_means < 0.0)),
        "verdict": verdict,
    }


def quantile_calibration_report(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    min_rows: int = 100,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Per-quantile calibration: does each ``pXX`` mean what it says?

    Interval coverage only checks the outer pair together. An
    interval shifted bodily upward can keep covering 80% of outcomes
    while its ``p10`` is really a p30 and its ``p90`` is really a
    p98: too many outcomes land below the optimistic bound and
    almost none above the promise, which is exactly the asymmetry a
    delivery promise cares about, and no marginal coverage number
    shows it. This report checks each quantile on its own: the
    share of outcomes at or below the predicted ``pXX`` should match
    ``XX`` percent, with a Wilson score interval around the share
    and the mean pinball loss at that level alongside.

    ``status`` is ``forecasts_too_low`` when the Wilson interval
    sits below the nominal level (outcomes exceed the quantile
    more often than promised, so the forecast is optimistic at that
    level) and ``forecasts_too_high`` when it sits above it;
    otherwise ``consistent_with_nominal``. With fewer than
    ``min_rows`` rows every quantile reports ``insufficient_data``
    and is never flagged. One caution: rows are the same outcomes
    judged at several levels, so the flags are correlated, and a
    single shifted forecast can flag every level at once. That
    pattern is the diagnosis, not several independent failures.
    Predictions are matched to ``df`` by index when the indexes
    agree, and positionally otherwise.
    """
    if isinstance(min_rows, bool) or int(min_rows) != min_rows \
            or min_rows < 1:
        raise ValueError("min_rows must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if len(df) == 0:
        raise ValueError("df must not be empty")
    if len(predictions) != len(df):
        raise ValueError("predictions must have one row per df row")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"df must contain a {TARGET_COLUMN} column")
    if len(predictions.columns) == 0:
        raise ValueError("predictions must contain at least one column")
    pairs = _quantile_columns(predictions)

    if predictions.index.equals(df.index) or (
        predictions.index.is_unique
        and df.index.is_unique
        and set(predictions.index) == set(df.index)
    ):
        predictions = predictions.loc[df.index]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(y).all():
        raise ValueError("target must be finite numbers")

    rows = []
    for level, column in pairs:
        predicted = pd.to_numeric(
            predictions[column], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(predicted).all():
            raise ValueError("predictions must be finite numbers")
        n = len(y)
        at_or_below = int(np.sum(y <= predicted))
        observed = at_or_below / n
        ci_low, ci_high = _wilson_interval(at_or_below, n, confidence)
        if n < min_rows:
            status = "insufficient_data"
        elif ci_high < level:
            status = "forecasts_too_low"
        elif ci_low > level:
            status = "forecasts_too_high"
        else:
            status = "consistent_with_nominal"
        rows.append(
            {
                "quantile": str(column),
                "nominal_rate": level,
                "observed_rate": observed,
                "calibration_gap": observed - level,
                "observed_ci_low": ci_low,
                "observed_ci_high": ci_high,
                "n": n,
                "mean_pinball_minutes": pinball_loss(y, predicted, level),
                "status": status,
            }
        )
    return pd.DataFrame(rows).set_index("quantile")


def pit_values(y_true, predictions: pd.DataFrame) -> np.ndarray:
    """Probability integral transform values from quantile forecasts.

    Each row of ``predictions`` claims a distribution through its
    ``pXX`` columns. The PIT value of an outcome is where it falls
    in that claimed distribution: 0.5 at the predicted median, 0.9
    at the predicted ``p90``. If the claimed distributions are
    honest, PIT values over many rows are uniform on [0, 1]; any
    other shape names the failure (see ``pit_histogram_report``).

    Between two predicted quantiles the CDF is interpolated
    linearly, which assumes outcomes spread evenly across that
    stretch. Outside the outermost quantiles the nearest segment
    slope is extended and the result clipped to [0, 1], so a far
    tail outcome saturates instead of extrapolating past the ends.
    With only ``p10``/``p50``/``p90`` this is a coarse sketch of the
    claimed distribution, not the distribution itself: treat the
    shape as a diagnostic, and emit more quantiles for a finer one.
    Rows must not cross, and at least two quantile columns are
    needed to interpolate between.
    """
    y = np.asarray(y_true, dtype=float)
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    if len(predictions) != y.size:
        raise ValueError("predictions must have one row per y_true value")
    pairs = _quantile_columns(predictions)
    if len(pairs) < 2:
        raise ValueError("PIT values need at least two quantile columns")
    levels = np.array([level for level, _ in pairs], dtype=float)
    values = np.column_stack(
        [
            pd.to_numeric(predictions[column], errors="coerce").to_numpy(
                dtype=float
            )
            for _, column in pairs
        ]
    )
    if not (np.isfinite(y).all() and np.isfinite(values).all()):
        raise ValueError("target and predictions must be finite numbers")
    if np.any(np.diff(values, axis=1) < 0):
        raise ValueError(
            "prediction rows cross: a lower quantile exceeds a "
            "higher one"
        )
    out = np.empty(y.size, dtype=float)
    for i in range(y.size):
        row = values[i]
        if y[i] <= row[0]:
            span = row[1] - row[0]
            slope = (levels[1] - levels[0]) / span if span > 0 else 0.0
            out[i] = levels[0] - (row[0] - y[i]) * slope
        elif y[i] >= row[-1]:
            span = row[-1] - row[-2]
            slope = (levels[-1] - levels[-2]) / span if span > 0 else 0.0
            out[i] = levels[-1] + (y[i] - row[-1]) * slope
        else:
            out[i] = np.interp(y[i], row, levels)
    return np.clip(out, 0.0, 1.0)


def pit_histogram_report(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    bins: int = 10,
    min_rows: int = 100,
) -> pd.DataFrame:
    """PIT histogram: the shape of a quantile forecast failure.

    Per-quantile calibration checks each ``pXX`` on its own; the
    PIT histogram checks the whole claimed distribution at once.
    Honest forecasts give a flat histogram over [0, 1]. The
    departures have standard readings: mass piled at both ends
    (a U shape) means the intervals are too narrow, mass piled in
    the middle (a hump) means they are too wide, and mass rising
    toward one end means the forecasts are biased that way. A
    forecast can pass marginal coverage and still fail here, for
    example a biased median inside a wide enough interval.

    Returns one row per equal-width bin with the observed share,
    the uniform share it should match, and a Wilson interval; the
    frame attributes carry ``ks_statistic`` (largest gap between
    the empirical PIT CDF and the uniform CDF), ``mean_pit``
    (0.5 when unbiased), ``pit_variance`` against the uniform
    ``1/12``, and a ``diagnosis`` label: ``consistent_with_uniform``
    when no bin Wilson interval excludes the uniform share,
    otherwise ``underdispersed_intervals_too_narrow``,
    ``overdispersed_intervals_too_wide``, ``forecasts_biased_low``
    or ``forecasts_biased_high`` by which pattern dominates, or
    ``insufficient_data`` under ``min_rows`` rows. The label is a
    reading of the shape, not a formal test; with correlated rows
    (one city, one storm) the bins move together.
    Predictions are matched to ``df`` by index when the indexes
    agree, and positionally otherwise.
    """
    if isinstance(bins, bool) or int(bins) != bins or bins < 2:
        raise ValueError("bins must be an integer of at least 2")
    if isinstance(min_rows, bool) or int(min_rows) != min_rows \
            or min_rows < 1:
        raise ValueError("min_rows must be a positive integer")
    if len(df) == 0:
        raise ValueError("df must not be empty")
    if len(predictions) != len(df):
        raise ValueError("predictions must have one row per df row")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"df must contain a {TARGET_COLUMN} column")
    if predictions.index.equals(df.index) or (
        predictions.index.is_unique
        and df.index.is_unique
        and set(predictions.index) == set(df.index)
    ):
        predictions = predictions.loc[df.index]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    pit = pit_values(y, predictions)
    n = len(pit)
    counts, edges = np.histogram(pit, bins=bins, range=(0.0, 1.0))
    uniform_share = 1.0 / bins
    rows = []
    for b in range(bins):
        ci_low, ci_high = _wilson_interval(int(counts[b]), n, 0.95)
        rows.append(
            {
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "count": int(counts[b]),
                "observed_share": counts[b] / n,
                "uniform_share": uniform_share,
                "share_ci_low": ci_low,
                "share_ci_high": ci_high,
                "n": n,
            }
        )
    report = pd.DataFrame(rows)
    ordered = np.sort(pit)
    ecdf = np.arange(1, n + 1) / n
    ks = float(np.max(np.maximum(np.abs(ecdf - ordered),
                                 np.abs(ordered - (ecdf - 1.0 / n)))))
    mean_pit = float(np.mean(pit))
    variance = float(np.var(pit))
    if n < min_rows:
        diagnosis = "insufficient_data"
    elif abs(mean_pit - 0.5) >= 0.05:
        diagnosis = ("forecasts_biased_low" if mean_pit > 0.5
                     else "forecasts_biased_high")
    elif variance > (1.0 / 12.0) * 1.15:
        diagnosis = "underdispersed_intervals_too_narrow"
    elif variance < (1.0 / 12.0) * 0.75:
        diagnosis = "overdispersed_intervals_too_wide"
    else:
        diagnosis = "consistent_with_uniform"
    report.attrs["ks_statistic"] = ks
    report.attrs["mean_pit"] = mean_pit
    report.attrs["pit_variance"] = variance
    report.attrs["uniform_variance"] = 1.0 / 12.0
    report.attrs["diagnosis"] = diagnosis
    return report


def tail_exceedance_report(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    min_rows: int = 100,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """How badly the outer quantiles break, not just how often.

    Coverage and per-quantile calibration count breaches: a ``p90``
    promise broken on 10% of deliveries reads the same whether those
    deliveries land 2 minutes or 40 minutes past the promise, and
    customers remember the second kind. This report prices the
    breaches of the two outermost predicted quantiles. For the upper
    quantile (the delivery promise) a breach is an outcome above it
    and the excess is how many minutes late against the promise;
    for the lower quantile a breach is an outcome below it and the
    excess is how many minutes early against the optimistic bound.
    Each row reports the breach rate against its nominal rate (0.10
    for ``p90``, 0.10 for ``p10``) with a Wilson score interval, and
    the excess distribution among breaches only: mean, median, 90th
    percentile, and maximum. ``expected_excess_minutes`` spreads the
    total excess over every row, breaches or not, so it reads as
    the average minutes past the bound per delivery and stays
    comparable between forecasts whose breach rates differ; it is
    the breach rate times the conditional mean excess. A forecast
    with no breaches reports zero excesses rather than missing
    values, because no breach is a measurement, not missing data.

    ``status`` is ``breaches_more_often_than_nominal`` or
    ``breaches_less_often_than_nominal`` only when the Wilson
    interval for the breach rate excludes the nominal rate,
    otherwise ``consistent_with_nominal``; under ``min_rows`` rows
    it is ``insufficient_data``. The status judges frequency only:
    severity has no nominal target here, because what excess is
    acceptable is an operations decision, not a calibration claim.
    Read the two together. A calibrated ``p90`` with a large mean
    excess is an honest promise about a genuinely heavy tail, and
    the fix is a wider promise or a better tail model, not
    recalibration. Predictions are matched to ``df`` by index when
    the indexes agree, and positionally otherwise. Rows must not
    cross.
    """
    if isinstance(min_rows, bool) or int(min_rows) != min_rows \
            or min_rows < 1:
        raise ValueError("min_rows must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if len(df) == 0:
        raise ValueError("df must not be empty")
    if len(predictions) != len(df):
        raise ValueError("predictions must have one row per df row")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"df must contain a {TARGET_COLUMN} column")
    pairs = _quantile_columns(predictions)
    if len(pairs) < 2:
        raise ValueError(
            "tail exceedance needs at least two quantile columns"
        )
    if predictions.index.equals(df.index) or (
        predictions.index.is_unique
        and df.index.is_unique
        and set(predictions.index) == set(df.index)
    ):
        predictions = predictions.loc[df.index]
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").to_numpy(
        dtype=float
    )
    values = np.column_stack(
        [
            pd.to_numeric(predictions[column], errors="coerce").to_numpy(
                dtype=float
            )
            for _, column in pairs
        ]
    )
    if not (np.isfinite(y).all() and np.isfinite(values).all()):
        raise ValueError("target and predictions must be finite numbers")
    if np.any(np.diff(values, axis=1) < 0):
        raise ValueError(
            "prediction rows cross: a lower quantile exceeds a "
            "higher one"
        )
    n = len(y)
    rows = []
    for tail, (level, column), bound in (
        ("lower", pairs[0], values[:, 0]),
        ("upper", pairs[-1], values[:, -1]),
    ):
        if tail == "lower":
            nominal_rate = level
            excess = np.maximum(bound - y, 0.0)
        else:
            nominal_rate = 1.0 - level
            excess = np.maximum(y - bound, 0.0)
        breaches = excess[excess > 0.0]
        breach_count = int(breaches.size)
        breach_rate = breach_count / n
        ci_low, ci_high = _wilson_interval(
            breach_count, n, confidence
        )
        if n < min_rows:
            status = "insufficient_data"
        elif ci_low > nominal_rate:
            status = "breaches_more_often_than_nominal"
        elif ci_high < nominal_rate:
            status = "breaches_less_often_than_nominal"
        else:
            status = "consistent_with_nominal"
        rows.append(
            {
                "tail": tail,
                "quantile": str(column),
                "nominal_breach_rate": float(nominal_rate),
                "breach_rate": breach_rate,
                "breach_rate_ci_low": ci_low,
                "breach_rate_ci_high": ci_high,
                "breach_count": breach_count,
                "n": n,
                "mean_excess_minutes": (
                    float(np.mean(breaches)) if breach_count else 0.0
                ),
                "median_excess_minutes": (
                    float(np.median(breaches)) if breach_count else 0.0
                ),
                "p90_excess_minutes": (
                    float(np.quantile(breaches, 0.9))
                    if breach_count else 0.0
                ),
                "max_excess_minutes": (
                    float(np.max(breaches)) if breach_count else 0.0
                ),
                "expected_excess_minutes": float(np.mean(excess)),
                "status": status,
            }
        )
    return pd.DataFrame(rows).set_index("tail")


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


def conditional_coverage_report(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    by: str = "width",
    bins: int = 5,
    nominal_coverage: float | None = None,
    min_bin: int = 100,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Coverage conditional on predicted difficulty, easiest bin first.

    Split-conformal calibration promises marginal coverage: the
    interval contains the truth at the nominal rate on average. It
    promises nothing conditional on the delivery. An interval that
    is too wide for easy deliveries and too narrow for hard ones can
    hit 0.80 overall while covering 0.97 of the easy rows and 0.59
    of the hard ones, and every marginal metric in ``evaluate``
    reads fine. This report splits labelled rows into ``bins``
    equal-count groups by a predicted quantity and reports coverage
    per group, so that failure mode is visible before the hard
    deliveries, the ones customers remember, absorb all the misses.

    ``by="width"`` groups by predicted interval width, the model's
    own difficulty estimate. ``by="median"`` groups by the predicted
    median (the ``p50`` column, or the middle column), which checks
    whether long deliveries are promised as honestly as short ones.
    Bins are equal-count by rank, so tied values can straddle a bin
    boundary; ``bin_min_minutes`` and ``bin_max_minutes`` state the
    conditioning range each bin actually covers. Each bin also
    reports the Wilson score interval, below/above miss rates, mean
    width, and the mean interval score, and ``status`` follows
    ``segment_coverage_report``: flagged only when the Wilson
    interval excludes the nominal level, ``insufficient_data``
    under ``min_bin`` rows. ``nominal_coverage`` defaults to the
    level implied by the outer prediction columns.

    Conditional coverage has no exact finite-sample guarantee for
    conformal intervals, so a flagged bin is evidence about where
    the interval is misshaped, not a calibration bug by itself:
    per-segment calibration, a better spread model, or accepting
    the tradeoff are the usual responses. Predictions are matched
    to ``df`` by index when the indexes agree, and positionally
    otherwise.
    """
    if by not in ("width", "median"):
        raise ValueError(f"by must be 'width' or 'median', got {by!r}")
    for name, value in (("bins", bins), ("min_bin", min_bin)):
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if len(df) == 0:
        raise ValueError("df must not be empty")
    if bins > len(df):
        raise ValueError("bins must not exceed the number of rows")
    if len(predictions) != len(df):
        raise ValueError("predictions must have one row per df row")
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
    if by == "width":
        condition = upper - lower
    else:
        if "p50" in columns:
            median_col = "p50"
        elif len(columns) >= 3:
            median_col = columns[len(columns) // 2]
        else:
            raise ValueError(
                "by='median' needs a p50 column or at least three "
                "prediction columns"
            )
        condition = pd.to_numeric(
            predictions[median_col], errors="coerce"
        ).to_numpy(dtype=float)
    if not (np.isfinite(y).all() and np.isfinite(lower).all()
            and np.isfinite(upper).all() and np.isfinite(condition).all()):
        raise ValueError("target and predictions must be finite numbers")
    if np.any(lower > upper):
        raise ValueError("interval lower bound exceeds upper bound")

    order = np.argsort(condition, kind="stable")
    assignment = np.empty(len(y), dtype=int)
    assignment[order] = (np.arange(len(y)) * bins) // len(y)

    rows = []
    for bin_index in range(bins):
        mask = assignment == bin_index
        n = int(mask.sum())
        bin_y, bin_low, bin_high = y[mask], lower[mask], upper[mask]
        inside = int(np.sum((bin_y >= bin_low) & (bin_y <= bin_high)))
        observed = inside / n
        ci_low, ci_high = _wilson_interval(inside, n, confidence)
        if n < min_bin:
            status = "insufficient_data"
        elif ci_high < nominal_coverage:
            status = "undercovering"
        elif ci_low > nominal_coverage:
            status = "overcovering"
        else:
            status = "consistent_with_nominal"
        rows.append(
            {
                "bin": bin_index,
                "condition": by,
                "bin_min_minutes": float(condition[mask].min()),
                "bin_max_minutes": float(condition[mask].max()),
                "n": n,
                "nominal_coverage": float(nominal_coverage),
                "coverage": observed,
                "coverage_gap": observed - nominal_coverage,
                "coverage_ci_low": ci_low,
                "coverage_ci_high": ci_high,
                "below_interval_rate": float(np.mean(bin_y < bin_low)),
                "above_interval_rate": float(np.mean(bin_y > bin_high)),
                "mean_width_minutes": float(np.mean(bin_high - bin_low)),
                "mean_interval_score_minutes": interval_score(
                    bin_y, bin_low, bin_high, nominal_coverage
                ),
                "status": status,
            }
        )
    return pd.DataFrame(rows).set_index("bin")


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
        nominal = (int(cols[-1][1:]) - int(cols[0][1:])) / 100
        result["interval_score_minutes"] = interval_score(
            y,
            predictions[cols[0]].to_numpy(dtype=float),
            predictions[cols[-1]].to_numpy(dtype=float),
            nominal,
        )
    # The weighted interval score needs a median and symmetric
    # pairs. A forecast without them (p25/p75 alone, say) still
    # gets every metric above; the key is simply absent rather
    # than approximated from a different claim.
    try:
        result["weighted_interval_score_minutes"] = (
            weighted_interval_score(y, predictions)
        )
    except ValueError:
        pass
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
