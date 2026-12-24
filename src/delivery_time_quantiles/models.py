"""Quantile regression models with conformal interval calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FeatureBuilder
from .schema import TARGET_COLUMN, require_valid


class QuantileDeliveryModel:
    """Gradient-boosted quantile regressors for delivery minutes.

    Fits one ``HistGradientBoostingRegressor`` per requested quantile, then
    calibrates the outer interval on a held-out calibration slice with a
    split-conformal adjustment so empirical coverage matches the nominal
    level on data drawn from the same distribution. Quantile crossing is
    removed by sorting each prediction row. Set ``calibrate=False`` for
    the uncalibrated quantile-regression baseline.

    With ``segment_column`` set (for example ``"city"``), calibration is
    Mondrian: the conformal adjustment is computed per segment, so a
    segment whose outcomes are more spread out than the pooled average
    gets a wider interval and a steadier segment gets a narrower one,
    instead of both sharing one adjustment that overcovers one and
    undercovers the other. A segment with fewer than
    ``min_segment_calibration`` calibration rows, a segment never seen
    in calibration, and a missing segment value all fall back to the
    global adjustment; a per-segment quantile from a handful of rows
    is noise dressed as precision. Per-segment coverage is still only
    guaranteed under the calibration distribution for that segment:
    drift within a segment breaks it the same way it breaks the
    global adjustment, which is what ``rolling_coverage`` and
    ``calibrate_on`` are for.

    The fallback is a cliff: a segment just below
    ``min_segment_calibration`` gets the pooled adjustment even when
    its own rows say it behaves very differently. Setting
    ``segment_shrinkage`` above 0 replaces the cliff with partial
    pooling: a segment with at least 10 calibration rows gets
    ``w * own + (1 - w) * global`` with
    ``w = n / (n + segment_shrinkage)``, so small segments borrow
    strength from the pooled adjustment and large segments keep
    nearly their own. Segments under 10 rows, unseen segments, and
    missing values still get the global adjustment. A blended
    adjustment carries no exact conformal guarantee; it trades bias
    toward the pooled value for a more stable adjustment when
    segments are broadly similar. When segments truly differ, the
    segment's own adjustment from a few dozen rows (a lower
    ``min_segment_calibration``) measured closer to nominal coverage
    than any blend in the synthetic harness in
    benchmarks/small_segment_calibration.py, at higher variance
    across calibration draws. ``calibration_summary`` reports the
    weight each segment actually got.
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        calibration_fraction: float = 0.2,
        random_state: int = 42,
        calibrate: bool = True,
        segment_column: str | None = None,
        min_segment_calibration: int = 100,
        segment_shrinkage: float = 0.0,
        **model_kwargs,
    ) -> None:
        if not 0 < calibration_fraction < 0.9:
            raise ValueError("calibration_fraction must be in (0, 0.9)")
        if segment_column is not None and (
            not isinstance(segment_column, str) or not segment_column
        ):
            raise ValueError("segment_column must be a column name")
        if (
            isinstance(min_segment_calibration, bool)
            or not isinstance(min_segment_calibration, int)
            or min_segment_calibration < 10
        ):
            raise ValueError(
                "min_segment_calibration must be an int >= 10; "
                "a conformal quantile from fewer rows is noise"
            )
        if (
            isinstance(segment_shrinkage, bool)
            or not isinstance(segment_shrinkage, (int, float))
            or not np.isfinite(segment_shrinkage)
            or segment_shrinkage < 0
        ):
            raise ValueError(
                "segment_shrinkage must be a finite number >= 0; "
                "0 keeps the hard small-segment fallback"
            )
        self.quantiles = tuple(sorted(quantiles))
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.calibrate = calibrate
        self.model_kwargs = {
            "max_iter": 200,
            "learning_rate": 0.08,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            **model_kwargs,
        }
        self.segment_column = segment_column
        self.min_segment_calibration = min_segment_calibration
        self.segment_shrinkage = float(segment_shrinkage)
        self.features_ = FeatureBuilder()
        self.models_: dict[float, HistGradientBoostingRegressor] = {}
        self.conformal_adjustment_: float = 0.0
        # Per-segment Mondrian adjustments and the calibration row
        # counts behind them. Segments absent here use the global
        # adjustment at predict time. The weight is how much of a
        # segment's adjustment is its own (1.0) versus the global
        # value (0.0, the fallback; between the two under shrinkage).
        self.segment_adjustments_: dict[str, float] = {}
        self.segment_calibration_counts_: dict[str, int] = {}
        self.segment_shrinkage_weights_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "QuantileDeliveryModel":
        df = require_valid(df, require_target=True)
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(len(df))
        n_cal = max(50, int(len(df) * self.calibration_fraction))
        cal_idx, train_idx = order[:n_cal], order[n_cal:]
        train, cal = df.iloc[train_idx], df.iloc[cal_idx]

        x_train = self.features_.fit_transform(train)
        y_train = train[TARGET_COLUMN].to_numpy(dtype=float)
        for q in self.quantiles:
            model = HistGradientBoostingRegressor(
                loss="quantile", quantile=q,
                random_state=self.random_state, **self.model_kwargs,
            )
            model.fit(x_train, y_train)
            self.models_[q] = model

        if not self.calibrate:
            # Uncalibrated baseline: same quantile models, no conformal
            # adjustment. Useful for measuring what calibration buys.
            self.conformal_adjustment_ = 0.0
            self.segment_adjustments_ = {}
            self.segment_calibration_counts_ = {}
            self.segment_shrinkage_weights_ = {}
            return self
        self.calibrate_on(cal)
        return self

    def calibrate_on(self, df: pd.DataFrame) -> float:
        """Recompute the conformal adjustment on labelled local data.

        The quantile models are not refitted; only the constant
        split-conformal adjustment of the outer interval changes. This
        is the local-recalibration step for a new city: keep the model
        trained elsewhere, collect a modest number of local outcomes,
        and reset the adjustment so coverage matches the nominal level
        under the local distribution. With ``segment_column`` set,
        the per-segment adjustments are recomputed from the same
        rows, with the same small-segment fallback to the new
        global adjustment. It cannot repair a model whose
        predictions rank or scale badly in the new city; that shows up
        as a much wider interval, which is the honest signal to
        retrain. Returns the new adjustment in minutes.
        """
        if not self.models_:
            raise RuntimeError("model is not fitted")
        df = require_valid(df, require_target=True)
        if self.segment_column is not None \
                and self.segment_column not in df.columns:
            raise ValueError(
                f"segment_column {self.segment_column!r} is not "
                "in the calibration data"
            )
        raw = self._raw_predict(df)
        low, high = raw[:, 0], raw[:, -1]
        y = df[TARGET_COLUMN].to_numpy(dtype=float)
        scores = np.maximum(low - y, y - high)
        self.conformal_adjustment_ = self._adjustment_for(scores)
        self.segment_adjustments_ = {}
        self.segment_calibration_counts_ = {}
        self.segment_shrinkage_weights_ = {}
        if self.segment_column is not None:
            segments = df[self.segment_column]
            for value in segments.dropna().unique():
                mask = (segments == value).to_numpy()
                count = int(mask.sum())
                self.segment_calibration_counts_[str(value)] = count
                if getattr(self, "segment_shrinkage", 0.0) > 0:
                    if count < 10:
                        continue
                    weight = count / (count + self.segment_shrinkage)
                    own = self._adjustment_for(scores[mask])
                    self.segment_adjustments_[str(value)] = (
                        weight * own
                        + (1.0 - weight) * self.conformal_adjustment_
                    )
                    self.segment_shrinkage_weights_[str(value)] = weight
                elif count >= self.min_segment_calibration:
                    self.segment_adjustments_[str(value)] = (
                        self._adjustment_for(scores[mask])
                    )
                    self.segment_shrinkage_weights_[str(value)] = 1.0
        return self.conformal_adjustment_

    def _adjustment_for(self, scores: np.ndarray) -> float:
        """Split-conformal adjustment for one set of scores, with
        the finite-sample level correction."""
        nominal = self.quantiles[-1] - self.quantiles[0]
        level = min(
            1.0, np.ceil((len(scores) + 1) * nominal) / len(scores)
        )
        return float(np.quantile(scores, level))

    def calibration_summary(self) -> dict:
        """Global adjustment plus, per segment seen in calibration,
        its row count, the adjustment it actually gets, how much of
        that adjustment is its own (``shrinkage_weight``: 1.0 own,
        0.0 global, between the two under partial pooling), and
        whether prediction falls back to the global value. The
        fallback flag is the honest part: a segment listed with
        ``fallback=True`` is not Mondrian-calibrated, whatever the
        model was configured with."""
        segments = {}
        for value, count in sorted(
            self.segment_calibration_counts_.items()
        ):
            own = self.segment_adjustments_.get(value)
            segments[value] = {
                "calibration_rows": count,
                "adjustment_minutes": (
                    own if own is not None
                    else self.conformal_adjustment_
                ),
                "shrinkage_weight": (
                    getattr(
                        self, "segment_shrinkage_weights_", {}
                    ).get(value, 0.0)
                ),
                "fallback": own is None,
            }
        return {
            "segment_column": self.segment_column,
            "global_adjustment_minutes": self.conformal_adjustment_,
            "min_segment_calibration": self.min_segment_calibration,
            "segment_shrinkage": getattr(
                self, "segment_shrinkage", 0.0
            ),
            "segments": segments,
        }

    def _raw_predict(self, df: pd.DataFrame) -> np.ndarray:
        x = self.features_.transform(df)
        preds = np.column_stack(
            [self.models_[q].predict(x) for q in self.quantiles]
        )
        return np.sort(np.clip(preds, 0.1, None), axis=1)

    def _adjustments_for(self, df: pd.DataFrame) -> np.ndarray:
        """Per-row conformal adjustment: the segment's own Mondrian
        adjustment when the segment was calibrated with enough
        rows, else the global adjustment. Unseen segments and
        missing segment values fall back rather than failing,
        because a new city at predict time is a normal event; a
        missing segment column is a caller error and raises."""
        if self.segment_column is None:
            return np.full(len(df), self.conformal_adjustment_)
        if self.segment_column not in df.columns:
            raise ValueError(
                f"segment_column {self.segment_column!r} is not "
                "in the prediction data"
            )
        if not self.segment_adjustments_:
            return np.full(len(df), self.conformal_adjustment_)
        return np.array(
            [
                self.segment_adjustments_.get(
                    str(value), self.conformal_adjustment_
                )
                if pd.notna(value)
                else self.conformal_adjustment_
                for value in df[self.segment_column]
            ],
            dtype=float,
        )

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with one ``pXX`` column per quantile."""
        if not self.models_:
            raise RuntimeError("model is not fitted")
        preds = self._raw_predict(df)
        adjustments = self._adjustments_for(df)
        preds[:, 0] = np.clip(preds[:, 0] - adjustments, 0.1, None)
        preds[:, -1] = preds[:, -1] + adjustments
        preds = np.sort(preds, axis=1)
        columns = [f"p{int(round(q * 100))}" for q in self.quantiles]
        return pd.DataFrame(preds, columns=columns, index=df.index)
