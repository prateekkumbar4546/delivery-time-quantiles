"""Feature engineering for delivery-time prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import require_valid


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres (scalar or array inputs)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


WEATHER_COLUMNS = ("temperature_c", "precipitation_mm")


class FeatureBuilder:
    """Fit/transform feature builder.

    Zone density is learned from the training frame (orders per zone-hour)
    unless the input already carries a ``zone_density`` column. City is
    one-hot encoded against the categories seen in training; unseen cities
    map to all-zero indicators, which is what makes cross-city evaluation
    meaningful.

    Weather is opt-in and fixed at fit time. When the training frame
    carries both ``temperature_c`` and ``precipitation_mm`` (for example
    after ``join_hourly_weather``), they are included as numeric features
    under those names; when it carries neither, the feature set is exactly
    the non-weather one, and weather columns appearing later are ignored
    because the fitted model has no weights for them. Carrying exactly
    one of the two at fit time raises, rather than silently ignoring the
    other. A builder fitted with weather requires both columns at
    transform time and raises a clear error when they are missing, since
    a forgotten weather join should not pass as a prediction.

    Missing weather values within those columns are kept missing, not
    filled with zero: 0 mm of precipitation and 0 degrees are real
    measurements, and an unmatched city/hour is not evidence for either.
    The gradient-boosted quantile models handle missing values natively
    by learning which side of a split they follow. Non-numeric or
    infinite weather values raise.
    """

    def __init__(self) -> None:
        self.cities_: list[str] = []
        self.zone_density_: dict[tuple, float] = {}
        self.global_density_: float = 0.0
        self.feature_names_: list[str] = []
        self.weather_columns_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        df = require_valid(df)
        present = [c for c in WEATHER_COLUMNS if c in df.columns]
        if 0 < len(present) < len(WEATHER_COLUMNS):
            missing = [c for c in WEATHER_COLUMNS if c not in df.columns]
            raise ValueError(
                "weather features are opt-in as a pair: training data "
                f"has {present} but is missing {missing}; join both "
                "columns or drop the one present"
            )
        self.weather_columns_ = present
        self.cities_ = sorted(df["city"].astype(str).unique())
        hour = df["pickup_time"].dt.hour
        counts = df.groupby([df["city"].astype(str), df["zone_id"], hour]).size()
        self.zone_density_ = {key: float(v) for key, v in counts.items()}
        self.global_density_ = float(counts.mean()) if len(counts) else 0.0
        self.feature_names_ = list(self.transform(df).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = require_valid(df)
        hour = df["pickup_time"].dt.hour.to_numpy(dtype=float)
        dow = df["pickup_time"].dt.dayofweek.to_numpy(dtype=float)
        distance = haversine_km(
            df["pickup_lat"], df["pickup_lon"], df["dropoff_lat"], df["dropoff_lon"]
        )
        if "zone_density" in df.columns:
            density = df["zone_density"].to_numpy(dtype=float)
        else:
            keys = zip(df["city"].astype(str), df["zone_id"], hour.astype(int))
            density = np.array(
                [self.zone_density_.get(k, self.global_density_) for k in keys],
                dtype=float,
            )
        features = pd.DataFrame(
            {
                "distance_km": np.asarray(distance, dtype=float),
                "log_distance_km": np.log1p(np.asarray(distance, dtype=float)),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "is_rush_hour": (((hour >= 7) & (hour <= 9))
                                 | ((hour >= 16) & (hour <= 19))).astype(float),
                "is_weekend": (dow >= 5).astype(float),
                "package_weight_kg": df["package_weight_kg"].to_numpy(dtype=float),
                "package_volume_l": df["package_volume_l"].to_numpy(dtype=float),
                "items_count": df["items_count"].to_numpy(dtype=float),
                "load_kg_per_item": (
                    df["package_weight_kg"].to_numpy(dtype=float)
                    / df["items_count"].to_numpy(dtype=float)
                ),
                "zone_density": density,
                "zone_id": df["zone_id"].to_numpy(dtype=float),
            },
            index=df.index,
        )
        for city in self.cities_:
            features[f"city_{city}"] = (df["city"].astype(str) == city).astype(float)
        if self.weather_columns_:
            missing = [c for c in self.weather_columns_
                       if c not in df.columns]
            if missing:
                raise ValueError(
                    "this builder was fitted with weather features "
                    f"{self.weather_columns_} but the input is missing "
                    f"{missing}; join hourly weather before predicting, "
                    "or refit on data without weather columns"
                )
            for column in self.weather_columns_:
                values = pd.to_numeric(df[column], errors="coerce")
                bad = values.isna() & df[column].notna()
                if bad.any():
                    raise ValueError(
                        f"{column} contains non-numeric values"
                    )
                array = values.to_numpy(dtype=float)
                if np.isinf(array).any():
                    raise ValueError(
                        f"{column} contains infinite values; "
                        "use a missing value for no measurement"
                    )
                features[column] = array
        return features

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
