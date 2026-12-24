"""Input schema for delivery-time prediction.

One row is one delivery stop / order. Times are minutes. Coordinates are
decimal degrees. Only public or synthetic data should be used with the
examples in this repository.
"""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "order_id",
    "city",
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
    "pickup_time",
    "package_weight_kg",
    "package_volume_l",
    "items_count",
    "zone_id",
]
TARGET_COLUMN = "delivery_minutes"
OPTIONAL_COLUMNS = [
    TARGET_COLUMN,
    "zone_density",
    "temperature_c",
    "precipitation_mm",
]

_NUMERIC_RANGES = {
    "pickup_lat": (-90, 90),
    "dropoff_lat": (-90, 90),
    "pickup_lon": (-180, 180),
    "dropoff_lon": (-180, 180),
    "package_weight_kg": (0, None),
    "package_volume_l": (0, None),
    "items_count": (1, None),
    TARGET_COLUMN: (0, None),
}


def validate(df: pd.DataFrame, require_target: bool = False) -> list[str]:
    """Return a list of schema problems; an empty list means valid."""
    problems: list[str] = []
    required = REQUIRED_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        return [f"missing required columns: {missing}"]
    if len(df) == 0:
        problems.append("dataframe is empty")
    if df["order_id"].duplicated().any():
        problems.append("order_id contains duplicates")
    for col, (low, high) in _NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if col == TARGET_COLUMN and not require_target:
            values = values.dropna()
            if values.empty:
                continue
        elif values.isna().any():
            problems.append(f"{col} contains non-numeric or missing values")
            continue
        if low is not None and (values < low).any():
            problems.append(f"{col} has values below {low}")
        if high is not None and (values > high).any():
            problems.append(f"{col} has values above {high}")
    times = pd.to_datetime(df["pickup_time"], errors="coerce", utc=True)
    if times.isna().any():
        problems.append("pickup_time contains unparseable timestamps")
    return problems


def require_valid(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Validate and return a copy with parsed timestamps, or raise ValueError."""
    problems = validate(df, require_target=require_target)
    if problems:
        raise ValueError("; ".join(problems))
    out = df.copy()
    out["pickup_time"] = pd.to_datetime(out["pickup_time"], utc=True)
    return out
