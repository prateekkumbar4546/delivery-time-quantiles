# Datasets

This repository bundles **no data**. The quickstart and tests use the
built-in synthetic generator. Adapters exist for public datasets; download
them from their official sources and follow their licences.

## Synthetic generator (built in)

`generate_synthetic(n, seed)` creates deliveries across three synthetic
cities where delivery time depends on distance, rush hour, city speed,
package load, and zone density, with log-normal noise. It exists for
offline development and benchmarking. Synthetic metrics demonstrate the
toolkit; they say nothing about any real delivery network.

## Amazon Last Mile Routing Challenge

Public route data released for the Amazon Last Mile Routing Research
Challenge (MIT / Amazon). `load_amazon_lastmile("route_data.json")` maps
station and stop records onto the toolkit schema, using per-stop service
time as the target proxy when present. Note the challenge target is route
quality, not per-order delivery time; treat the adapter as a starting
point and document any target definition you use.

## LaDe

LaDe is a public last-mile delivery dataset from Cainiao (parcel and
courier records across Chinese cities), released at
<https://huggingface.co/datasets/Cainiao-AI/LaDe> under Apache 2.0.
`load_lade_csv(path)` maps the published LaDe-D columns (accept GPS
coordinates, bare lat/lng stop coordinates, aoi_id, yearless
timestamps) and common variants onto the toolkit schema, deriving
`delivery_minutes` as accept-to-completion minutes. That target
includes waiting and other stops; it is not pure driving time.
Timestamps omit the year, so the adapter inserts a placeholder year
and day-of-week features are approximate. See
[benchmark.md](benchmark.md) for a worked example on the Jilin and
Yantai files.

## Optional hourly weather

`join_hourly_weather(deliveries, weather)` is an offline adapter for two
DataFrames. It uses `city` and `pickup_time` from the deliveries and appends
two weather columns without changing the existing row order or index.
The weather frame needs:

| Column | Meaning |
| --- | --- |
| `city` | Nonblank city label, matching the delivery label exactly |
| `hour` | Timestamp exactly on the hour, converted to UTC; naive times mean UTC |
| `temperature_c` | Temperature in degrees Celsius |
| `precipitation_mm` | Precipitation in millimetres |

Pickup timestamps are converted to UTC and rounded down to the hour. Provide
at most one weather row per city and UTC hour, including the calendar date.
Missing matches leave both columns missing; the adapter does not drop deliveries
or fill missing measurements with zero.

```python
import pandas as pd

from delivery_time_quantiles.data import join_hourly_weather

deliveries = pd.DataFrame({
    "city": ["city_a"],
    "pickup_time": ["2026-01-05T08:30:00Z"],
})
weather = pd.DataFrame({
    "city": ["city_a"],
    "hour": ["2026-01-05T08:00:00Z"],
    "temperature_c": [12.0],
    "precipitation_mm": [0.3],
})
enriched = join_hourly_weather(deliveries, weather)
```

For example, the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
can provide hourly `time`, `temperature_2m` (°C) and `precipitation` (mm).
Request GMT, assign your own city label for the selected coordinates, and map
those fields to the table above. Follow [Open-Meteo's data licence and attribution instructions](https://open-meteo.com/en/licence)
(CC BY 4.0); record the source and your transformations. The adapter does not
fetch or bundle data. Retrospective observations or reanalysis may not have
been available when a prediction was made. Do not treat them as live features
without verifying their availability at the prediction timestamp.

Weather is opt-in at training time. When the training frame carries both
`temperature_c` and `precipitation_mm`, the feature builder includes them as
numeric features under those names, so a model trained on joined data uses
them, including through `dtq train` on a CSV with both columns. Training
data with exactly one of the two columns raises an error instead of silently
ignoring it. Training data with neither keeps the non-weather feature set,
and weather columns that only appear at prediction time are ignored, because
the fitted model has no weights for them. A model fitted with weather
requires both columns at prediction time and raises a clear error when they
are missing. Missing measurements within the columns stay missing rather
than becoming zero, since 0 mm and 0 degrees are real measurements; the
gradient-boosted models handle missing values natively.

## Your own data

Map your extract onto the toolkit schema (see README) and validate with
`delivery_time_quantiles.validate`. Do not commit operational data to a
public repository.
