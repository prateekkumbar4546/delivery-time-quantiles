import unittest

import pandas as pd

from delivery_time_quantiles import generate_synthetic, validate
from delivery_time_quantiles import data
from delivery_time_quantiles.data import from_amazon_lastmile, from_lade
from delivery_time_quantiles.features import FeatureBuilder, haversine_km
from delivery_time_quantiles.schema import require_valid


class TestSchemaAndSynthetic(unittest.TestCase):
    def test_synthetic_is_valid_and_deterministic(self):
        a = generate_synthetic(n=200, seed=1)
        b = generate_synthetic(n=200, seed=1)
        self.assertEqual(validate(a, require_target=True), [])
        pd.testing.assert_frame_equal(a, b)

    def test_validation_catches_problems(self):
        df = generate_synthetic(n=50, seed=2)
        df.loc[0, "pickup_lat"] = 123.0
        df.loc[1, "order_id"] = df.loc[0, "order_id"]
        problems = validate(df)
        self.assertTrue(any("pickup_lat" in p for p in problems))
        self.assertTrue(any("duplicates" in p for p in problems))
        with self.assertRaises(ValueError):
            require_valid(df.drop(columns=["city"]))

    def test_haversine_known_distance(self):
        # New York to Chicago is roughly 1,145 km.
        d = haversine_km(40.7128, -74.0060, 41.8781, -87.6298)
        self.assertAlmostEqual(float(d), 1145, delta=25)

    def test_feature_builder_unseen_city(self):
        df = generate_synthetic(n=600, seed=3)
        train = df[df["city"] != "city_c"]
        builder = FeatureBuilder().fit(train)
        features = builder.transform(df[df["city"] == "city_c"])
        self.assertTrue((features[["city_city_a", "city_city_b"]] == 0).all().all())
        self.assertIn("distance_km", features.columns)
        self.assertIn("zone_density", features.columns)


class TestAdapters(unittest.TestCase):
    def test_amazon_lastmile_adapter(self):
        route_data = {
            "RouteID_1": {
                "station_code": "DXX1",
                "date_YYYY_MM_DD": "2026-01-05",
                "departure_time_utc": "2026-01-05T08:00:00Z",
                "stops": {
                    "s0": {"lat": 40.0, "lng": -74.0, "type": "Station"},
                    "s1": {"lat": 40.01, "lng": -74.01, "type": "Dropoff",
                           "service_time_seconds": 180},
                    "s2": {"lat": 40.02, "lng": -74.02, "type": "Dropoff"},
                },
            }
        }
        df = from_amazon_lastmile(route_data)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[0, "delivery_minutes"], 3.0)

    def test_lade_adapter(self):
        raw = pd.DataFrame({
            "package_id": ["p1", "p2"],
            "city": ["city_a", "city_a"],
            "accept_lat": [40.0, 40.0],
            "accept_lng": [-74.0, -74.0],
            "delivery_lat": [40.01, 40.02],
            "delivery_lng": [-74.01, -74.02],
            "accept_time": ["2026-01-05T08:00:00Z", "2026-01-05T09:00:00Z"],
            "delivery_time": ["2026-01-05T08:30:00Z", "2026-01-05T09:45:00Z"],
        })
        df = from_lade(raw)
        self.assertEqual(list(df["delivery_minutes"]), [30.0, 45.0])
        with self.assertRaises(ValueError):
            from_lade(raw.drop(columns=["accept_lat"]))


class TestHourlyWeather(unittest.TestCase):
    def setUp(self):
        self.deliveries = pd.DataFrame(
            {
                "city": ["city_a", "city_b", "city_a", "city_a", "city_a"],
                "pickup_time": [
                    "2026-01-05T13:59:00+05:30",
                    "2026-01-05T08:30:00Z",
                    "2026-01-05T08:45:00Z",
                    "2026-01-06T08:15:00Z",
                    "2026-01-05T09:00:00Z",
                ],
                "order_id": ["o1", "o2", "o3", "o4", "o5"],
            },
            index=pd.Index([8, 3, 8, 1, 2], name="source_row"),
        )
        self.weather = pd.DataFrame(
            {
                "city": ["city_a", "city_b", "city_a"],
                "hour": ["2026-01-06T08:00:00Z", "2026-01-05 08:00", "2026-01-05T08:00:00Z"],
                "temperature_c": [17.0, 7.0, 12.0],
                "precipitation_mm": [0.0, 0.3, 1.0],
            }
        )

    def test_exact_city_and_utc_hour_without_reordering_deliveries(self):
        weather_before = self.weather.copy(deep=True)
        original = self.deliveries.copy(deep=True)
        out = data.join_hourly_weather(self.deliveries, self.weather)
        pd.testing.assert_frame_equal(out[original.columns], original)
        pd.testing.assert_frame_equal(self.deliveries, original)
        pd.testing.assert_frame_equal(self.weather, weather_before)
        self.assertEqual(out["temperature_c"].iloc[:4].tolist(), [12.0, 7.0, 12.0, 17.0])
        self.assertEqual(out["precipitation_mm"].iloc[:4].tolist(), [1.0, 0.3, 1.0, 0.0])
        self.assertTrue(out[["temperature_c", "precipitation_mm"]].iloc[4].isna().all())

    def test_empty_weather_leaves_missing_measurements(self):
        out = data.join_hourly_weather(self.deliveries, self.weather.iloc[:0])
        self.assertEqual(len(out), len(self.deliveries))
        self.assertTrue(out[["temperature_c", "precipitation_mm"]].isna().all().all())

    def test_single_categorical_city_is_a_valid_join_key(self):
        order = self.deliveries.iloc[[3]].assign(city=pd.Categorical(["city_a"]))
        observation = self.weather.iloc[[0]].assign(city=pd.Categorical(["city_a"]))
        joined = data.join_hourly_weather(order, observation)
        pd.testing.assert_series_equal(joined["city"], order["city"])
        self.assertEqual(joined["temperature_c"].iloc[0], 17.0)

    def test_duplicate_weather_hours_rejected_after_normalisation(self):
        alias = self.weather.iloc[[2]].assign(hour="2026-01-05T10:00:00+02:00")
        ambiguous = pd.concat([self.weather, alias], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate.*city.*hour"):
            data.join_hourly_weather(self.deliveries, ambiguous)

    def test_invalid_columns_and_join_keys_are_reported(self):
        for bad, field in (
            (self.weather.drop(columns="precipitation_mm"), "precipitation_mm"),
            (self.weather.assign(hour="not-a-time"), "hour"),
            (self.weather.assign(hour="2026-01-05T08:10:00Z"), "hour"),
            (self.weather.assign(city=" "), "city"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                data.join_hourly_weather(self.deliveries, bad)
        with self.assertRaisesRegex(ValueError, "pickup_time"):
            data.join_hourly_weather(self.deliveries.assign(pickup_time=None), self.weather)
        with self.assertRaisesRegex(ValueError, "temperature_c"):
            data.join_hourly_weather(self.deliveries.assign(temperature_c=0), self.weather)


if __name__ == "__main__":
    unittest.main()
