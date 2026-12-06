"""Check the XGBoost adapter: zone crosswalk, hourly integration, event surge,
causal destination shares, caching, scaling and all query APIs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dummy_forecast import ForecastTests
from src.fleetctrl.forecast.XGBoostDemandForecast import XGBoostDemandForecast
from src.fleetctrl.forecast.xgboost_demand_model import XGBoostDemandModel, DemandFeatures, attendance_table
from src.misc.init_modules import load_forecast_model

EVENT = pd.Timestamp("2026-09-09 19:00")  # day of year 252, an event day
START_DATE = "2026-09-09"


def synthetic_training_data():
    """Zone 4: 10 trips/h before 18:00, 30 after. Zone 12: always 5, plus 200
    in the hour after an event starts there. Events at 19:00 on every third day,
    so they are not tied to a weekday and the model must use event features."""
    rows = []
    for hour in pd.date_range("2026-08-03", "2026-10-05", freq="h", inclusive="left"):
        for zone in (4, 12):
            attendance = 5000.0 if zone == 12 and hour.dayofyear % 3 == 0 and hour.hour == 19 else 0.0
            trips = (10 if hour.hour < 18 else 30) if zone == 4 else 5
            rows.append(dict(pickup_hour=hour, pickup_location_id=zone, total_trips=trips,
                             expected_attendance=attendance))
    df = pd.DataFrame(rows).sort_values(["pickup_location_id", "pickup_hour"])
    grouped = df.groupby("pickup_location_id")["expected_attendance"]
    for k in (1, 2):
        df[f"event_lag_{k}h"] = grouped.shift(k).fillna(0)
        df[f"event_lead_{k}h"] = grouped.shift(-k).fillna(0)
    df.loc[df.event_lag_1h > 0, "total_trips"] += 200
    df["has_event"] = (df.expected_attendance > 0).astype(int)
    df["hour_of_day"] = df.pickup_hour.dt.hour
    df["day_of_week"] = df.pickup_hour.dt.dayofweek
    df["is_weekend"] = df.day_of_week.isin([5, 6]).astype(int)
    return df


class XGBoostForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = synthetic_training_data()
        cls.trained = XGBoostDemandModel().train(cls.training, train_fraction=1.0)

    def setUp(self):
        self.fixture = ForecastTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.trained.save(self.root / "model")
        self.events = [dict(start_time=EVENT, location_id=12, expected_attendance=5000)]

    def adapter(self, **options):
        config = dict(op_temporal_resolution=900, op_forecast_model_path="model",
                      op_forecast_start_date=START_DATE)
        config.update(options)
        return XGBoostDemandForecast(str(self.fixture.network), {}, {"main": str(self.root)}, config)

    def test_registered_model(self):
        self.assertIs(load_forecast_model("XGBoostDemandForecast"), XGBoostDemandForecast)

    def test_model_round_trip_and_learned_signal(self):
        loaded = XGBoostDemandModel.load(self.root / "model")
        att = attendance_table(self.events)
        morning = loaded.predict(DemandFeatures((4, 12), pd.Timestamp("2026-09-09 09:00"), att))
        surge = loaded.predict(DemandFeatures((4, 12), EVENT + pd.Timedelta(hours=1), att))
        quiet = loaded.predict(DemandFeatures((4, 12), EVENT + pd.Timedelta(hours=1), {}))
        np.testing.assert_allclose(morning, [10, 5], atol=1.5)
        self.assertGreater(surge[1], quiet[1] + 100)
        self.assertAlmostEqual(surge[0], quiet[0], delta=1e-6)

    def test_hourly_integration_across_boundary(self):
        class StepModel:  # exact rates, so this checks the adapter and not model fit
            quantile = "median"
            def predict(self, features):
                return np.array([10.0 if features.hour_start.hour < 18 else 30.0, 5.0])
        f = self.adapter()
        f.model = StepModel()
        f.time_trigger(17 * 3600)
        # 17:30-18:30 = half an hour at 10/h plus half an hour at 30/h for zone 0 (TLC 4)
        departures = f.get_trip_departure_forecasts(17.5 * 3600, 18.5 * 3600)
        self.assertAlmostEqual(departures[0], 20)
        self.assertAlmostEqual(departures[1], 5)
        self.assertEqual(f.inference_count, 2)
        f.get_trip_departure_forecasts(17.5 * 3600, 18.5 * 3600)
        self.assertEqual(f.inference_count, 2)  # cached
        self.assertEqual(f.get_trip_departure_forecasts(18 * 3600, 18 * 3600), {0: 0, 1: 0})

    def test_event_file_and_set_events(self):
        pd.DataFrame(self.events).to_csv(self.root / "events.csv", index=False)
        f = self.adapter(op_forecast_events_path="events.csv")
        f.time_trigger(20 * 3600)
        surge = f.get_trip_departure_forecasts(20 * 3600, 21 * 3600)[1]
        f.set_events([])
        self.assertGreater(surge, f.get_trip_departure_forecasts(20 * 3600, 21 * 3600)[1] + 100)

    def test_destinations_uniform_then_observed_and_consistent(self):
        f = self.adapter(op_forecast_scale=0.5, op_forecast_dest_smoothing=0)
        f.time_trigger(9 * 3600)
        od = f.get_trip_od_forecasts(9 * 3600, 10 * 3600)
        self.assertAlmostEqual(od[0][0], od[0][1])
        self.assertAlmostEqual(sum(od[0].values()), 5, delta=1)  # 10/h * 0.5
        ForecastTests.observe(f, 9 * 3600 + 10, origin=0, destination=2)  # node 2 is zone 1
        od = f.get_trip_od_forecasts(9 * 3600, 10 * 3600)
        self.assertEqual(od[0][0], 0)
        arrivals = f.get_trip_arrival_forecasts(9 * 3600, 10 * 3600)
        departures = f.get_trip_departure_forecasts(9 * 3600, 10 * 3600)
        self.assertAlmostEqual(sum(arrivals.values()), sum(departures.values()))
        samples = f.draw_future_request_sample(9 * 3600, 10 * 3600)
        self.assertTrue(all(9 * 3600 <= s[0] <= 10 * 3600 for s in samples))

    def test_rejects_bad_configuration_and_queries(self):
        with self.assertRaises(ValueError):
            self.adapter(op_forecast_model_path=None)
        with self.assertRaises(ValueError):
            self.adapter(op_forecast_quantile="p99")
        (self.root / "general_information.csv").write_text("zone_id,taxi_zone\n0,4\n1,999\n")
        with self.assertRaises(ValueError):
            self.adapter()
        (self.root / "general_information.csv").write_text("zone_id,taxi_zone\n0,4\n1,12\n")
        f = self.adapter()
        with self.assertRaises(RuntimeError):
            f.get_trip_departure_forecasts(0, 900)
        f.time_trigger(3600)
        with self.assertRaises(ValueError):
            f.get_trip_departure_forecasts(0, 900)


class EventExtraTripsTests(unittest.TestCase):
    """The additive event table from Demand_Predictor/fit_event_uplift.py."""
    TABLE = {"kind": "additive_trips_per_hour", "band_centres": [1000, 10000, 30000], "offsets": [0, 1, 2],
             "extra_trips_per_hour": {"0": [1.0, 2.0, 4.0], "1": [2.0, 10.0, 40.0], "2": [0.0, 5.0, 5.0]}}

    @classmethod
    def setUpClass(cls):
        cls.model = XGBoostDemandModel().train(synthetic_training_data(), train_fraction=1.0, n_estimators=50,
                                               learning_rate=0.3, event_weight=1.0)
        cls.model.uplift = cls.TABLE

    def test_adds_trips_only_at_event_zone_and_hours(self):
        att = attendance_table([dict(start_time=EVENT, location_id=12, expected_attendance=10000)])
        for k, extra in ((0, 2.0), (1, 10.0), (2, 5.0), (3, 0.0), (-1, 0.0)):
            hour = EVENT + pd.Timedelta(hours=k)
            normal = self.model.predict(DemandFeatures((4, 12), hour, {}))
            with_event = self.model.predict(DemandFeatures((4, 12), hour, att))
            np.testing.assert_allclose(with_event - normal, [0.0, extra], atol=1e-9)

    def test_interpolates_in_log_attendance_and_clamps(self):
        from src.fleetctrl.forecast.xgboost_demand_model import extra_trips
        self.assertAlmostEqual(extra_trips(self.TABLE, np.sqrt(1000 * 10000), 1), 6.0)
        self.assertEqual(extra_trips(self.TABLE, 100, 1), 2.0)
        self.assertEqual(extra_trips(self.TABLE, 1e6, 1), 40.0)
        self.assertEqual(extra_trips(self.TABLE, 0, 1), 0.0)
        with self.assertRaises(ValueError):
            extra_trips({"kind": "multiplier"}, 1000, 0)

    def test_forecaster_scales_event_part_separately(self):
        fixture = ForecastTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.model.save(fixture.root / "model")
        (fixture.root / "model" / "event_uplift.json").write_text(__import__("json").dumps(self.TABLE))
        events = [dict(start_time=EVENT, location_id=12, expected_attendance=10000)]

        def departures(**options):
            config = dict(op_temporal_resolution=900, op_forecast_model_path="model",
                          op_forecast_start_date="2026-09-09", op_forecast_scale=0.05, **options)
            f = XGBoostDemandForecast(str(fixture.network), {}, {"main": str(fixture.root)}, config)
            f.time_trigger(20 * 3600)
            with_event = f.get_departure_forecasts_for_events(20 * 3600, 21 * 3600, events)
            without = f.get_departure_forecasts_for_events(20 * 3600, 21 * 3600, [])
            return with_event[1] - without[1], without[1]

        extra_default, normal_default = departures()
        extra_full, normal_full = departures(op_forecast_event_scale=1.0)
        self.assertAlmostEqual(extra_default, 10.0 * 0.05)   # +10 trips/h one hour after start, 5% sample
        self.assertAlmostEqual(extra_full, 10.0)              # event riders at full scale
        self.assertAlmostEqual(normal_default, normal_full)   # background unchanged

    def test_fit_helpers(self):
        sys.path.insert(0, str(ROOT.parent / "Demand_Predictor"))
        import fit_event_uplift as fit
        self.assertEqual(fit.pava([3.0, 1.0, 2.0], [1, 1, 1]), [2.0, 2.0, 2.0])
        self.assertEqual(fit.pava([1.0, 2.0], [1, 1]), [1.0, 2.0])
        data = synthetic_training_data()
        events = fit.event_table(data)
        self.assertTrue((events.zone == 12).all() and events.isolated.all())
        quiet = fit.mark_quiet(data, events)
        near = (data.pickup_location_id == 12) & (data.pickup_hour == events.start.iloc[0] + pd.Timedelta(hours=1))
        self.assertFalse(quiet[near.to_numpy()].any())
        rows = fit.offset_rows(data, events, data.total_trips.to_numpy() * 0 + 5.0)
        table = fit.fit_extra(rows)
        n = int((rows.offset == 1).sum())  # every synthetic event: 5,000 people, +200 trips the hour after
        bump = table["extra_trips_per_hour"]["1"][2]  # 5000-15000 band
        self.assertAlmostEqual(bump, 200 * n / (n + fit.PRIOR_EVENTS))  # shrunk toward 0 by 5 pseudo-events
        self.assertEqual(table["extra_trips_per_hour"]["3"][2], 0.0)  # no effect three hours later


if __name__ == "__main__":
    unittest.main()
