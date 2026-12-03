"""Behavioral checks for forecast shape, time causality, caching and adapters."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.fleetctrl.forecast.DummyZoneForecast import DummyZoneForecast
from src.misc.init_modules import load_forecast_model


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        network = self.root / "network"
        network.mkdir()
        (network / "node_zone_info.csv").write_text("node_index,zone_id,is_centroid\n0,0,1\n1,0,0\n2,1,1\n3,1,0\n")
        (self.root / "general_information.csv").write_text("zone_id,taxi_zone\n0,4\n1,12\n")
        self.network = network

    def adapter(self, **options):
        config = dict(op_temporal_resolution=900, op_forecast_lookback=900)
        config.update(options)
        return DummyZoneForecast(str(self.network), {}, {"main": str(self.root)}, config)

    @staticmethod
    def observe(forecast, time, origin=0, destination=2):
        request = SimpleNamespace(get_o_stop_info=lambda: ((origin, None, None),),
                                  get_d_stop_info=lambda: ((destination, None, None),))
        forecast.register_new_request(time, request)
        return request

    def test_registered_model(self):
        self.assertIs(load_forecast_model("DummyZoneForecast"), DummyZoneForecast)

    def test_cold_start_and_all_methods_consistent(self):
        f = self.adapter()
        f.time_trigger(1000)
        self.assertEqual(f.get_trip_departure_forecasts(1000, 1900), {0: 0, 1: 0})
        self.assertEqual(f.get_trip_arrival_forecasts(1000, 1900), {0: 0, 1: 0})
        self.assertEqual(f.draw_future_request_sample(1000, 1900), [])
        self.assertEqual(sum(sum(v.values()) for v in f.get_trip_od_forecasts(1000, 1900).values()), 0)
        self.assertEqual(f.inference_count, 1)

    def test_marginals_scaling_and_no_duplicate_rejection(self):
        f = self.adapter(op_forecast_scale=0.5)
        r = self.observe(f, 100)
        f.register_rejected_request(100, r)
        self.observe(f, 200, 2, 0)
        self.observe(f, 300)
        f.time_trigger(900)
        self.assertEqual(f.get_trip_departure_forecasts(900, 1800), {0: 1, 1: .5})
        self.assertEqual(f.get_trip_arrival_forecasts(900, 1800), {0: .5, 1: 1})
        self.assertEqual(f.get_trip_od_forecasts(900, 1350, scale=2)[0][1], 1)
        self.assertEqual(f.inference_count, 1)

    def test_excludes_stale_and_future_observations(self):
        f = self.adapter()
        self.observe(f, 0)
        self.observe(f, 1000)
        self.observe(f, 1901)
        f.time_trigger(1800)
        self.assertEqual(f.get_trip_departure_forecasts(1800, 2700), {0: 1, 1: 0})

    def test_cache_until_next_decision_and_fresh_copies(self):
        f = self.adapter()
        f.time_trigger(900)
        prediction = f.get_trip_departure_forecasts(900, 1800)
        prediction[0] = 100
        self.observe(f, 930)
        f.time_trigger(900)
        self.assertEqual(f.get_trip_departure_forecasts(900, 1800)[0], 0)
        f.time_trigger(1800)
        self.assertEqual(f.get_trip_departure_forecasts(1800, 2700)[0], 1)
        self.assertEqual(f.inference_count, 2)

    def test_load_prior_once_and_translate_tlc_order(self):
        artifact = self.root / "prior.json"
        artifact.write_text(json.dumps(dict(zone_id_type="tlc", zone_ids=[12, 4],
                                           prior_od_counts=[[0, 7], [3, 0]])))
        f = self.adapter(op_forecast_model_path="prior.json")
        artifact.write_text("invalid json after loading")
        f.time_trigger(0)
        self.assertEqual(f.get_trip_departure_forecasts(0, 900), {0: 3, 1: 7})
        self.observe(f, 10)
        f.time_trigger(900)
        self.assertEqual(f.get_trip_departure_forecasts(900, 1800), {0: 1, 1: 0})

    def test_reject_invalid_model_outputs(self):
        for output in ([[1]], [[0, -1], [0, 0]], [[0, float("nan")], [0, 0]]):
            f = self.adapter()
            f.model = Mock(predict=lambda features: output)
            f.time_trigger(0)
            with self.assertRaises(ValueError):
                f.get_trip_departure_forecasts(0, 900)

    def test_invalid_times_and_unsupported_features(self):
        f = self.adapter()
        with self.assertRaises(RuntimeError):
            f.get_trip_departure_forecasts(0, 900)
        f.time_trigger(900)
        for start, end in ((0, 900), (900, 800), (900, float("inf"))):
            with self.assertRaises(ValueError):
                f.get_trip_departure_forecasts(start, end)
        with self.assertRaises(NotImplementedError):
            f.get_trip_departure_forecasts(900, 1800, aggregation_level="borough")
        with self.assertRaises(NotImplementedError):
            f.draw_future_request_sample(900, 1800, request_attribute="party_size")

    def test_samples_have_valid_nodes_times_and_local_seed(self):
        samples = []
        for _ in range(2):
            f = self.adapter(op_forecast_seed=7)
            for time in range(100, 120):
                self.observe(f, time)
            f.time_trigger(900)
            samples.append(f.draw_future_request_sample(900, 1800))
        self.assertEqual(samples[0], samples[1])
        self.assertGreater(len(samples[0]), 0)
        for time, origin, destination in samples[0]:
            self.assertTrue(900 <= time < 1800)
            self.assertIn(origin[0], [0, 1])
            self.assertIn(destination[0], [2, 3])


if __name__ == "__main__":
    unittest.main()
