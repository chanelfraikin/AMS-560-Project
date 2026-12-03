"""Check oracle truth boundaries, noise reproducibility, caching and all APIs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dummy_forecast import ForecastTests
from src.fleetctrl.forecast.GaussianNoiseForecast import GaussianNoiseForecast
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel


class GaussianForecastTests(unittest.TestCase):
    def setUp(self):
        self.fixture = ForecastTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def adapter(self, **options):
        config = dict(op_temporal_resolution=900, op_forecast_noise_std=0)
        config.update(options)
        f = GaussianNoiseForecast(str(self.fixture.network), {}, {}, config)
        request = SimpleNamespace(o_pos=(0, None, None), d_pos=(2, None, None))
        stream = SimpleNamespace(future_requests={0: {1: request}, 300: {2: request},
                                                  900: {3: request}, 1200: {4: request}})
        f.register_demand_ref(stream)
        f.time_trigger(0)
        return f, stream

    def test_zero_noise_exact_interval_boundaries_and_snapshot(self):
        f, stream = self.adapter()
        stream.future_requests.clear()
        self.assertEqual(f.get_trip_departure_forecasts(0, 900), {0: 2, 1: 0})
        self.assertEqual(f.get_trip_departure_forecasts(900, 1800), {0: 2, 1: 0})
        self.assertEqual(f.get_trip_departure_forecasts(0, 300), {0: 1, 1: 0})
        self.assertEqual(f.get_trip_departure_forecasts(0, 0), {0: 0, 1: 0})

    def test_noise_seed_and_query_order_independence(self):
        a, _ = self.adapter(op_forecast_noise_std=.5, op_forecast_seed=19)
        b, _ = self.adapter(op_forecast_noise_std=.5, op_forecast_seed=19)
        c, _ = self.adapter(op_forecast_noise_std=.5, op_forecast_seed=20)
        first = a.get_trip_departure_forecasts(0, 900)
        b.get_trip_departure_forecasts(900, 1800)
        self.assertEqual(first, b.get_trip_departure_forecasts(0, 900))
        self.assertNotEqual(first, c.get_trip_departure_forecasts(0, 900))

    def test_cached_marginals_scale_and_sampling(self):
        f, _ = self.adapter(op_forecast_noise_std=.2)
        od = f.get_trip_od_forecasts(0, 900)
        outgoing = f.get_trip_departure_forecasts(0, 900)
        incoming = f.get_trip_arrival_forecasts(0, 900)
        self.assertEqual(sum(outgoing.values()), sum(incoming.values()))
        self.assertEqual(outgoing[0], sum(od[0].values()))
        self.assertEqual(f.get_trip_departure_forecasts(0, 900, scale=.5)[0], outgoing[0] * .5)
        f.draw_future_request_sample(0, 900)
        self.assertEqual(f.inference_count, 1)
        outgoing[0] = 999
        self.assertNotEqual(f.get_trip_departure_forecasts(0, 900)[0], 999)

    def test_relative_zero_cells_and_clipping(self):
        actual = np.array([[0., 10.], [2., 0.]])
        original = actual.copy()
        output = GaussianNoiseModel(std=0, mean=-2).predict(actual, key=[0])
        self.assertTrue(np.array_equal(output, np.zeros((2, 2))))
        self.assertTrue(np.array_equal(actual, original))
        output = GaussianNoiseModel(std=1).predict(actual, key=[0])
        self.assertTrue((output >= 0).all())
        self.assertEqual(output[0, 0], 0)

    def test_absolute_mode_can_create_demand_in_zero_cells(self):
        output = GaussianNoiseModel(std=0, mean=2, mode="absolute").predict(np.zeros((2, 2)), key=[0])
        self.assertTrue(np.array_equal(output, np.full((2, 2), 2)))

    def test_invalid_parameters_and_missing_truth(self):
        for options in (dict(std=-1), dict(mean=float("inf")), dict(seed=-1), dict(seed=.5), dict(mode="other")):
            with self.assertRaises(ValueError):
                GaussianNoiseModel(**options)
        f, stream = self.adapter()
        with self.assertRaises(RuntimeError):
            f.register_demand_ref(stream)
        with self.assertRaises(ValueError):
            f.get_trip_departure_forecasts(-1, 900)

    def test_local_noise_does_not_change_global_rng(self):
        np.random.seed(123)
        expected = np.random.random()
        np.random.seed(123)
        GaussianNoiseModel(seed=5).predict(np.ones((2, 2)), key=[0])
        self.assertEqual(np.random.random(), expected)


if __name__ == "__main__":
    unittest.main()
