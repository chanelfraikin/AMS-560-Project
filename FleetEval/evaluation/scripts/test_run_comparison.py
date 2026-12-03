"""Check comparison cohorts, metric denominators, deltas and missing baselines."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation/studies/fleeteval_manhattan"))
from comparison import request_metrics, print_run_comparison, _cell


class ComparisonTests(unittest.TestCase):
    def users(self):
        return pd.DataFrame([
            dict(request_id=1, rq_time=27000, pickup_time=27060, dropoff_time=27660, operator_id=0, offers="offer"),
            dict(request_id=2, rq_time=28800, pickup_time=28920, dropoff_time=36100, operator_id=0, offers="offer"),
            dict(request_id=3, rq_time=30000, pickup_time=None, dropoff_time=None, operator_id=None, offers="rejection_reason: no_vehicle"),
            dict(request_id=4, rq_time=36000, pickup_time=36030, dropoff_time=37000, operator_id=0, offers="offer"),
        ])

    def test_request_time_cohort_includes_eventual_completion(self):
        result = request_metrics(self.users(), 28800, 36000)
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["completed"], 1)
        self.assertEqual(result["completion_percent"], 50)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(result["other_unfinished"], 0)
        self.assertEqual(result["mean_wait_seconds"], 120)
        self.assertEqual(result["mean_ride_seconds"], 7180)

    def test_whole_window_uses_different_denominator(self):
        result = request_metrics(self.users(), 25200, 36000)
        self.assertEqual(result["requests"], 3)
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["mean_wait_seconds"], 90)

    def test_no_completed_requests_is_not_zero_wait(self):
        result = request_metrics(self.users(), 30000, 31000)
        self.assertEqual(result["completion_percent"], 0)
        self.assertIsNone(result["mean_wait_seconds"])
        self.assertIsNone(request_metrics(self.users(), 1, 2)["completion_percent"])

    def test_delta_percentage_points(self):
        self.assertEqual(_cell(5.25, "%", delta=True), "+5.25 pp")
        self.assertEqual(_cell(-12.5, "s", delta=True), "-12.50 s")

    def fixture(self, path):
        path.mkdir()
        config = dict(start_time=25200, end_time=36000)
        (path / "00_config.json").write_text(json.dumps(dict(scenario_parameters=config)))
        self.users().to_csv(path / "1_user-stats.csv", index=False)
        pd.DataFrame([dict(status="route", driven_distance=1000, occupancy=1),
                      dict(status="reposition", driven_distance=500, occupancy=0)]).to_csv(path / "2-0_op-stats.csv", index=False)

    def test_complete_table_and_json_without_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            self.fixture(path)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = print_run_comparison(path, Path(directory) / "missing")
            self.assertIn("Post-warm-up request outcomes: 08:00-10:00", output.getvalue())
            self.assertIn("n/a", output.getvalue())
            self.assertEqual(result["activity"]["current"]["vehicle_km"], 1.5)
            self.assertEqual(result["activity"]["current"]["empty_km"], .5)
            self.assertIsNone(result["activity"]["current"]["reposition_dispatches"])
            self.assertIsNone(json.loads((path / "comparison.json").read_text())["activity"]["baseline"])

    def test_matching_baseline_and_request_mismatch_notice(self):
        with tempfile.TemporaryDirectory() as directory:
            path, baseline = Path(directory) / "run", Path(directory) / "baseline"
            self.fixture(path)
            self.fixture(baseline)
            with contextlib.redirect_stdout(io.StringIO()):
                result = print_run_comparison(path, baseline)
            self.assertEqual(result["notes"], [])
            users = self.users()
            users.loc[users.request_id.eq(2), "request_id"] = 99
            users.to_csv(path / "1_user-stats.csv", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                result = print_run_comparison(path, baseline)
            self.assertTrue(any("Request IDs differ" in note for note in result["notes"]))


if __name__ == "__main__":
    unittest.main()
