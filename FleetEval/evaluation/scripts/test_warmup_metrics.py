"""Check cohort boundaries and post-cutoff completions in the comparison."""
import unittest
import pandas as pd
from audit_greedy_repositioning import summarize_requests


class WarmupMetricsTests(unittest.TestCase):
    def test_request_cohort_and_eventual_completion(self):
        users = pd.DataFrame({
            "rq_time": [28799, 28800, 35999, 36000],
            "pickup_time": [28900, 28920, 36119, 36120],
            "dropoff_time": [30000, 30100, 37000, 37100],
        })
        result = summarize_requests(users, 28800, 36000)
        self.assertEqual(result, dict(requests=2, completed=2, completion_percent=100.0, mean_wait_seconds=120.0))

    def test_rejection_counts_in_denominator(self):
        users = pd.DataFrame({"rq_time": [28800, 28900], "pickup_time": [28900, None],
                              "dropoff_time": [30000, None]})
        result = summarize_requests(users, 28800, 36000)
        self.assertEqual(result["completion_percent"], 50.0)
        self.assertEqual(result["mean_wait_seconds"], 100.0)

    def test_empty_cohort_has_no_undefined_numeric_values(self):
        users = pd.DataFrame({"rq_time": [25200], "pickup_time": [25300], "dropoff_time": [26000]})
        self.assertEqual(summarize_requests(users, 28800, 36000),
                         dict(requests=0, completed=0, completion_percent=None, mean_wait_seconds=None))


if __name__ == "__main__":
    unittest.main()
