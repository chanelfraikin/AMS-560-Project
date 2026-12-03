"""Behavioral checks for policy conservation, reachability and stale forecasts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FleetPy"))
from src.fleetctrl.repositioning.greedy_policy import decide, ZoneMove
from src.fleetctrl.forecast.MyopicForecastZoneSystem import MyopicForecastZoneSystem
from src.fleetctrl.repositioning.GreedyZoneRepositioning import GreedyZoneRepositioning
from src.fleetctrl.planning.VehiclePlan import RoutingTargetPlanStop, BoardingPlanStop
from types import SimpleNamespace
from unittest.mock import Mock
from src.FleetSimulationBase import FleetSimulationBase


class GreedyPolicyTests(unittest.TestCase):
    def test_skipped_simulation_needs_no_plot_attributes(self):
        simulation = FleetSimulationBase.__new__(FleetSimulationBase)
        simulation._started = True
        simulation.run()

    def test_shortest_direction_and_local_reserve(self):
        moves = decide([0, 1, 2], [[0, 90, 20], [900, 0, 30], [60, 40, 0]],
                       {0: 5}, {0: 5}, {0: 2, 1: 2, 2: 2})
        self.assertEqual(moves, [ZoneMove(0, 2, 2), ZoneMove(0, 1, 1)])

    def test_never_dispatch_expected_busy_arrivals(self):
        self.assertEqual(decide([0, 1], [[0, 10], [10, 0]], {0: 0}, {0: 10}, {1: 5}), [])

    def test_existing_incoming_supply_avoids_duplicate_moves(self):
        self.assertEqual(decide([0, 1], [[0, 10], [10, 0]], {0: 5}, {0: 5, 1: 3}, {1: 3}), [])

    def test_no_forecast_no_movement(self):
        self.assertEqual(decide([0, 1], [[0, 10], [10, 0]], {0: 5}, {0: 5}, {}), [])

    def test_unreachable_or_too_late_arcs_ignored(self):
        for cost in (float("inf"), float("nan"), -1, 901):
            self.assertEqual(decide([0, 1], [[0, cost], [10, 0]], {0: 2}, {0: 2}, {1: 2}), [])

    def test_fractional_targets_and_stable_ties(self):
        args = ([2, 0, 1], [[0, 10, 10], [10, 0, 10], [10, 10, 0]],
                {2: 1}, {2: 1}, {0: 0.5, 1: 0.5})
        self.assertEqual(decide(*args), [ZoneMove(2, 0, 1)])

    def test_invalid_supply_rejected(self):
        with self.assertRaises(ValueError):
            decide([0], [[0]], {0: 2}, {0: 1}, {})

    def test_empty_lookback_after_quiet_period(self):
        forecast = MyopicForecastZoneSystem.__new__(MyopicForecastZoneSystem)
        forecast.fc_temp_resolution = 900
        forecast._past_request_ods = [(0, 1, 2), (30, 2, 1)]
        forecast.time_trigger(1800)
        self.assertEqual(forecast.get_trip_departure_forecasts(1800, 2700), {})

    def test_booking_releases_only_unlocked_repo_stops(self):
        strategy = GreedyZoneRepositioning.__new__(GreedyZoneRepositioning)
        strategy.routing_engine = object()
        optional = RoutingTargetPlanStop((1, None, None), locked=False)
        locked = RoutingTargetPlanStop((2, None, None), locked=True)
        boarding = BoardingPlanStop((3, None, None), boarding_dict={1: [99]})
        candidate = Mock()
        candidate.update_tt_and_check_plan.return_value = True
        original = SimpleNamespace(list_plan_stops=[optional, locked, boarding], copy=lambda: candidate)
        actual = strategy.prepare_booking_plan(object(), original, 900)
        self.assertIs(actual, candidate)
        self.assertEqual([s.get_pos()[0] for s in actual.list_plan_stops], [2, 3])
        self.assertEqual(len(original.list_plan_stops), 3)

    def test_booking_keeps_original_if_cleanup_infeasible(self):
        strategy = GreedyZoneRepositioning.__new__(GreedyZoneRepositioning)
        strategy.routing_engine = object()
        candidate = Mock()
        candidate.update_tt_and_check_plan.return_value = False
        original = SimpleNamespace(list_plan_stops=[RoutingTargetPlanStop((1, None, None))],
                                   copy=lambda: candidate)
        self.assertIs(strategy.prepare_booking_plan(object(), original, 900), original)


if __name__ == "__main__":
    unittest.main()
