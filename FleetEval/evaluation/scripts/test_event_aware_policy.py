"""Check the OptimizerRT port, regret, and the controller's decision-aware signals."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.fleetctrl.repositioning.event_aware_policy import (ControllerConfig, EventAwareController, FixedBeliefs,
                                                            IngestorLink, LookaheadOptimizer, PeriodState,
                                                            TransportOptimizer)
from src.misc.init_modules import get_src_repositioning_strategies

NOW = pd.Timestamp("2018-11-12 08:00")
END = pd.Timestamp("2018-11-12 08:30")


class Belief(SimpleNamespace):
    """Duck-typed stand-in for contracts.Belief."""
    def dist(self, a): return getattr(self, a)
    def map_value(self, a): return max(getattr(self, a).items(), key=lambda kv: kv[1])[0] if getattr(self, a) else None
    def map_values(self): return {a: self.map_value(a) for a in ("location", "end_time", "magnitude")}
    def topk(self, a, k): return sorted(getattr(self, a).items(), key=lambda kv: -kv[1])[:k]
    def entropy(self, a):
        p = np.array(list(getattr(self, a).values()), float); p = p[p > 0]
        return float(-(p * np.log(p)).sum()) if p.size else 0.0


def line_optimizer(Z=3, fare=20.0):
    pos = np.arange(Z, dtype=float)
    miles = np.abs(pos[:, None] - pos[None, :])
    return TransportOptimizer(miles, np.full(Z, fare), miles * 60, 900, cost_per_mile=1.0)


def state(idle, arrivals=None):
    idle = np.asarray(idle, float)
    return PeriodState(0, NOW, idle, np.zeros_like(idle) if arrivals is None else np.asarray(arrivals, float))


class OptimizerTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for _ in range(25):
            Z = 3
            miles = rng.uniform(0.5, 30, (Z, Z)); np.fill_diagonal(miles, 0)
            fare = rng.uniform(5, 25, Z)
            opt = TransportOptimizer(miles, fare, np.zeros((Z, Z)), 900)
            st = state(rng.integers(0, 3, Z))
            demand = rng.uniform(0, 3, Z)
            plan, cost = opt.solve(st, demand)
            self.assertTrue(np.allclose(plan, np.rint(plan)) and (plan >= 0).all())
            self.assertTrue((plan.sum(axis=1) <= st.idle + 1e-9).all())
            best = min(opt.evaluate(np.diag(st.idle) + self._moves(m, Z), demand, st)
                       for m in product(range(3), repeat=Z * (Z - 1))
                       if (self._moves(m, Z).sum(axis=1) <= st.idle).all())
            self.assertAlmostEqual(cost, best, places=6)

    @staticmethod
    def _moves(m, Z):
        x = np.zeros((Z, Z)); x[~np.eye(Z, dtype=bool)] = m
        return x

    def test_moves_toward_shortage_and_counts_arrivals(self):
        opt = line_optimizer()
        plan, _ = opt.solve(state([2, 0, 0]), [0, 0, 1])
        self.assertEqual(plan[0, 2], 1)
        plan, cost = opt.solve(state([2, 0, 0], arrivals=[0, 0, 1]), [0, 0, 1])
        self.assertEqual(plan[0, 2], 0)
        self.assertEqual(cost, 0)

    def test_regret_nonnegative(self):
        opt = line_optimizer()
        st = state([2, 1, 0])
        base, _ = opt.solve(st, [0, 0, 2])
        for alt in ([2, 0, 0], [0, 2, 0], [1, 1, 1], [0, 0, 0]):
            self.assertGreaterEqual(opt.evaluate(base, alt, st) - opt.solve(st, alt)[1], -1e-9)


class LookaheadTests(unittest.TestCase):
    """Three zones on a line, 1 mile apart; 0 -> 2 takes one slot, neighbours none."""

    def optimizer(self, H=4, fare=20.0):
        pos = np.arange(3, dtype=float)
        miles = np.abs(pos[:, None] - pos[None, :])
        travel = np.where(miles >= 2, 1000.0, miles * 300.0)  # 0<->2: 1000 s = one slot
        return LookaheadOptimizer(miles, np.full(3, fare), travel, horizon_slots=H, max_move_minutes=30)

    def state(self, idle, H=4, arrivals=None, shares=None):
        idle = np.asarray(idle, float)
        arr = np.zeros((H, 3)) if arrivals is None else np.asarray(arrivals, float)
        return PeriodState(0, NOW, idle, arr[0], arrivals_by_slot=arr, trip_shares=shares)

    def test_moves_ahead_of_future_demand(self):
        opt = self.optimizer()
        D = np.zeros((4, 3)); D[2, 2] = 1.0              # one rider at zone 2 in slot 2
        plan, cost = opt.solve(self.state([1, 0, 0]), D)
        self.assertAlmostEqual(cost, 2.0)                 # 2 miles, rider served
        D_now = np.zeros((4, 3)); D_now[0, 2] = 1.0       # rider now: the taxi cannot get there in time
        _, cost_now = opt.solve(self.state([1, 0, 0]), D_now)
        self.assertAlmostEqual(cost_now, 20.0)            # fare lost, no pointless move

    def test_taxis_freeing_up_are_used_and_not_moved_early(self):
        opt = self.optimizer()
        D = np.zeros((4, 3)); D[2, 2] = 1.0
        arrivals = np.zeros((4, 3)); arrivals[2, 2] = 1   # a busy taxi frees up at zone 2 in slot 2
        plan, cost = opt.solve(self.state([1, 0, 0], arrivals=arrivals), D)
        self.assertEqual(cost, 0.0)
        self.assertEqual(plan[0, 1] + plan[0, 2], 0)
        arrivals0 = np.zeros((4, 3)); arrivals0[0, 0] = 1  # frees up in slot 0 at zone 0: stays there in slot 0
        plan, _ = opt.solve(self.state([0, 0, 0], arrivals=arrivals0), np.zeros((4, 3)))
        self.assertEqual(plan[0, 0], 1)

    def test_served_taxis_reappear_at_dropoff_zone(self):
        opt = self.optimizer(H=3)
        D = np.zeros((3, 3)); D[0, 0] = 1.0; D[1, 2] = 1.0  # rider 0 -> 2 in slot 0, then a rider at 2 in slot 1
        to_two = np.eye(3); to_two[0] = [0, 0, 1]
        _, cost = opt.solve(self.state([1, 0, 0], H=3, shares=to_two), D)
        self.assertAlmostEqual(cost, 0.0)                  # the same taxi serves both

    def test_single_slot_matches_optimizer_rt(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            miles = rng.uniform(0.5, 5, (3, 3)); np.fill_diagonal(miles, 0)
            fare = rng.uniform(5, 25, 3)
            travel = rng.uniform(0, 800, (3, 3))
            idle = rng.integers(0, 3, 3).astype(float)
            demand = rng.integers(0, 3, 3).astype(float)
            one = TransportOptimizer(miles, fare, travel, 900).solve(state(idle), demand)[1]
            look = LookaheadOptimizer(miles, fare, travel, horizon_slots=1).solve(
                self.state(idle, H=1), demand[None, :])[1]
            self.assertAlmostEqual(one, look, places=6)

    def test_regret_of_wrong_location_counts_every_slot(self):
        opt = self.optimizer(H=4)
        st = self.state([2, 0, 0])
        at_two = np.zeros((4, 3)); at_two[1:, 2] = 1.0     # crowd at zone 2 for three slots
        at_zero = np.zeros((4, 3)); at_zero[1:, 0] = 1.0   # ... or at zone 0
        wrong_plan, _ = opt.solve(st, at_zero)
        regret = opt.evaluate(wrong_plan, at_two, st) - opt.solve(st, at_two)[1]
        self.assertGreater(regret, 1.0)   # staying put now loses the slot-1 rider at zone 2
        for alt in (at_two, at_zero, np.zeros((4, 3))):
            base, _ = opt.solve(st, at_two)
            self.assertGreaterEqual(opt.evaluate(base, alt, st) - opt.solve(st, alt)[1], -1e-6)

    def test_rejects_wrong_demand_shape(self):
        with self.assertRaises(ValueError):
            self.optimizer().solve(self.state([1, 0, 0]), np.zeros((2, 3)))


class ControllerTests(unittest.TestCase):
    def controller(self, policy="decision_aware", **cfg):
        # Event uplift: 3 extra riders at the believed zone (index = location).
        def demand(events, st):
            d = np.zeros(3)
            for values, exists in events:
                if values["end_time"] <= st.time + pd.Timedelta(minutes=15):
                    d[values["location"]] += 3 * exists
            return d
        config = ControllerConfig(policy=policy, tau_verify=1.0, tau_focus=5.0, tau_drop=1.0, **cfg)
        return EventAwareController(line_optimizer(), demand, pd.Timedelta(minutes=15), config)

    def test_registered(self):
        self.assertIn("EventAwareRepositioning", get_src_repositioning_strategies())

    def test_verifies_uncertain_location_then_replans(self):
        b = Belief(event_key="e", location={2: 0.55, 0: 0.45}, end_time={END - pd.Timedelta(minutes=30): 1.0},
                   magnitude={5000: 1.0}, exists=1.0)
        truth = {"e": SimpleNamespace(values=lambda: {"location": 0, "end_time": END, "magnitude": 5000})}
        reader = FixedBeliefs({"e": b}, truth)
        ctrl = self.controller()
        plan, signals, log = ctrl.run_step(state([3, 0, 0]), IngestorLink(reader))
        kinds = {s.kind for s in signals}
        self.assertIn("verify", kinds)
        verify = next(s for s in signals if s.kind == "verify")
        self.assertEqual(verify.attr, "location")
        self.assertGreater(verify.stake, 0)
        # After verification the event is at zone 0 where the taxis already are: no moves.
        self.assertEqual(plan[0, 1] + plan[0, 2], 0)
        self.assertEqual(ctrl.used, 1)

    def test_drops_unlikely_event_and_requests_missing(self):
        rumor = Belief(event_key="r", location={2: 1.0}, end_time={}, magnitude={}, exists=0.1)
        ctrl = self.controller()
        _, signals, log = ctrl.step(state([3, 0, 0]), {"r": rumor})
        self.assertEqual(log.events["r"]["missing"], ["end_time", "magnitude"])
        self.assertIn("request_missing", {s.kind for s in signals})

    def test_policy_none_sends_nothing(self):
        b = Belief(event_key="e", location={2: 0.5, 0: 0.5}, end_time={NOW: 1.0}, magnitude={5000: 1.0}, exists=1.0)
        _, signals, _ = self.controller("none").step(state([3, 0, 0]), {"e": b})
        self.assertEqual(signals, [])

    def test_budget_total_respected(self):
        b = Belief(event_key="e", location={2: 0.55, 0: 0.45}, end_time={NOW: 1.0}, magnitude={5000: 1.0}, exists=1.0)
        ctrl = self.controller("confidence", budget_total=1)
        ctrl.step(state([3, 0, 0]), {"e": b})
        _, signals, _ = ctrl.step(state([3, 0, 0]), {"e": b})
        self.assertFalse([s for s in signals if s.kind == "verify"])


if __name__ == "__main__":
    unittest.main()
