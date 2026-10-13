"""
Fleet optimizer (component 6): single-step transportation LP over zones.

  minimize   sum_ij c_ij x_ij + sum_j p_j u_j + q sum_j s_j
  subject to sum_j x_ij = n_i                (every available taxi goes somewhere)
             sum_i x_ij + u_j - s_j = d_j    (supply + unmet - surplus = demand)
             x, u, s >= 0

Totally unimodular, so the LP optimum is integer when n and d are integer.
Deterministic: one demand vector in, one plan out. All uncertainty handling
lives in the Fleet + Verification Controller, which calls this many times.
"""
from __future__ import annotations

import hashlib
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
from contracts import CostModel


class FleetOptimizer:
    UNREACHABLE = 1e6   # $ cost placed on moves longer than max_move_minutes

    def __init__(self, cost_matrix, unmet_penalty, idle_penalty=0.0, cost_per_minute=0.5,
                 max_move_minutes=20.0):
        """
        cost_matrix:      (Z,Z) travel minutes zone i -> j
        unmet_penalty:    scalar or (Z,) $ per unmet pickup in zone j
        idle_penalty:     $ per surplus taxi (default 0: a surplus taxi already earns nothing)
        cost_per_minute:  $ per taxi-minute of repositioning (default 0.50)
        max_move_minutes: moves longer than this cannot be completed inside one 15-min
                          step and are made prohibitively expensive (default 20)
        """
        minutes = np.asarray(cost_matrix, dtype=float)
        self.Z = minutes.shape[0]
        self.C = minutes * cost_per_minute
        np.fill_diagonal(self.C, 0.0)                      # staying put is free
        unreachable = (minutes > max_move_minutes) & ~np.eye(self.Z, dtype=bool)
        self.C[unreachable] = self.UNREACHABLE
        self.reachable = ~unreachable
        self.p = np.broadcast_to(np.asarray(unmet_penalty, dtype=float), self.Z).copy()
        self.q = float(idle_penalty)
        self._A = self._build_constraints()
        self._cache = {}

    @classmethod
    def from_cost_model(cls, cm: CostModel) -> "FleetOptimizer":
        return cls(cm.travel_min, cm.unmet_penalty, cm.idle_penalty, cm.cost_per_minute, cm.max_move_minutes)

    @classmethod
    def from_processed(cls, **kw) -> "FleetOptimizer":
        return cls.from_cost_model(CostModel.from_processed(**kw))

    def _build_constraints(self):
        Z, nx = self.Z, self.Z * self.Z
        rows, cols, vals = [], [], []
        for i in range(Z):                               # row i: sum_j x_ij = n_i
            rows += [i] * Z; cols += list(range(i * Z, (i + 1) * Z)); vals += [1.0] * Z
        for j in range(Z):                               # row Z+j: sum_i x_ij + u_j - s_j = d_j
            rows += [Z + j] * Z; cols += list(range(j, nx, Z)); vals += [1.0] * Z
            rows += [Z + j, Z + j]; cols += [nx + j, nx + Z + j]; vals += [1.0, -1.0]
        return coo_matrix((vals, (rows, cols)), shape=(2 * Z, nx + 2 * Z)).tocsr()

    @staticmethod
    def _key(n, d):
        return hashlib.md5(np.ascontiguousarray(n).tobytes() + np.ascontiguousarray(d).tobytes()).hexdigest()

    def solve(self, n, d) -> Tuple[np.ndarray, float]:
        """Returns (plan x (Z,Z) integer, predicted cost $). Demand is rounded to integers."""
        n = np.rint(np.asarray(n, dtype=float)); d = np.rint(np.asarray(d, dtype=float))
        k = self._key(n, d)
        if k in self._cache:
            return self._cache[k]
        Z, nx = self.Z, self.Z * self.Z
        cost = np.concatenate([self.C.ravel(), self.p, np.full(Z, self.q)])
        b = np.concatenate([n, d])
        res = linprog(cost, A_eq=self._A, b_eq=b, bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        x = np.rint(res.x[:nx]).reshape(Z, Z)
        out = (x, float(res.fun))
        self._cache[k] = out
        return out

    def solve_batch(self, n, demands: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, float]]:
        return [self.solve(n, d) for d in demands]

    def evaluate(self, x: np.ndarray, d) -> float:
        """Cost of a FIXED plan x under demand d. Used by the controller for regret."""
        d = np.rint(np.asarray(d, dtype=float))
        supply = x.sum(axis=0)
        unmet = np.maximum(d - supply, 0.0)
        surplus = np.maximum(supply - d, 0.0)
        return float((self.C * x).sum() + (self.p * unmet).sum() + self.q * surplus.sum())

    @staticmethod
    def plan_divergence(x_a: np.ndarray, x_b: np.ndarray) -> float:
        """Fraction of taxis whose destination differs between two plans."""
        tot = x_a.sum()
        return 0.0 if tot == 0 else float(np.abs(x_a - x_b).sum() / (2 * tot))


# ---------------------------------------------------------------- tests
def _toy_test():
    C = np.array([[1, 5, 9, 9, 9],
                  [5, 1, 5, 9, 9],
                  [9, 5, 1, 5, 9],
                  [9, 9, 5, 1, 5],
                  [9, 9, 9, 5, 1]], dtype=float)
    opt = FleetOptimizer(C, unmet_penalty=20.0, cost_per_minute=1.0)
    n = np.array([10, 0, 0, 0, 0]); d = np.array([0, 4, 0, 0, 6])
    x, cost = opt.solve(n, d)
    assert np.allclose(x.sum(1), n), "row sums"
    # expected: 4 taxis 0->1 (5 each), 6 taxis 0->4 (9 each) = 20 + 54 = 74 < any unmet (20 each)
    assert abs(cost - 74) < 1e-6, cost
    assert abs(opt.evaluate(x, d) - cost) < 1e-6
    # demand equal to fleet -> stay put, staying is free
    x2, c2 = opt.solve(np.array([3, 3, 3, 3, 3]), np.array([3, 3, 3, 3, 3]))
    assert np.allclose(np.diag(x2), 3) and abs(c2) < 1e-6
    # regret: plan for d, evaluated under d' where demand moved from zone 4 to zone 3
    d2 = np.array([0, 4, 0, 6, 0])
    x_alt, _ = opt.solve(n, d2)
    regret = opt.evaluate(x, d2) - opt.evaluate(x_alt, d2)
    assert regret > 0, regret
    print(f"toy test ok: cost {cost}, regret of wrong-location plan {regret:.0f}, "
          f"divergence {opt.plan_divergence(x, x_alt):.2f}")


def _real_test():
    import time, pandas as pd
    from contracts import PROC, Zones
    opt = FleetOptimizer.from_processed()
    dem = np.load(PROC / "demand_2026-03.npz"); drop = np.load(PROC / "dropoffs_2026-03.npz")
    slots = pd.to_datetime(dem["slots"])
    t = int(np.where(slots == pd.Timestamp("2026-03-10 19:30"))[0][0])   # a Tuesday evening
    n = drop["counts"][t - 1]          # taxis that just dropped off = available
    d = dem["counts"][t]               # pickups in the next 15 min
    t0 = time.perf_counter(); x, cost = opt.solve(n, d); dt = time.perf_counter() - t0
    moved = x.sum() - np.trace(x)
    unmet = np.maximum(d - x.sum(0), 0).sum()
    assert (x[~opt.reachable] == 0).all(), "plan used an unreachable move"
    print(f"real slot {slots[t]}: Z={opt.Z}, fleet {n.sum()}, demand {d.sum()}, "
          f"moved {int(moved)} taxis, unmet {int(unmet)}, cost ${cost:,.0f}, solve {dt*1000:.1f} ms, "
          f"reachable pairs {int(opt.reachable.sum())}/{opt.Z*opt.Z}")
    zones = Zones()
    msg, alt = zones.idx(186), zones.idx(100)        # Penn Station/MSG vs Garment District
    d_msg = d.copy(); d_msg[msg] += 300
    d_alt = d.copy(); d_alt[alt] += 300
    x_msg, _ = opt.solve(n, d_msg); x_alt, _ = opt.solve(n, d_alt)
    regret = opt.evaluate(x_msg, d_alt) - opt.evaluate(x_alt, d_alt)
    print(f"  believed MSG(+300) but truly neighbor zone: regret ${regret:,.0f}, "
          f"plan divergence {opt.plan_divergence(x_msg, x_alt):.3f}")
    t0 = time.perf_counter(); opt.solve_batch(n, [d + np.random.randint(0, 5, len(d)) for _ in range(30)])
    print(f"  30 fresh solves: {(time.perf_counter()-t0)*1000:.0f} ms total")


if __name__ == "__main__":
    _toy_test()
    _real_test()
