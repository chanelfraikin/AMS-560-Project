"""
Fleet + scenario simulator (component 5): holds the ground truth, advances time in
15-minute steps, applies the controller's plan and reports realized cost.

Zone-level model (no per-passenger queues):
  - available taxis per zone; a plan moves them; moves of < 15 min arrive this step,
    15-20 min moves arrive next step (CostModel.delay_steps)
  - true demand = historical pickups for that slot (replay) + the TRUE event's effect
  - served = min(available, demand); unmet pickups pay the fare penalty
  - served taxis reappear next step at zones drawn from that slot's historical dropoffs
  - fleet size is constant
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
from contracts import PROC, SLOT_MIN, CostModel, Event, SimState, Zones
from demand_predictor import DemandPredictor


@dataclass
class Scenario:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp                 # exclusive
    true_event: Event
    month: str = "2026-03"
    fleet_scale: float = 1.25         # x historical dropoffs; at 1.25 the oracle serves 98% of demand (1.0: 89%)

    def times(self) -> List[pd.Timestamp]:
        n = int((self.end - self.start) / pd.Timedelta(minutes=SLOT_MIN))
        return list(pd.date_range(self.start, periods=n, freq=f"{SLOT_MIN}min"))

    @property
    def n_steps(self) -> int:
        return len(self.times())


class FleetSimulator:
    def __init__(self, zones: Zones, cost_model: CostModel, demand_model: DemandPredictor,
                 scenario: Scenario, seed: int = 0):
        self.zones, self.cm, self.dm, self.sc = zones, cost_model, demand_model, scenario
        self.rng = np.random.default_rng(seed)
        d = np.load(PROC / f"demand_{scenario.month}.npz"); p = np.load(PROC / f"dropoffs_{scenario.month}.npz")
        self.pickups = d["counts"].astype(float); self.dropoffs = p["counts"].astype(float)
        self.slots = pd.to_datetime(d["slots"]); self.slot_index = {ts: i for i, ts in enumerate(self.slots)}
        self.move_cost = cost_model.move_cost(); self.delay = cost_model.delay_steps()
        self.times = scenario.times()
        self.reset()

    # ------------------------------------------------------------ API
    @property
    def true_event(self) -> Event:
        """The ground truth. The simulator (not the harness or the controller) is the source of the
        true event state; the event stream generator reads it from here (meeting correction)."""
        return self.sc.true_event

    def reset(self) -> SimState:
        i = self.slot_index[self.sc.start]
        fleet = np.rint(self.dropoffs[i - 1] * self.sc.fleet_scale)       # taxis that just dropped off
        self.pending: Dict[int, np.ndarray] = {}                         # step -> arrivals
        self.cum_cost = 0.0; self.cum_unmet = 0; self.history: List[dict] = []
        self.state = SimState(0, self.sc.start, fleet, self.cm.travel_min)
        return self.state

    def true_demand(self, t: pd.Timestamp) -> np.ndarray:
        hist = self.pickups[self.slot_index[t]]
        return np.rint(hist + self.dm.event_effect(self.sc.true_event.values(), t))

    def step(self, plan: np.ndarray) -> Tuple[Optional[SimState], dict]:
        s = self.state
        plan = np.rint(np.asarray(plan, dtype=float))
        if not np.allclose(plan.sum(axis=1), s.fleet):
            raise ValueError("plan rows must sum to the available fleet")
        moved = int(plan.sum() - np.trace(plan))

        # arrivals: short moves arrive now, longer moves arrive later
        now = np.zeros(self.zones.Z)
        for i, j in zip(*np.nonzero(plan)):
            d = self.delay[i, j]
            if d == 0:
                now[j] += plan[i, j]
            else:
                self.pending.setdefault(s.step + d, np.zeros(self.zones.Z))[j] += plan[i, j]
        available = now                       # delayed arrivals for this step were already added to s.fleet

        demand = self.true_demand(s.time)
        served = np.minimum(available, demand); unmet = demand - served; surplus = available - served
        realized = float((self.move_cost * plan).sum() + (self.cm.unmet_penalty * unmet).sum()
                         + self.cm.idle_penalty * surplus.sum())
        self.cum_cost += realized; self.cum_unmet += int(unmet.sum())

        # served taxis come back next step at historical dropoff zones; delayed moves land
        nxt = s.time + pd.Timedelta(minutes=SLOT_MIN)
        j = self.slot_index.get(nxt)
        probs = self.dropoffs[j] if j is not None else np.ones(self.zones.Z)
        probs = probs / probs.sum() if probs.sum() > 0 else np.ones(self.zones.Z) / self.zones.Z
        returning = self.rng.multinomial(int(served.sum()), probs)
        fleet_next = surplus + returning + self.pending.pop(s.step + 1, 0.0)
        in_transit = int(sum(v.sum() for v in self.pending.values()))

        info = dict(step=s.step, time=s.time, realized_cost=realized, demand=demand, served=served,
                    unmet=int(unmet.sum()), moved=moved, cum_cost=self.cum_cost)
        self.history.append(info)
        if s.step + 1 >= len(self.times):
            self.state = None
            return None, info
        self.state = SimState(s.step + 1, self.times[s.step + 1], fleet_next, self.cm.travel_min, in_transit)
        return self.state, info

    @property
    def cumulative_cost(self) -> float:
        return self.cum_cost


if __name__ == "__main__":
    from fleet_optimizer import FleetOptimizer
    zones = Zones(); cm = CostModel.from_processed(); dm = DemandPredictor(zones)
    ev = Event("demo", "concert", 186, pd.Timestamp("2026-03-10 19:30"), 1500)
    sc = Scenario("tue-concert", pd.Timestamp("2026-03-10 18:00"), pd.Timestamp("2026-03-10 21:00"), ev)
    sim = FleetSimulator(zones, cm, dm, sc); opt = FleetOptimizer.from_cost_model(cm)
    st = sim.reset(); print(f"{sc.n_steps} steps, initial fleet {int(st.fleet.sum())}")
    # policy A: stay put; policy B: optimize on the true demand (oracle); at several fleet sizes
    for scale in (1.0, 1.25, 1.5):
        sim = FleetSimulator(zones, cm, dm, Scenario(sc.name, sc.start, sc.end, ev, fleet_scale=scale))
        out = []
        for label, use_opt in (("stay put", False), ("oracle", True)):
            st = sim.reset(); demand_total = 0
            while st is not None:
                demand_total += int(sim.true_demand(st.time).sum())
                plan = np.diag(st.fleet) if not use_opt else opt.solve(st.fleet, sim.true_demand(st.time))[0]
                st, info = sim.step(plan)
            out.append(f"{label} ${sim.cumulative_cost:,.0f} (unmet {sim.cum_unmet}, {100*sim.cum_unmet/demand_total:.0f}% of demand)")
        print(f"fleet_scale {scale}: fleet {int(sim.history[0]['served'].sum() + sim.history[0]['unmet']) if False else int(np.rint(sim.dropoffs[sim.slot_index[sc.start]-1]*scale).sum())}: " + " | ".join(out))
