"""
Fleet + verification controller (component 7) - the decision-aware part.

Once per 15-minute step:
  1. v* = MAP value of each attribute; demand = predictor(v*); base_plan = optimizer(demand)
  2. for each attribute a: take the top-K candidate values from the belief, re-solve the
     optimizer for each, and measure
        R_a   expected regret of acting on v* if a were really v   (primary, $)
        D_a   expected plan divergence (fraction of taxis sent elsewhere)
        VOI_a value of information (= R_a under these definitions)
  3. pick which attribute to verify according to the policy:
        none           never
        generic        round-robin over attributes, regardless of value
        confidence     the attribute with the highest belief entropy
        decision_aware the attribute with the highest R_a / verify_cost_a  (if R_a > tau)
  4. return the plan, the verification requests and a log row.
The controller makes no LLM calls; verification is a request the harness routes to the ingestor.
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from contracts import ATTRS, Belief, SimState, StepLog, VerifyRequest, Zones
from demand_predictor import DemandPredictor
from fleet_optimizer import FleetOptimizer

POLICIES = ("none", "generic", "confidence", "decision_aware")


@dataclass
class ControllerConfig:
    policy: str = "decision_aware"
    K: int = 5                                   # candidate values per attribute
    budget_per_step: int = 1                     # verification requests per step
    budget_total: Optional[int] = None           # verification requests per scenario (None = unlimited)
    tau: float = 0.0                             # minimum expected regret ($) to bother verifying
    verify_cost: Dict[str, float] = field(default_factory=lambda: {a: 1.0 for a in ATTRS})


class FleetController:
    def __init__(self, zones: Zones, optimizer: FleetOptimizer, demand_model: DemandPredictor,
                 config: ControllerConfig = None):
        self.zones, self.opt, self.dm = zones, optimizer, demand_model
        self.cfg = config or ControllerConfig()
        assert self.cfg.policy in POLICIES, self.cfg.policy
        self._rr = 0
        self.used = 0                                # verification requests issued so far

    # ------------------------------------------------------------ pieces
    def decide(self, belief: Belief, state: SimState) -> Tuple[np.ndarray, float, np.ndarray]:
        demand = self.dm.predict(belief.map_values(), state.time, belief.exists)
        plan, cost = self.opt.solve(state.fleet, demand)
        return plan, cost, demand

    def sensitivity(self, belief: Belief, attr: str, state: SimState, base_plan: np.ndarray) -> Dict[str, float]:
        cands = belief.topk(attr, self.cfg.K)
        if len(cands) < 2:
            return {"R": 0.0, "D": 0.0, "VOI": 0.0, "n": len(cands)}
        probs = np.array([p for _, p in cands]); probs /= probs.sum()
        vals = belief.map_values()
        R = D = 0.0
        for (v, _), p in zip(cands, probs):
            d_v = self.dm.predict({**vals, attr: v}, state.time, belief.exists)
            plan_v, _ = self.opt.solve(state.fleet, d_v)
            regret_v = self.opt.evaluate(base_plan, d_v) - self.opt.evaluate(plan_v, d_v)
            R += p * max(0.0, regret_v)
            D += p * self.opt.plan_divergence(base_plan, plan_v)
        return {"R": float(R), "D": float(D), "VOI": float(R), "n": len(cands)}

    def select_verification(self, sens: Dict[str, Dict[str, float]], belief: Belief) -> List[str]:
        budget, pol = self.cfg.budget_per_step, self.cfg.policy
        if self.cfg.budget_total is not None:
            budget = min(budget, self.cfg.budget_total - self.used)
        known = [a for a in ATTRS if belief.map_value(a) is not None]
        if pol == "none" or not known or budget <= 0:
            return []
        if pol == "generic":
            picks = []
            for _ in range(min(budget, len(known))):
                picks.append(known[self._rr % len(known)]); self._rr += 1
            return picks
        if pol == "confidence":
            ranked = sorted(known, key=lambda a: -belief.entropy(a))
            return [a for a in ranked if belief.entropy(a) > 0][:budget]
        ranked = sorted(known, key=lambda a: -sens[a]["R"] / self.cfg.verify_cost.get(a, 1.0))
        return [a for a in ranked if sens[a]["R"] > self.cfg.tau][:budget]

    # ------------------------------------------------------------ API
    def step(self, state: SimState, belief: Belief) -> Tuple[np.ndarray, List[VerifyRequest], StepLog]:
        plan, cost, demand = self.decide(belief, state)
        if belief.is_complete():
            sens = {a: self.sensitivity(belief, a, state, plan) for a in ATTRS}
        else:
            sens = {a: {"R": 0.0, "D": 0.0, "VOI": 0.0, "n": 0} for a in ATTRS}
        picks = self.select_verification(sens, belief)
        self.used += len(picks)
        reqs = [VerifyRequest(a, belief.map_value(a), sens[a]["R"], state.step) for a in picks]
        log = StepLog(state.step, state.time, belief.map_values(), belief.exists, sens, picks, cost, demand)
        return plan, reqs, log


if __name__ == "__main__":
    import pandas as pd
    from contracts import CostModel, Event
    from fleet_simulator import FleetSimulator, Scenario
    zones = Zones(); cm = CostModel.from_processed(); dm = DemandPredictor(zones)
    opt = FleetOptimizer.from_cost_model(cm)
    ev = Event("demo", "concert", 186, pd.Timestamp("2026-03-10 19:30"), 1500)
    sc = Scenario("tue-concert", pd.Timestamp("2026-03-10 19:00"), pd.Timestamp("2026-03-10 21:00"), ev)
    sim = FleetSimulator(zones, cm, dm, sc); state = sim.reset()
    # hand-made belief: 60% MSG / 40% Garment District, time and magnitude fairly sure
    b = Belief("evt", {186: 0.6, 100: 0.4}, {ev.end_time: 0.8, ev.end_time + pd.Timedelta(minutes=30): 0.2},
               {1500: 0.7, 3000: 0.3}, exists=0.9)
    ctrl = FleetController(zones, opt, dm, ControllerConfig(policy="decision_aware"))
    # advance to the step when the event ends, where the location matters
    while state.time < ev.end_time:
        state, _ = sim.step(np.diag(state.fleet))
    plan, reqs, log = ctrl.step(state, b)
    for a in ATTRS:
        print(f"{a:10s} R=${log.sensitivities[a]['R']:8,.0f}  D={log.sensitivities[a]['D']:.3f}  H={b.entropy(a):.2f}")
    print("decision_aware requests:", [r.attr for r in reqs])
    for pol in ("generic", "confidence"):
        ctrl2 = FleetController(zones, opt, dm, ControllerConfig(policy=pol))
        print(f"{pol:>14} requests:", [r.attr for r in ctrl2.step(state, b)[1]])
