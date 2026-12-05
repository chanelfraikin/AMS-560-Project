"""FleetPy adapter for the decision-aware event controller (Controller/fleet_controller).

Each repositioning step:
  1. Feed the event ingestor the generated reports timestamped up to now.
  2. Read one belief per event key (location as TLC zone, end time, attendance).
  3. Run the controller: demand from the XGBoost forecaster for the belief and
     its alternatives, OptimizerRT plan, regret-based signals; a verify signal
     queries the generator's trusted channel and the step is re-planned.
  4. Dispatch the plan's off-diagonal moves to the nearest idle vehicles,
     exactly as GreedyZoneRepositioning does.

Requires op_fc_type: XGBoostDemandForecast (for counterfactual event demand) and
op_repo_horizons: [0, period]. The reports come from Event_Ingestor_and_Generator
for one true event described in op_event_scenario_path (JSON):
  {"events": [{"event_id": "msg", "event_type": "basketball game",
               "location": 161, "end_time": "09:00", "magnitude": 15000}],
   "error_spec": "location:single:large", "seed": 0, "stream_hours": 3,
   "event_duration_h": 2.0, "cost_per_mile": 1.0,
   "controller": {"tau_verify": 25.0, ...}, "generator": {...}}
end_time is HH:MM on op_forecast_start_date or a full timestamp; location is a
TLC zone ID. An empty "events" list runs the controller with no event. Event
demand is NOT added to FleetPy's request file: the simulated riders are only
those in rq_file.
"""
import csv
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.fleetctrl.repositioning.GreedyZoneRepositioning import GreedyZoneRepositioning
from src.fleetctrl.repositioning.greedy_policy import ZoneMove
from src.fleetctrl.repositioning.event_aware_policy import (ATTRS, ControllerConfig, EventAwareController,
                                                            IngestorLink, PeriodState, TransportOptimizer)
from src.fleetctrl.planning.VehiclePlan import VehiclePlan, RoutingTargetPlanStop
from src.misc.globals import G_PLANSTOP_STATES


INPUT_PARAMETERS_EventAwareRepositioning = {
    "doc": "Decision-aware event controller: LLM event beliefs, XGBoost what-if demand, OptimizerRT transport LP.",
    "inherit": "RepositioningBase",
    "input_parameters_mandatory": ["op_event_scenario_path"],
    "input_parameters_optional": ["op_weight_on_fc", "op_event_policy", "op_event_budget_per_step",
                                  "op_event_budget_total", "op_event_module_dir", "op_event_contracts_dir",
                                  "op_event_ingestor_config"],
    "mandatory_modules": ["op_fc_type"], "optional_modules": [],
}

METERS_PER_MILE = 1609.344


def _resolve(path, dir_names):
    path = Path(path)
    return path if path.is_absolute() else Path(dir_names["main"]) / path


class _ReaderAdapter:
    """Gives the EventIngestor the get_beliefs/verify interface IngestorLink expects."""

    def __init__(self, ingestor):
        self.ing = ingestor

    def get_beliefs(self, now):
        out = {}
        for key in list(self.ing._event_claims.keys()):
            b = self.ing.get_belief(now, key)
            if b.exists > 0 or any(b.dist(a) for a in ATTRS):
                out[key] = b
        return out

    def verify(self, attr, now, event_key=None):
        return self.ing.verify(attr, now, event_key=event_key)


class EventAwareRepositioning(GreedyZoneRepositioning):
    def __init__(self, fleetctrl, operator_attributes, dir_names, solver=None):
        super().__init__(fleetctrl, operator_attributes, dir_names, solver=solver)
        fc = self.zone_system
        if not hasattr(fc, "get_departure_forecasts_for_events"):
            raise ValueError("EventAwareRepositioning requires op_fc_type: XGBoostDemandForecast")
        scenario = json.loads(_resolve(operator_attributes["op_event_scenario_path"], dir_names).read_text())
        modules = self._import_event_modules(operator_attributes, dir_names)
        self.Zones, self.Event = modules["contracts"].Zones, modules["contracts"].Event

        def stamp(value):
            ts = pd.Timestamp(value) if len(str(value)) > 5 else fc.start_date + pd.Timedelta(str(value) + ":00")
            if ts.tz is not None:
                raise ValueError("Event times must be naive local times")
            return ts

        events = scenario.get("events", [])
        if len(events) > 1:
            raise ValueError("One true event per run: the trusted channel cannot tell events apart")
        self.true_events = [self.Event(str(e["event_id"]), str(e.get("event_type", "event")), int(e["location"]),
                                       stamp(e["end_time"]), int(e["magnitude"])) for e in events]
        self.error_spec = scenario.get("error_spec")
        self.seed = int(scenario.get("seed", 0))
        self.stream_hours = float(scenario.get("stream_hours", 3.0))
        self.duration = pd.Timedelta(hours=float(scenario.get("event_duration_h", 2.0)))
        self.cost_per_mile = float(scenario.get("cost_per_mile", 1.0))
        if not (self.stream_hours > 0 and self.duration > pd.Timedelta(0) and self.cost_per_mile >= 0):
            raise ValueError("stream_hours and event_duration_h must be positive, cost_per_mile nonnegative")

        controller = dict(scenario.get("controller", {}))
        for key, option, cast in (("policy", "op_event_policy", str), ("budget_per_step", "op_event_budget_per_step", int),
                                  ("budget_total", "op_event_budget_total", int)):
            if operator_attributes.get(option) not in (None, ""):
                controller[key] = cast(operator_attributes[option])
        for key in ("prior_minutes_to_end", "prior_magnitude"):
            if key in controller:
                controller[key] = tuple(controller[key])
        self.controller = EventAwareController(None, self._demand, pd.Timedelta(seconds=self.list_horizons[1]),
                                               ControllerConfig(**controller))

        # Fares per FleetPy zone from data/processed (TLC order of contracts.Zones).
        world = self.Zones()
        fare_by_tlc = dict(zip(world.ids, np.load(Path(modules["contracts"].PROC) / "fare.npy")))
        mean_fare = float(np.mean(list(fare_by_tlc.values())))
        self.fare = np.array([fare_by_tlc.get(t, mean_fare) for t in fc.tlc_ids], dtype=float)

        gen_mod, ing_mod = modules["event_stream_generator"], modules["event_ingestor"]
        gen_cfg = gen_mod.GeneratorConfig(**{"realtime": False, "db_path": ":memory:", **scenario.get("generator", {})})
        self.generator = gen_mod.EventStreamGenerator(world, gen_cfg, seed=self.seed, db_path=":memory:", config_path=None)
        ing_path = operator_attributes.get("op_event_ingestor_config")
        ing_cfg = (ing_mod.IngestorConfig.from_file(_resolve(ing_path, dir_names)) if ing_path
                   else ing_mod.IngestorConfig())
        truth = self.true_events[0] if self.true_events else None
        trusted = (lambda attr, now: self.generator.trusted_reports(truth, attr, now)) if truth else (lambda a, n: [])
        self.ingestor = ing_mod.EventIngestor(world, ing_cfg, trusted_channel=trusted, config_path=None)
        self.link = IngestorLink(_ReaderAdapter(self.ingestor))
        self.reports = None
        self.n_ingested = 0
        self.step_count = 0

        out = Path(self.output_dir)
        self.moves_file = out / f"4-{fleetctrl.op_id}_event_moves.csv"
        self.decisions_file = out / f"4-{fleetctrl.op_id}_event_decisions.csv"
        self.signals_file = out / f"4-{fleetctrl.op_id}_event_signals.csv"
        self.beliefs_file = out / f"4-{fleetctrl.op_id}_event_beliefs.csv"

    @staticmethod
    def _import_event_modules(operator_attributes, dir_names):
        module_dir = _resolve(operator_attributes.get("op_event_module_dir", "../../Event_Ingestor_and_Generator"), dir_names)
        contracts_dir = _resolve(operator_attributes.get("op_event_contracts_dir", "../../src"), dir_names)
        for path in (module_dir, contracts_dir):
            if not path.is_dir():
                raise ValueError(f"Event module directory not found: {path}")
        # The event modules import `contracts` and each other as top-level modules.
        if str(module_dir) not in sys.path:
            sys.path.insert(0, str(module_dir))
        if str(contracts_dir) not in sys.path:
            sys.path.append(str(contracts_dir))
        return {name: importlib.import_module(name)
                for name in ("contracts", "event_stream_generator", "event_ingestor")}

    # --------------------------------------------------------------- demand
    def _event_table(self, values):
        return [{"start_time": pd.Timestamp(values["end_time"]) - self.duration,
                 "location_id": int(values["location"]), "expected_attendance": float(values["magnitude"])}]

    def _demand(self, events, state):
        """Baseline forecast plus P(exists) * uplift of each event, per FleetPy zone."""
        t0 = (state.time - self.zone_system.start_date).total_seconds()
        t1 = t0 + self.list_horizons[1]
        forecast = self.zone_system.get_departure_forecasts_for_events
        base = np.array([forecast(t0, t1, [])[z] for z in self.zone_ids])
        total = base.copy()
        for values, exists in events:
            with_event = forecast(t0, t1, self._event_table(values))
            total += float(exists) * (np.array([with_event[z] for z in self.zone_ids]) - base)
        return np.maximum(total, 0.0)

    # ------------------------------------------------------------ decisions
    def _ingest_until(self, now):
        if self.reports is None:
            self.reports = (self.generator.generate(self.true_events[0], now, now + pd.Timedelta(hours=self.stream_hours),
                                                    self.error_spec, seed=self.seed) if self.true_events else [])
            self.reports.sort(key=lambda r: r.timestamp)
        new = []
        while self.n_ingested < len(self.reports) and self.reports[self.n_ingested].timestamp <= now:
            new.append(self.reports[self.n_ingested])
            self.n_ingested += 1
        if new:
            self.ingestor.ingest(new)
        return len(new)

    def determine_and_create_repositioning_plans(self, sim_time, lock=None):
        # RepositioningBase only: advance the forecaster, then plan here.
        super(GreedyZoneRepositioning, self).determine_and_create_repositioning_plans(sim_time, lock)
        lock = self.lock_repo_assignments if lock is None else lock
        horizon = self.list_horizons[1]
        end = sim_time + horizon
        now = self.zone_system.start_date + pd.Timedelta(seconds=float(sim_time))
        n_new = self._ingest_until(now)

        idle = {z: [] for z in self.zone_ids}
        arrivals = {z: 0 for z in self.zone_ids}
        for vehicle in self.fleetctrl.sim_vehicles:
            plan = self.fleetctrl.veh_plans[vehicle.vid]
            if not plan.list_plan_stops:
                zone = self.zone_system.get_zone_from_pos(vehicle.pos)
                if zone in idle and not vehicle.pax:
                    idle[zone].append(vehicle)
            else:
                stop = plan.list_plan_stops[-1]
                zone = self.zone_system.get_zone_from_pos(stop.get_pos())
                arrival, departure = stop.get_planned_arrival_and_departure_time()
                available_at = departure if departure is not None else arrival
                if zone in arrivals and available_at is not None and sim_time <= available_at < end:
                    arrivals[zone] += 1

        positions = {z: (self.centroids[z], None, None) for z in self.zone_ids}
        costs = [[self.routing_engine.return_travel_costs_1to1(positions[o], positions[d])
                  for d in self.zone_ids] for o in self.zone_ids]
        travel = np.array([[c[1] for c in row] for row in costs], dtype=float)
        miles = np.array([[c[2] for c in row] for row in costs], dtype=float) / METERS_PER_MILE
        self.controller.opt = TransportOptimizer(miles, self.fare, travel, horizon, self.cost_per_mile, self.weight)
        state = PeriodState(self.step_count, now, np.array([len(idle[z]) for z in self.zone_ids], dtype=float),
                            np.array([arrivals[z] for z in self.zone_ids], dtype=float))
        plan, signals, log = self.controller.run_step(state, self.link)
        self.step_count += 1

        moves = [ZoneMove(self.zone_ids[i], self.zone_ids[j], int(plan[i, j]))
                 for i, j in zip(*np.nonzero(plan)) if i != j]
        changed, records = [], []
        for move in sorted(moves, key=lambda m: (travel[self.zone_ids.index(m.origin_zone),
                                                         self.zone_ids.index(m.destination_zone)],
                                                  m.origin_zone, m.destination_zone)):
            candidates = []
            for vehicle in idle[move.origin_zone]:
                _, tt, distance = self.routing_engine.return_travel_costs_1to1(
                    vehicle.pos, positions[move.destination_zone])
                if math.isfinite(tt) and 0 <= tt <= horizon:
                    candidates.append((tt, vehicle.vid, distance, vehicle))
            assigned = 0
            for tt, vid, distance, vehicle in sorted(candidates):
                if assigned >= move.count:
                    break
                if self.fleetctrl.veh_plans[vid].list_plan_stops or vehicle.pax:
                    continue
                stop = RoutingTargetPlanStop(positions[move.destination_zone], locked=lock,
                                             planstop_state=G_PLANSTOP_STATES.REPO_TARGET)
                vplan = VehiclePlan(vehicle, sim_time, self.routing_engine, [stop])
                if not vplan.is_feasible():
                    continue
                self.fleetctrl.assign_vehicle_plan(vehicle, vplan, sim_time)
                if lock:
                    self.fleetctrl.lock_current_vehicle_plan(vid)
                idle[move.origin_zone].remove(vehicle)
                changed.append(vid)
                assigned += 1
                records.append(dict(sim_time=sim_time, vehicle_id=vid, origin_zone=move.origin_zone,
                                    destination_zone=move.destination_zone,
                                    destination_node=self.centroids[move.destination_zone],
                                    travel_time=tt, distance=distance, locked=lock))

        self._append(self.moves_file, records, ["sim_time", "vehicle_id", "origin_zone", "destination_zone",
                                              "destination_node", "travel_time", "distance", "locked"])
        self._append(self.decisions_file, [dict(
            sim_time=sim_time, horizon_end=end, policy=self.controller.cfg.policy, reports_ingested=n_new,
            events=len(log.events), forecast_requests=float(log.predicted_demand.sum()),
            idle=int(state.idle.sum()), arrivals=int(state.arrivals.sum()), predicted_cost=log.predicted_cost,
            planned_moves=int(sum(m.count for m in moves)), assigned_moves=len(changed),
            verifications_used=self.controller.used)],
            ["sim_time", "horizon_end", "policy", "reports_ingested", "events", "forecast_requests", "idle",
             "arrivals", "predicted_cost", "planned_moves", "assigned_moves", "verifications_used"])
        self._append(self.signals_file, [dict(sim_time=sim_time, kind=s.kind, event_id=s.event_id, attr=s.attr or "",
                                             value=s.value, stake=s.stake, reason=s.reason) for s in signals],
                     ["sim_time", "kind", "event_id", "attr", "value", "stake", "reason"])
        self._append(self.beliefs_file, [dict(sim_time=sim_time, event_id=eid, status=e["status"], exists=e["exists"],
                                             location=e["values"]["location"], end_time=e["values"]["end_time"],
                                             magnitude=e["values"]["magnitude"], missing="|".join(e["missing"]),
                                             stake_location=e["stake"].get("facts", {}).get("location", ""),
                                             stake_end_time=e["stake"].get("facts", {}).get("end_time", ""),
                                             stake_magnitude=e["stake"].get("facts", {}).get("magnitude", ""),
                                             stake_exists=e["stake"].get("exists", ""))
                                        for eid, e in log.events.items()],
                     ["sim_time", "event_id", "status", "exists", "location", "end_time", "magnitude", "missing",
                      "stake_location", "stake_end_time", "stake_magnitude", "stake_exists"])
        return changed
