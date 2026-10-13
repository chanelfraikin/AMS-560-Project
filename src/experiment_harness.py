"""
Experiment harness (component 2, experiment side): wires every component together
for one scenario run, and runs the RQ1 / RQ2 grids.

One run (System.run):
    simulator.true_event -> generator -> reports (with injected errors) [skipped for the oracle]
    each 15-min step:
        ingestor.ingest(reports that have arrived)  -> belief         [oracle: belief = truth]
        controller.step(sim_state, belief)          -> plan, verify requests, sensitivities
        ingestor.verify(attr) for each request      -> updated belief; controller re-plans
        simulator.step(plan)                        -> realized cost, next sim_state
    metrics: true cumulative cost, predicted cost, regret vs the oracle run,
             verifications used, final attribute error, demand MAE

Usage:
    python -I src/experiment_harness.py --quick            # 1 attr x 1 size x 4 conditions x 4 policies
    python -I src/experiment_harness.py --full --seeds 5    # 3 x 3 x 4 x 4 x 5 = 720 runs (~1 h)
    python -I src/experiment_harness.py --attrs location --conditions contradictory --policies none decision_aware
    python -I src/experiment_harness.py --quick --budget 3   # scarce verification: 3 per scenario
    python -I src/experiment_harness.py --full --seeds 5 --workers 8 --claims-cache results/claims_cache.json
                                                            # LLM-read messages (see llm_pipeline.py), 8 processes
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import argparse
import itertools
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from contracts import ATTRS, ROOT, Belief, CostModel, Event, Zones
from demand_predictor import DemandPredictor
from event_ingestor import ClaimCache, EventIngestor, IngestorConfig, LLMExtractor
from event_stream_generator import CONDITIONS, ErrorSpec, EventStreamGenerator, GeneratorConfig
from fleet_controller import POLICIES, ControllerConfig, FleetController
from fleet_optimizer import FleetOptimizer
from fleet_simulator import FleetSimulator, Scenario

RESULTS = ROOT / "results"


@dataclass
class SystemConfig:
    gen: GeneratorConfig = field(default_factory=GeneratorConfig)
    ing: IngestorConfig = field(default_factory=IngestorConfig)
    ctrl: ControllerConfig = field(default_factory=ControllerConfig)
    cost: Dict[str, float] = field(default_factory=dict)      # CostModel kwargs (cost_per_minute, ...)
    demand: Dict[str, float] = field(default_factory=dict)    # DemandPredictor kwargs (taxi_share, ...)
    replan_after_verify: bool = True                          # act on the verified belief in the same step
    claims_cache: str = ""                                    # path to a ClaimCache JSON (llm_pipeline.py extract); "" = regex extractor
    bank: str = ""                                            # paraphrase bank JSON for report text; "" = templates


@dataclass
class ScenarioResult:
    scenario: str
    error: str
    policy: str
    seed: int
    true_cost: float
    predicted_cost: float
    oracle_cost: float = math.nan
    n_verify: int = 0
    verify_location: int = 0
    verify_end_time: int = 0
    verify_magnitude: int = 0
    loc_correct: float = math.nan
    loc_err_mi: float = math.nan
    time_err_min: float = math.nan
    mag_rel_err: float = math.nan
    demand_mae: float = math.nan
    unmet: int = 0
    n_reports: int = 0
    n_corrupt: int = 0
    runtime_s: float = 0.0
    n_fallback: int = 0                       # messages not in the claim cache, read by the regex instead
    logs: list = field(default_factory=list, repr=False)

    @property
    def regret(self) -> float:
        return self.true_cost - self.oracle_cost

    def row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "logs"}
        d["regret"] = self.regret
        return d


class Shared:
    """Heavy objects built once and reused across runs."""

    def __init__(self, cfg: SystemConfig, month: str = "2026-03"):
        self.zones = Zones()
        self.cm = CostModel.from_processed(**cfg.cost)
        self.dm = DemandPredictor(self.zones, month=month, **cfg.demand)
        self.opt = FleetOptimizer.from_cost_model(self.cm)
        self.cache = ClaimCache(cfg.claims_cache) if cfg.claims_cache else None


class System:
    """All components wired for ONE scenario run."""

    def __init__(self, sh: Shared, scenario: Scenario, policy: str, error_spec: Optional[ErrorSpec],
                 seed: int, cfg: SystemConfig, oracle: bool = False):
        self.sh, self.sc, self.policy, self.spec, self.seed, self.cfg, self.oracle = sh, scenario, policy, error_spec, seed, cfg, oracle
        self.sim = FleetSimulator(sh.zones, sh.cm, sh.dm, scenario, seed=seed)
        ev = self.sim.true_event          # the simulator holds the ground truth; the harness only passes it on
        ctrl_cfg = ControllerConfig(**{**cfg.ctrl.__dict__, "policy": "none" if oracle else policy})
        self.ctrl = FleetController(sh.zones, sh.opt, sh.dm, ctrl_cfg)
        if not oracle:
            gen_cfg = cfg.gen
            if cfg.bank:
                gen_cfg = GeneratorConfig(**{**cfg.gen.__dict__, "text_backend": "bank", "bank_path": cfg.bank})
            self.gen = EventStreamGenerator(sh.zones, gen_cfg, seed=seed)
            self.reports = self.gen.generate(ev, scenario.start, scenario.end, error_spec)
            extractor = LLMExtractor(sh.zones, None, sh.cache, fallback=True) if sh.cache is not None else None
            self.ing = EventIngestor(sh.zones, cfg.ing, extractor=extractor,
                                     trusted_channel=lambda attr, now: self.gen.trusted_reports(ev, attr, now))
        else:
            self.reports, self.ing = [], None

    def run(self) -> ScenarioResult:
        t0 = time.perf_counter()
        ev, zones = self.sim.true_event, self.sh.zones
        state = self.sim.reset()
        logs, demand_errs, pending = [], [], list(self.reports)
        while state is not None:
            now = state.time
            # 1. event stream -> belief
            if self.oracle:
                belief = Belief.point(ev)
            else:
                arrived = [r for r in pending if r.timestamp <= now]
                pending = pending[len(arrived):]
                self.ing.ingest(arrived)
                belief = self.ing.get_belief(now)
            # 2. controller: plan + sensitivities + verification requests
            plan, reqs, log = self.ctrl.step(state, belief)
            # 3. verification round-trip through the ingestor, then re-plan on the new belief
            if reqs and not self.oracle:
                for r in reqs:
                    belief = self.ing.verify(r.attr, now)
                if self.cfg.replan_after_verify:
                    plan, log.predicted_cost, log.predicted_demand = self.ctrl.decide(belief, state)
                    log.belief_map, log.exists = belief.map_values(), belief.exists
            # 4. simulator applies the plan and reports what really happened
            state, info = self.sim.step(plan)
            log.realized_cost, log.true_demand, log.unmet, log.moved = info["realized_cost"], info["demand"], info["unmet"], info["moved"]
            demand_errs.append(float(np.abs(log.predicted_demand - info["demand"]).mean()))
            logs.append(log)

        last = logs[-1].belief_map
        res = ScenarioResult(
            scenario=self.sc.name, error=str(self.spec) if self.spec else "clean", policy="oracle" if self.oracle else self.policy,
            seed=self.seed, true_cost=self.sim.cumulative_cost, predicted_cost=float(sum(l.predicted_cost for l in logs)),
            demand_mae=float(np.mean(demand_errs)), unmet=self.sim.cum_unmet, logs=logs,
            n_reports=len(self.reports), n_corrupt=sum(r.is_corrupt for r in self.reports),
            runtime_s=time.perf_counter() - t0)
        if self.ing is not None:
            res.n_verify = self.ing.n_verifications
            res.n_fallback = getattr(self.ing.extract, "n_fallback", 0)
            for v in self.ing.verify_log:
                setattr(res, f"verify_{v['attr']}", getattr(res, f"verify_{v['attr']}") + 1)
        if last.get("location") is not None:
            res.loc_correct = float(last["location"] == ev.location)
            res.loc_err_mi = zones.distance(last["location"], ev.location)
        if last.get("end_time") is not None:
            res.time_err_min = abs((last["end_time"] - ev.end_time).total_seconds()) / 60.0
        if last.get("magnitude") is not None:
            res.mag_rel_err = abs(last["magnitude"] - ev.magnitude) / ev.magnitude
        return res


# ---------------------------------------------------------------- drivers
def default_scenario(magnitude: int = 15000, date: str = "2026-03-10") -> Scenario:
    """The diagram's example: a Tuesday evening event at MSG ending 7:30 pm, window 6-9 pm.
    Magnitude defaults to a sold-out MSG show; pass 1500 for the small concert in the diagram."""
    ev = Event("msg-show", "concert", 186, pd.Timestamp(f"{date} 19:30"), magnitude)
    return Scenario(f"msg-{magnitude}", pd.Timestamp(f"{date} 18:00"), pd.Timestamp(f"{date} 21:00"), ev)


class Runner:
    def __init__(self, cfg: Optional[SystemConfig] = None, month: str = "2026-03"):
        self.cfg = cfg or SystemConfig()
        self.month = month
        self.sh = Shared(self.cfg, month)
        self._oracle: Dict[Tuple[str, int], float] = {}

    def oracle_cost(self, scenario: Scenario, seed: int) -> float:
        key = (scenario.name, seed)
        if key not in self._oracle:
            self._oracle[key] = System(self.sh, scenario, "none", None, seed, self.cfg, oracle=True).run().true_cost
        return self._oracle[key]

    def run(self, scenario: Scenario, error_spec: Optional[ErrorSpec], policy: str, seed: int = 0) -> ScenarioResult:
        if policy == "oracle":
            res = System(self.sh, scenario, "none", None, seed, self.cfg, oracle=True).run()
        else:
            res = System(self.sh, scenario, policy, error_spec, seed, self.cfg).run()
        res.oracle_cost = self.oracle_cost(scenario, seed)
        return res

    def grid(self, scenario: Scenario, attrs, sizes, conditions, policies, seeds, out_csv: Optional[str] = None,
             verbose: bool = True, workers: int = 1) -> pd.DataFrame:
        cells = list(itertools.product(attrs, sizes, conditions))
        jobs = [(scenario, ErrorSpec(a, s, c), pol, seed) for (a, s, c), pol, seed in itertools.product(cells, policies, seeds)]
        oracle = {seed: self.oracle_cost(scenario, seed) for seed in seeds}      # once, in the main process
        rows, total = [], len(jobs)
        if workers > 1:
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers, initializer=_worker_init, initargs=(self.cfg, self.month)) as pool:
                it = pool.imap(_worker_run, [(sc, spec, pol, seed, oracle[seed]) for sc, spec, pol, seed in jobs])
                for n, row in enumerate(it, 1):
                    rows.append(row)
                    if verbose:
                        print(f"[{n:3d}/{total}] {row['error']:32s} {row['policy']:15s} seed {row['seed']}: regret ${row['regret']:8,.0f}")
        else:
            for n, (sc, spec, pol, seed) in enumerate(jobs, 1):
                res = self.run(sc, spec, pol, seed)
                rows.append(res.row())
                if verbose:
                    print(f"[{n:3d}/{total}] {res.error:32s} {pol:15s} seed {seed}: cost ${res.true_cost:9,.0f} "
                          f"regret ${res.regret:8,.0f} verify {res.n_verify:2d} loc_ok {res.loc_correct:.0f} ({res.runtime_s:.1f}s)")
        df = pd.DataFrame(rows)
        if out_csv:
            RESULTS.mkdir(exist_ok=True)
            df.to_csv(RESULTS / out_csv, index=False)
            self.write_config(RESULTS / out_csv, scenario, dict(attrs=list(attrs), sizes=list(sizes), conditions=list(conditions),
                                                                policies=list(policies), seeds=list(seeds), workers=workers))
            if verbose:
                print("written", RESULTS / out_csv, "and", Path(out_csv).stem + ".config.json")
        return df

    def write_config(self, csv_path, scenario: Scenario, grid: dict) -> None:
        """Record everything that produced a results CSV next to it (for the paper and for reruns)."""
        conf = {"written": pd.Timestamp.now().isoformat(), "grid": grid,
                "scenario": {"name": scenario.name, "start": scenario.start.isoformat(), "end": scenario.end.isoformat(),
                             "month": scenario.month, "fleet_scale": scenario.fleet_scale,
                             "true_event": {**scenario.true_event.__dict__, "end_time": scenario.true_event.end_time.isoformat()}},
                "config": asdict(self.cfg), "cost_model": {"cost_per_minute": self.sh.cm.cost_per_minute, "idle_penalty": self.sh.cm.idle_penalty,
                                                         "max_move_minutes": self.sh.cm.max_move_minutes},
                "demand_model": {"taxi_share": self.sh.dm.taxi_share, "kernel": self.sh.dm.kernel.tolist(), "spread": self.sh.dm.spread},
                "extractor": "claim cache " + self.cfg.claims_cache if self.cfg.claims_cache else "regex (MockExtractor)",
                "report_text": "paraphrase bank " + self.cfg.bank if self.cfg.bank else "templates"}
        if self.cfg.claims_cache:
            meta = Path(self.cfg.claims_cache).with_suffix(".meta.json")
            if meta.exists():
                conf["extractor_meta"] = json.loads(meta.read_text())
        Path(str(csv_path).rsplit(".", 1)[0] + ".config.json").write_text(json.dumps(conf, indent=1, default=str))


_WORKER: Dict[str, object] = {}


def _worker_init(cfg: SystemConfig, month: str):
    _WORKER["sh"] = Shared(cfg, month); _WORKER["cfg"] = cfg


def _worker_run(job):
    scenario, spec, pol, seed, oracle_cost = job
    res = System(_WORKER["sh"], scenario, pol, spec, seed, _WORKER["cfg"]).run()
    res.oracle_cost = oracle_cost
    return res.row()


def summarize(df: pd.DataFrame) -> str:
    df = df.copy()
    df[["attr", "size", "condition"]] = df["error"].str.split("/", expand=True)
    out = ["mean regret vs oracle ($) by policy x stream condition:",
           df.pivot_table(index="policy", columns="condition", values="regret", aggfunc="mean").round(0).to_string(),
           "", "mean regret vs oracle ($) by policy x corrupted attribute:",
           df.pivot_table(index="policy", columns="attr", values="regret", aggfunc="mean").round(0).to_string(),
           "", "verifications used and final location accuracy by policy:",
           df.groupby("policy")[["n_verify", "loc_correct", "time_err_min", "mag_rel_err", "demand_mae"]].mean().round(2).to_string()]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="location x medium x 4 conditions x 4 policies x 1 seed")
    ap.add_argument("--full", action="store_true", help="3 attrs x 3 sizes x 4 conditions x 4 policies")
    ap.add_argument("--attrs", nargs="+", default=None); ap.add_argument("--sizes", nargs="+", default=None)
    ap.add_argument("--conditions", nargs="+", default=None); ap.add_argument("--policies", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--magnitude", type=int, default=15000)
    ap.add_argument("--budget", type=int, default=None, help="total verifications per scenario (default unlimited, 1 per step)")
    ap.add_argument("--claims-cache", default=None, help="claim cache JSON from llm_pipeline.py extract (LLM-read messages)")
    ap.add_argument("--bank", default=None, help="paraphrase bank JSON from llm_pipeline.py paraphrase (LLM-written messages)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (one scenario run each)")
    ap.add_argument("--cost-per-minute", type=float, default=None, help="repositioning $ per taxi-minute (default 0.50)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    attrs = args.attrs or (list(ATTRS) if args.full else ["location"])
    sizes = args.sizes or (["small", "medium", "large"] if args.full else ["medium"])
    conds = args.conditions or list(CONDITIONS)
    pols = args.policies or list(POLICIES)
    cfg = SystemConfig(); cfg.ctrl.budget_total = args.budget
    cfg.claims_cache = args.claims_cache or ""; cfg.bank = args.bank or ""
    if args.cost_per_minute is not None:
        cfg.cost["cost_per_minute"] = args.cost_per_minute
    runner = Runner(cfg)
    sc = default_scenario(args.magnitude)
    print(f"scenario {sc.name}: {sc.true_event.describe(runner.sh.zones)}; window {sc.start:%a %H:%M}-{sc.end:%H:%M}, {sc.n_steps} steps")
    print(f"oracle cost (seed 0): ${runner.oracle_cost(sc, 0):,.0f}")
    df = runner.grid(sc, attrs, sizes, conds, pols, list(range(args.seeds)),
                     out_csv=args.out or ("grid_quick.csv" if args.quick else "grid.csv"), workers=args.workers)
    if "n_fallback" in df and df["n_fallback"].sum() > 0:
        print(f"note: {int(df['n_fallback'].sum())} messages were not in the claim cache and were read by the regex extractor")
    print("\n" + summarize(df))


if __name__ == "__main__":
    main()
