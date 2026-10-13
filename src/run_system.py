"""
End-to-end demo of the connected system on ONE scenario.

    python -I src/run_system.py                       # MSG show, location error, contradictory stream
    python -I src/run_system.py --attr end_time --condition stale --policy confidence
    python -I src/run_system.py --magnitude 1500      # the small concert from the diagram

Prints, for the chosen policy, what the controller saw and did at every 15-minute step,
then compares all four verification policies and the oracle on the same scenario.
Component wiring lives in experiment_harness.System.run; this file only displays it.
"""
from __future__ import annotations

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # allow `python -I`
import argparse

from contracts import ATTRS, fmt_time
from event_stream_generator import ErrorSpec
from experiment_harness import Runner, default_scenario
from fleet_controller import POLICIES


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr", default="location", choices=ATTRS)
    ap.add_argument("--size", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--condition", default="contradictory", choices=["single", "duplicated", "stale", "contradictory"])
    ap.add_argument("--policy", default="decision_aware", choices=POLICIES)
    ap.add_argument("--magnitude", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="total verifications per scenario (default: 1 per step)")
    args = ap.parse_args(argv)

    from experiment_harness import SystemConfig
    cfg = SystemConfig(); cfg.ctrl.budget_total = args.budget
    runner = Runner(cfg); zones = runner.sh.zones
    sc = default_scenario(args.magnitude); ev = sc.true_event
    spec = ErrorSpec(args.attr, args.size, args.condition)
    print(f"TRUE EVENT : {ev.describe(zones)}")
    print(f"ERROR      : {spec}   POLICY: {args.policy}   window {sc.start:%a %Y-%m-%d %H:%M}-{sc.end:%H:%M}\n")

    res = runner.run(sc, spec, args.policy, args.seed)
    print(f"{'step':>4} {'time':>5} {'P(ex)':>5} {'location (MAP)':22s} {'end':>8} {'mag':>6} "
          f"{'R_loc':>7} {'R_end':>7} {'R_mag':>7} {'verify':9s} {'pred$':>7} {'real$':>7} {'unmet':>5}")
    for l in res.logs:
        bm = l.belief_map; s = l.sensitivities
        loc = zones.label(bm["location"]) if bm.get("location") is not None else "-"
        end = fmt_time(bm["end_time"]) if bm.get("end_time") is not None else "-"
        mag = f"{bm['magnitude']:,}" if bm.get("magnitude") is not None else "-"
        print(f"{l.step:4d} {l.time:%H:%M} {l.exists:5.2f} {loc[:22]:22s} {end:>8} {mag:>6} "
              f"{s['location']['R']:7,.0f} {s['end_time']['R']:7,.0f} {s['magnitude']['R']:7,.0f} "
              f"{','.join(a[:3] for a in l.verify_requests) or '-':9s} {l.predicted_cost:7,.0f} {l.realized_cost:7,.0f} {l.unmet:5d}")
    print(f"\n{res.n_reports} reports ({res.n_corrupt} corrupt), {res.n_verify} verifications; "
          f"true cost ${res.true_cost:,.0f}, oracle ${res.oracle_cost:,.0f}, regret ${res.regret:,.0f}\n")

    print(f"{'policy':15s} {'true cost':>10} {'regret':>8} {'verify':>6} {'loc ok':>6} {'time err':>8} {'mag err':>7} {'demand MAE':>10}")
    for pol in list(POLICIES) + ["oracle"]:
        r = runner.run(sc, spec, pol, args.seed)
        print(f"{pol:15s} {r.true_cost:10,.0f} {r.regret:8,.0f} {r.n_verify:6d} {r.loc_correct:6.0f} "
              f"{r.time_err_min:8.0f} {r.mag_rel_err:7.2f} {r.demand_mae:10.2f}")


if __name__ == "__main__":
    main()
