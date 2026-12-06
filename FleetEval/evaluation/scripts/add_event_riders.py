"""Add an event's extra riders to a FleetPy request file.

    python FleetEval/evaluation/scripts/add_event_riders.py \
        --event FleetEval/evaluation/studies/fleeteval_manhattan/scenarios/event_msg_0800.json \
        --event-scale 0.05 --out-suffix event_msg_0800

The true event (first entry of the event JSON: TLC zone, end time, attendance)
gets start = end - event_duration_h, as EventAwareRepositioning assumes. For
every clock hour the fitted event table (Demand_Predictor/saved_models/
event_uplift.json) gives extra real trips per hour; times --event-scale that is
the Poisson mean of added riders in that hour. Each rider:
  * request time uniform within the hour,
  * origin: a random network node of a FleetPy zone mapped to the event's TLC zone,
  * destination: the destination of a random base-file request that starts in
    the same zone (any base request if there are none).
Writes <base>_<suffix>.csv next to the base file (same columns, new request IDs
above the base file's maximum) and <base>_<suffix>_riders.csv listing only the
added riders. The base file is not changed. Same seed, same output.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.fleetctrl.forecast.xgboost_demand_model import XGBoostDemandModel, extra_trips  # noqa: E402

DEMAND = ROOT / "FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected"
ZONES = ROOT / "FleetPy/data/zones/Manhattan_Taxi_Zones_repositioning"


def event_from_json(path, date):
    spec = json.loads(Path(path).read_text())
    if len(spec.get("events", [])) != 1:
        raise ValueError("The event JSON must describe exactly one true event")
    e = spec["events"][0]
    end = pd.Timestamp(e["end_time"]) if len(str(e["end_time"])) > 5 else date + pd.Timedelta(str(e["end_time"]) + ":00")
    start = end - pd.Timedelta(hours=float(spec.get("event_duration_h", 2.0)))
    return int(e["location"]), start, float(e["magnitude"])


def expected_riders_per_hour(table, attendance, start, date, event_scale):
    """{hour index since midnight: Poisson mean of added riders}."""
    start_hour = start.floor("h")
    out = {}
    for offset in table["offsets"]:
        hour = start_hour + pd.Timedelta(hours=int(offset))
        mean = extra_trips(table, attendance, offset) * event_scale
        if mean > 0 and hour.normalize() == date:
            out[int((hour - date) / pd.Timedelta(hours=1))] = mean
    return out


def add_riders(base, nodes_by_zone, tlc_zone, crosswalk, per_hour, seed):
    rng = np.random.default_rng(seed)
    zones = [z for z, tlc in crosswalk.items() if tlc == tlc_zone]
    origins = np.concatenate([nodes_by_zone[z] for z in zones if z in nodes_by_zone]) if zones else np.array([])
    if origins.size == 0:
        raise ValueError(f"TLC zone {tlc_zone} has no nodes in the FleetPy zone system")
    from_zone = base[base.start.isin(origins)]
    pool = (from_zone if len(from_zone) else base).end.to_numpy()
    rows, next_id = [], int(base.request_id.max()) + 1
    for hour, mean in sorted(per_hour.items()):
        for _ in range(rng.poisson(mean)):
            rows.append(dict(request_id=next_id, rq_time=int(hour * 3600 + rng.integers(0, 3600)),
                             start=int(rng.choice(origins)), end=int(rng.choice(pool))))
            next_id += 1
    riders = pd.DataFrame(rows, columns=["request_id", "rq_time", "start", "end"])
    riders = riders[riders.start != riders.end]
    return riders


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--event", required=True, help="event scenario JSON (as for EventAwareRepositioning)")
    p.add_argument("--base", default="2018-11-12_sample_5_1.csv", help="request file in the Manhattan demand folder")
    p.add_argument("--date", default="2018-11-12", help="date of sim_time 0")
    p.add_argument("--event-scale", type=float, default=0.05,
                   help="fraction of the event's real extra trips to add (0.05 = same as a 5%% sample)")
    p.add_argument("--model", default=str(ROOT.parent / "Demand_Predictor/saved_models"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-suffix", required=True)
    args = p.parse_args(argv)
    if not np.isfinite(args.event_scale) or args.event_scale < 0:
        p.error("--event-scale must be finite and nonnegative")

    date = pd.Timestamp(args.date).normalize()
    tlc_zone, start, attendance = event_from_json(args.event, date)
    table = XGBoostDemandModel.load(args.model).uplift
    if table is None:
        p.error("The model folder has no event_uplift.json; run Demand_Predictor/fit_event_uplift.py")
    per_hour = expected_riders_per_hour(table, attendance, start, date, args.event_scale)

    base = pd.read_csv(DEMAND / args.base)
    node_zone = pd.read_csv(ZONES / "Manhattan_2019_corrected/node_zone_info.csv")
    nodes_by_zone = {z: g.node_index.to_numpy() for z, g in node_zone.groupby("zone_id")}
    info = pd.read_csv(ZONES / "general_information.csv")
    crosswalk = dict(zip(info.zone_id.astype(int), info.taxi_zone.astype(int)))
    riders = add_riders(base, nodes_by_zone, tlc_zone, crosswalk, per_hour, args.seed)

    stem = Path(args.base).stem
    out = DEMAND / f"{stem}_{args.out_suffix}.csv"
    combined = pd.concat([base, riders[base.columns]], ignore_index=True).sort_values(["rq_time", "request_id"])
    combined.to_csv(out, index=False)
    riders.to_csv(DEMAND / f"{stem}_{args.out_suffix}_riders.csv", index=False)
    print(f"Event at TLC zone {tlc_zone}, start {start}, attendance {attendance:,.0f}, event scale {args.event_scale}")
    print("Expected added riders by hour:", {f"{h:02d}:00": round(m, 2) for h, m in per_hour.items()})
    print(f"Added {len(riders)} riders -> {out.name} ({len(combined)} requests; base {len(base)})")
    return out


if __name__ == "__main__":
    main()
