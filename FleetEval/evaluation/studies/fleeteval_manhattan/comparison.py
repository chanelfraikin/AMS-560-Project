"""Shared terminal and JSON comparison for completed or previously saved runs.

Request metrics select cohorts by request timestamp and include eventual trip
completion after the cutoff. Vehicle activity includes warm-up and final drain.
"""
import json
from pathlib import Path
import pandas as pd


REQUEST_ROWS = [
    ("requests", "Requests", "count"),
    ("completed", "Completed (including drain)", "count"),
    ("completion_percent", "Completion rate", "%"),
    ("rejected", "Explicitly rejected", "count"),
    ("other_unfinished", "Other unfinished", "count"),
    ("mean_wait_seconds", "Mean pickup wait", "s"),
    ("median_wait_seconds", "Median pickup wait", "s"),
    ("p95_wait_seconds", "95th percentile pickup wait", "s"),
    ("mean_ride_seconds", "Mean onboard time", "s"),
]
ACTIVITY_ROWS = [
    ("vehicle_km", "Total vehicle distance", "km"),
    ("empty_km", "Empty vehicle distance", "km"),
    ("reposition_km", "Repositioning distance", "km"),
    ("reposition_legs", "Executed repositioning legs", "count"),
    ("reposition_dispatches", "Repositioning dispatches", "count"),
]


def request_metrics(users, start, end):
    cohort = users[(users.rq_time >= start) & (users.rq_time < end)]
    completed = cohort[cohort.dropoff_time.notna()]
    rejected = (cohort.offers.fillna("").astype(str).str.contains("rejection_reason", regex=False)
                & cohort.operator_id.isna())
    wait = completed.pickup_time - completed.rq_time
    ride = completed.dropoff_time - completed.pickup_time
    return dict(requests=len(cohort), completed=len(completed),
                completion_percent=100 * len(completed) / len(cohort) if len(cohort) else None,
                rejected=int(rejected.sum()),
                other_unfinished=int((cohort.dropoff_time.isna() & ~rejected).sum()),
                mean_wait_seconds=float(wait.mean()) if len(completed) else None,
                median_wait_seconds=float(wait.median()) if len(completed) else None,
                p95_wait_seconds=float(wait.quantile(.95)) if len(completed) else None,
                mean_ride_seconds=float(ride.mean()) if len(completed) else None)


def load_run(path):
    path = Path(path)
    config = json.loads((path / "00_config.json").read_text())["scenario_parameters"]
    users = pd.read_csv(path / "1_user-stats.csv")
    # Aggregate operators rather than assuming operator zero only.
    stats = sorted(path.glob("2-*_op-stats.csv"))
    if not stats:
        raise FileNotFoundError(f"No vehicle statistics in {path}")
    vehicles = pd.concat([pd.read_csv(file) for file in stats], ignore_index=True)
    repo = vehicles.status.eq("reposition")
    move_files = sorted([*path.glob("4-*_greedy_moves.csv"), *path.glob("4-*_event_moves.csv")])
    activity = dict(vehicle_km=float(vehicles.driven_distance.sum() / 1000),
                    empty_km=float(vehicles.loc[vehicles.occupancy.eq(0), "driven_distance"].sum() / 1000),
                    reposition_km=float(vehicles.loc[repo, "driven_distance"].sum() / 1000),
                    reposition_legs=int(repo.sum()),
                    # Other policies need not provide a dispatch log. A nonzero
                    # repositioning leg count alone cannot determine dispatches.
                    reposition_dispatches=sum(len(pd.read_csv(file)) for file in move_files)
                    if move_files else (0 if not repo.any() else None))
    return config, users, activity


def _clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"


def _cell(value, unit, delta=False):
    if value is None or pd.isna(value):
        return "n/a"
    sign = "+" if delta else ""
    if unit == "count":
        return format(int(value), sign + ",d")
    suffix = " pp" if delta and unit == "%" else ("%" if unit == "%" else " " + unit)
    return format(value, sign + ".2f") + suffix


def _table(title, current, baseline, rows):
    print(f"\n{title}")
    print(f"{'Metric':32} {'Baseline':>14} {'This run':>14} {'Change':>14}")
    print("-" * 78)
    for key, label, unit in rows:
        old = baseline.get(key) if baseline else None
        new = current[key]
        change = new - old if new is not None and old is not None else None
        print(f"{label:32} {_cell(old, unit):>14} {_cell(new, unit):>14} {_cell(change, unit, True):>14}")


def print_run_comparison(run_path, baseline_path, warmup_seconds=3600):
    """Print metrics and persist comparison.json without altering raw results."""
    if warmup_seconds < 0:
        raise ValueError("Warm-up duration must be nonnegative")
    run_path, baseline_path = Path(run_path), Path(baseline_path)
    try:
        config, users, activity = load_run(run_path)
    except FileNotFoundError as error:
        print(f"\nSummary unavailable for {run_path.name}: {error}")
        return None
    baseline_config, baseline_users, baseline_activity = None, None, None
    notes = []
    try:
        baseline_config, baseline_users, baseline_activity = load_run(baseline_path)
    except FileNotFoundError:
        notes.append(f"Baseline results unavailable at {baseline_path}; baseline columns show n/a.")
    start, end = config["start_time"], config["end_time"]
    score_start = min(start + warmup_seconds, end)
    windows = [("post_warmup", score_start, end), ("whole_window", start, end)]
    report = dict(scenario=run_path.name, baseline=baseline_path.name,
                  warmup_seconds=warmup_seconds, request_metrics={},
                  activity=dict(current=activity, baseline=baseline_activity), notes=notes)
    print(f"\nRun comparison: {run_path.name}")
    print(f"Baseline: {baseline_path.name} (original assignment baseline; no repositioning)")
    print("Changes = this run minus baseline; completion-rate changes are percentage points.")
    if baseline_config:
        keys = ["start_time", "end_time", "network_name", "nw_dynamic_f", "demand_name", "rq_file",
                "random_seed", "time_step", "op_fleet_composition"]
        different = [key for key in keys if config.get(key) != baseline_config.get(key)]
        if different:
            notes.append("Comparison inputs differ: " + ", ".join(different) + ".")
    for name, begin, finish in windows:
        current = request_metrics(users, begin, finish)
        baseline = request_metrics(baseline_users, begin, finish) if baseline_users is not None else None
        report["request_metrics"][name] = dict(start=begin, end_exclusive=finish,
                                               current=current, baseline=baseline)
        if baseline_users is not None:
            ids = lambda frame: set(frame.loc[(frame.rq_time >= begin) & (frame.rq_time < finish), "request_id"])
            if ids(users) != ids(baseline_users):
                notes.append(f"Request IDs differ for {name}; outcomes are not on identical request cohorts.")
        label = "Post-warm-up request outcomes" if name == "post_warmup" else "Whole-window request outcomes"
        _table(f"{label}: {_clock(begin)}-{_clock(finish)} [end exclusive]", current, baseline, REQUEST_ROWS)
    print("Completed trips include final drain. Wait/onboard metrics use completed requests only.")
    _table("Vehicle activity: whole simulation, including warm-up and drain", activity, baseline_activity, ACTIVITY_ROWS)
    for note in notes:
        print("Note: " + note)
    output = run_path / "comparison.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"\nSaved comparison: {output}")
    return report
