"""Validate the Manhattan greedy run and repeat; report baseline comparison.

Run after run_greedy_repositioning.py and its --repeat variant. Both simulations
start at 07:00, but the primary comparison scores requests arriving in
[08:00, 10:00). Their eventual completions, including after 10:00, count.
Whole-window metrics remain available separately for continuity.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "evaluation/studies/fleeteval_manhattan/results"
RUN = RESULTS / "manhattan_repo_greedy_tlc_15min_seed0"
SIMULATION_START = 25200
WARMUP_END = 28800
REQUEST_END = 36000


def summarize_requests(users, start_time, end_time):
    """Select by request time, never by pickup or completion time."""
    users = users[(users.rq_time >= start_time) & (users.rq_time < end_time)]
    completed = users[users.dropoff_time.notna()]
    return dict(requests=len(users), completed=len(completed),
                completion_percent=round(100 * len(completed) / len(users), 2) if len(users) else None,
                mean_wait_seconds=round(float((completed.pickup_time - completed.rq_time).mean()), 2)
                if len(completed) else None)


def metrics(path, start_time=WARMUP_END, end_time=REQUEST_END):
    return summarize_requests(pd.read_csv(path / "1_user-stats.csv"), start_time, end_time)


def main():
    decisions = pd.read_csv(RUN / "4-0_greedy_decisions.csv")
    moves = pd.read_csv(RUN / "4-0_greedy_moves.csv")
    vehicles = pd.read_csv(RUN / "2-0_op-stats.csv")
    users = pd.read_csv(RUN / "1_user-stats.csv")
    config = json.loads((RUN / "00_config.json").read_text())["scenario_parameters"]
    baseline_path = RESULTS / "manhattan_basic_seed0"
    baseline_config = json.loads((baseline_path / "00_config.json").read_text())["scenario_parameters"]
    baseline_users = pd.read_csv(baseline_path / "1_user-stats.csv")
    source = pd.read_csv(ROOT / "FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv")
    source = source[source.rq_time.between(25200, 35999) & source.start.ne(source.end)]
    mapping = pd.read_csv(ROOT / "evaluation/reports/manhattan_tlc_zone_tt/centroids_and_tlc_ids.csv")
    expected_nodes = mapping.set_index("zone_id").node_index
    repeat_files = ["1_user-stats.csv", "2-0_op-stats.csv", "final_state.csv", "standard_eval.csv",
                    "4-0_greedy_decisions.csv", "4-0_greedy_moves.csv"]
    repeat = {name: (RUN / name).read_bytes() == (RUN.with_name(RUN.name + "_repeat") / name).read_bytes()
              for name in repeat_files}
    completed = users.dropoff_time.notna()
    overlap = sum(int((g.sort_values(["start_time", "end_time"]).start_time.to_numpy()[1:] <
                      g.sort_values(["start_time", "end_time"]).end_time.to_numpy()[:-1] - 1e-5).sum())
                  for _, g in vehicles.groupby("vehicle_id"))
    repo = vehicles[vehicles.status.eq("reposition")]
    checks = dict(
        matching_simulation_windows=all(c["start_time"] == SIMULATION_START and c["end_time"] == REQUEST_END
                                        for c in (config, baseline_config)),
        matching_post_warmup_requests=set(users.loc[users.rq_time.between(WARMUP_END, REQUEST_END, inclusive="left"), "request_id"])
            == set(baseline_users.loc[baseline_users.rq_time.between(WARMUP_END, REQUEST_END, inclusive="left"), "request_id"]),
        exact_15minute_decisions=decisions.sim_time.tolist() == list(range(25200, 36000, 900)),
        movement_step_30seconds=config["time_step"] == 30,
        unique_dispatch_per_vehicle_and_decision=not moves.duplicated(["sim_time", "vehicle_id"]).any(),
        moves_at_decision_times=moves.sim_time.isin(decisions.sim_time).all(),
        dispatch_count_matches_log=len(moves) == decisions.assigned_moves.sum(),
        moves_within_horizon=moves.travel_time.between(0, 900).all(),
        target_nodes_match_zones=moves.destination_node.eq(moves.destination_zone.map(expected_nodes)).all(),
        stops_unlocked=not moves.locked.any(),
        actual_repositioning_executed=len(repo) > 0,
        repositioning_has_no_passengers=repo.occupancy.eq(0).all(),
        requests_match=not users.request_id.duplicated().any() and set(users.request_id) == set(source.request_id),
        pickup_after_request=(users.loc[completed, "pickup_time"] >= users.loc[completed, "rq_time"]).all(),
        dropoff_after_pickup=(users.loc[completed, "dropoff_time"] >= users.loc[completed, "pickup_time"]).all(),
        capacity_valid=vehicles.occupancy.between(0, 4).all(),
        nonnegative_durations=(vehicles.end_time >= vehicles.start_time).all(),
        nonnegative_distance=(vehicles.driven_distance >= 0).all(),
        no_task_overlap=overlap == 0,
        no_unresolved_assignments=not (users.operator_id.notna() & users.dropoff_time.isna()).any(),
        deterministic_repeat=all(repeat.values()),
    )
    warnings = [line.split("-WARNING-", 1)[-1] for line in (RUN / "00_simulation.log").read_text().splitlines()
                if "-WARNING-" in line]
    report = dict(checks={key: bool(value) for key, value in checks.items()}, repeat_files=repeat,
                  evaluation=dict(simulation_start=SIMULATION_START, warmup_end=WARMUP_END,
                                  warmup_seconds=WARMUP_END - SIMULATION_START,
                                  request_window_start=WARMUP_END, request_window_end_exclusive=REQUEST_END,
                                  cohort="Request arrival time; eventual completion including post-cutoff drain",
                                  primary_metrics="greedy and baseline exclude the warm-up hour"),
                  greedy=metrics(RUN), baseline=metrics(baseline_path),
                  whole_window=dict(greedy=metrics(RUN, SIMULATION_START),
                                    baseline=metrics(baseline_path, SIMULATION_START)),
                  dispatched_moves=len(moves), executed_reposition_legs=len(repo),
                  reposition_distance_meters=float(repo.driven_distance.sum()),
                  activity_metrics_window="Whole simulation including warm-up and drain; request outcomes above use their stated cohorts",
                  warnings=warnings,
                  limitation="Single seed, uncalibrated forecast-to-supply weight; not evidence of general policy superiority")
    output = ROOT / "evaluation/reports/manhattan_greedy_validation.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("Greedy repositioning validation failed")


if __name__ == "__main__":
    main()
