"""Reconstruct oracle truth and seeded predictions; check reproducible execution."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel


def main():
    results = ROOT / "evaluation/studies/fleeteval_manhattan/results"
    run = results / "manhattan_repo_greedy_gaussian_tlc_15min_seed0"
    repeat = run.with_name(run.name + "_repeat")
    forecast = pd.read_csv(run / "gaussian_forecast.csv")
    decisions = pd.read_csv(run / "4-0_greedy_decisions.csv").set_index("sim_time")
    users = pd.read_csv(run / "1_user-stats.csv")
    vehicles = pd.read_csv(run / "2-0_op-stats.csv")
    config = json.loads((run / "00_config.json").read_text())["scenario_parameters"]
    zone_nodes = pd.read_csv(ROOT / "FleetPy/data/zones/Manhattan_Taxi_Zones_repositioning/Manhattan_2019_corrected/node_zone_info.csv")
    node_zones = zone_nodes.set_index("node_index").zone_id.to_dict()
    ids = tuple(sorted(zone_nodes.zone_id.unique().tolist()))
    index = {z: i for i, z in enumerate(ids)}
    source = pd.read_csv(ROOT / "FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv")
    source = source[source.rq_time.between(25200, 35999) & source.start.ne(source.end)].copy()
    source["rq_time"] = source.rq_time // 30 * 30
    model = GaussianNoiseModel(config["op_forecast_noise_mean"], config["op_forecast_noise_std"],
                               config["op_forecast_seed"], config["op_forecast_noise_mode"])
    truth_matches, predictions_match, zero_noise_exact = True, True, True
    for (now, start, end), rows in forecast.groupby(["as_of", "t0", "t1"]):
        actual = np.zeros((len(ids), len(ids)))
        for request in source[(source.rq_time >= start) & (source.rq_time < end)].itertuples():
            actual[index[node_zones[request.start]], index[node_zones[request.end]]] += 1
        rows = rows.set_index("zone_id").loc[list(ids)]
        truth_matches &= np.allclose(rows.actual_departures, actual.sum(axis=1))
        truth_matches &= np.allclose(rows.actual_destinations, actual.sum(axis=0))
        key = (float(now), float(start), float(end), ids)
        predicted = model.predict(actual, key=key) * config["op_forecast_scale"]
        predictions_match &= np.allclose(rows.departures, predicted.sum(axis=1))
        predictions_match &= np.allclose(rows.destinations, predicted.sum(axis=0))
        zero_noise_exact &= np.array_equal(GaussianNoiseModel(std=0).predict(actual, key=key), actual)
    files = ["gaussian_forecast.csv", "4-0_greedy_decisions.csv", "4-0_greedy_moves.csv",
             "1_user-stats.csv", "2-0_op-stats.csv", "final_state.csv", "standard_eval.csv"]
    repeat_matches = {name: (run / name).read_bytes() == (repeat / name).read_bytes() for name in files}
    checks = dict(truth_matches_loaded_demand=truth_matches, predictions_match_seeded_model=predictions_match,
                  zero_noise_recovers_truth=zero_noise_exact,
                  exact_15minute_calls=sorted(forecast.as_of.unique()) == list(range(25200, 36000, 900)),
                  exactly_63_rows_per_call=forecast.groupby("as_of").size().eq(63).all(),
                  no_duplicate_inference_rows=not forecast.duplicated(["as_of", "t0", "t1", "zone_id"]).any(),
                  finite_nonnegative=np.isfinite(forecast.departures).all() and forecast.departures.ge(0).all(),
                  greedy_consumed_forecast=all(abs(g.departures.sum() - decisions.loc[t, "forecast_requests"]) < 1e-8
                                               for t, g in forecast.groupby("as_of")),
                  all_requests_present=set(users.request_id) == set(source.request_id) and len(users) == len(source),
                  capacity_valid=vehicles.occupancy.between(0, 4).all(),
                  empty_repositioning=vehicles.loc[vehicles.status.eq("reposition"), "occupancy"].eq(0).all(),
                  no_unresolved_assignments=not (users.operator_id.notna() & users.dropoff_time.isna()).any(),
                  deterministic_repeat=all(repeat_matches.values()))
    report = dict(checks={k: bool(v) for k, v in checks.items()}, repeat=repeat_matches,
                  noise=dict(mean=model.mean, std=model.std, mode=model.mode, seed=model.seed),
                  requests=len(users), completed=int(users.dropoff_time.notna().sum()),
                  warning="Oracle future-demand experiment, not an operational forecasting accuracy claim")
    (ROOT / "evaluation/reports/manhattan_gaussian_forecast_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("Gaussian forecast validation failed")


if __name__ == "__main__":
    main()
