"""Audit dummy inference causality and deterministic integration with greedy repo."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "evaluation/studies/fleeteval_manhattan/results"
RUN = RESULTS / "manhattan_repo_greedy_dummy_tlc_15min_seed0"


def main():
    forecast = pd.read_csv(RUN / "dummy_forecast.csv")
    users = pd.read_csv(RUN / "1_user-stats.csv")
    vehicles = pd.read_csv(RUN / "2-0_op-stats.csv")
    decisions = pd.read_csv(RUN / "4-0_greedy_decisions.csv")
    config = json.loads((RUN / "00_config.json").read_text())["scenario_parameters"]
    times = list(range(25200, 36000, 900))
    history_matches = True
    for time, group in forecast.groupby("as_of"):
        observed = users[users.rq_time.between(time - 900, time)]
        history_matches &= bool(group.observations.eq(len(observed)).all())
        history_matches &= abs(group.departures.sum() - len(observed)) < 1e-8
    names = ["dummy_forecast.csv", "4-0_greedy_decisions.csv", "4-0_greedy_moves.csv",
             "1_user-stats.csv", "2-0_op-stats.csv", "final_state.csv", "standard_eval.csv"]
    repeat = {name: (RUN / name).read_bytes() == (RUN.with_name(RUN.name + "_repeat") / name).read_bytes()
              for name in names}
    myopic = RESULTS / "manhattan_repo_greedy_tlc_15min_seed0"
    parity = {name: (RUN / name).read_bytes() == (myopic / name).read_bytes()
              for name in names if name != "dummy_forecast.csv"}
    checks = dict(
        correct_forecaster=config["op_fc_type"] == "DummyZoneForecast",
        all_decision_times=sorted(forecast.as_of.unique()) == times,
        exactly_63_zones_per_inference=forecast.groupby("as_of").size().eq(63).all(),
        unique_zone_forecasts=not forecast.duplicated(["as_of", "zone_id"]).any(),
        correct_history_counts=history_matches,
        conservative_od_totals=all(abs(g.departures.sum() - g.destinations.sum()) < 1e-8
                                   for _, g in forecast.groupby("as_of")),
        nonnegative_predictions=forecast[["departures", "destinations"]].ge(0).all().all(),
        greedy_received_forecasts=all(abs(g.departures.sum() - decisions.set_index("sim_time").loc[t, "forecast_requests"]) < 1e-8
                                      for t, g in forecast.groupby("as_of")),
        empty_repositioning=vehicles.loc[vehicles.status.eq("reposition"), "occupancy"].eq(0).all(),
        deterministic_repeat=all(repeat.values()),
        expected_parity_with_myopic=all(parity.values()),
    )
    report = dict(checks={k: bool(v) for k, v in checks.items()}, repeat=repeat, myopic_parity=parity,
                  model="Dummy OD persistence; not trained ML", inference_count=int(forecast.as_of.nunique()),
                  completed=int(users.dropoff_time.notna().sum()), requests=len(users),
                  scope="Validates adapter behavior; does not establish predictive accuracy")
    (ROOT / "evaluation/reports/manhattan_dummy_forecast_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("Dummy forecast validation failed")


if __name__ == "__main__":
    main()
