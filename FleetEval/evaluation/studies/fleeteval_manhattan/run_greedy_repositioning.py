"""Run the solver-free 63-TLC-zone repositioning experiment (or repeat).

Simulate 07:00-10:00, allowing 07:00-08:00 for warm-up. The comparison in
evaluation/scripts/audit_greedy_repositioning.py scores requests from 08:00.
FleetPy's standard_eval.csv still describes the complete simulation window.
"""
import argparse
import csv
from pathlib import Path
import re
import sys
import tempfile

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--forecaster", choices=["myopic", "DummyZoneForecast", "GaussianNoiseForecast", "XGBoostDemandForecast"], default="myopic")
    parser.add_argument("--noise-mean", type=float)
    parser.add_argument("--noise-std", type=float)
    parser.add_argument("--noise-mode", choices=["relative", "absolute"])
    parser.add_argument("--forecast-seed", type=int)
    parser.add_argument("--forecast-quantile", choices=["lower", "median", "upper"],
                        help="XGBoostDemandForecast only")
    parser.add_argument("--forecast-scale", type=float, help="XGBoostDemandForecast only")
    parser.add_argument("--model-path", help="XGBoostDemandForecast only: trained model directory")
    parser.add_argument("--events-path", help="XGBoostDemandForecast only: event CSV")
    parser.add_argument("--repositioning", choices=["greedy", "event_aware"], default="greedy",
                        help="event_aware: EventAwareRepositioning (requires --forecaster XGBoostDemandForecast)")
    parser.add_argument("--event-scenario", help="event_aware only: event scenario JSON")
    parser.add_argument("--event-policy", choices=["none", "generic", "confidence", "decision_aware"],
                        help="event_aware only: verification policy")
    parser.add_argument("--scenario-name", help="Save a fresh run under this name; existing results remain protected")
    parser.add_argument("--warmup-seconds", type=int, default=3600,
                        help="Exclude this duration from primary request metrics (default: 3600)")
    args = parser.parse_args()
    if args.warmup_seconds < 0:
        parser.error("--warmup-seconds must be nonnegative")
    if args.scenario_name and not re.fullmatch(r"[A-Za-z0-9_-]+", args.scenario_name):
        parser.error("--scenario-name must contain only letters, digits, underscores or hyphens")
    overrides = {key: value for key, value in {
        "op_forecast_noise_mean": args.noise_mean, "op_forecast_noise_std": args.noise_std,
        "op_forecast_noise_mode": args.noise_mode, "op_forecast_seed": args.forecast_seed,
    }.items() if value is not None}
    noise_keys = {"op_forecast_noise_mean", "op_forecast_noise_std", "op_forecast_noise_mode"}
    if set(overrides) & noise_keys and args.forecaster != "GaussianNoiseForecast":
        parser.error("Noise overrides require --forecaster GaussianNoiseForecast")
    xgb_overrides = {key: value for key, value in {
        "op_forecast_quantile": args.forecast_quantile, "op_forecast_scale": args.forecast_scale,
        "op_forecast_model_path": args.model_path and str(Path(args.model_path).resolve()),
        "op_forecast_events_path": args.events_path and str(Path(args.events_path).resolve()),
    }.items() if value is not None}
    if xgb_overrides and args.forecaster != "XGBoostDemandForecast":
        parser.error("--forecast-quantile/--forecast-scale/--model-path/--events-path require --forecaster XGBoostDemandForecast")
    overrides.update(xgb_overrides)
    if args.repositioning == "event_aware" and args.forecaster != "XGBoostDemandForecast":
        parser.error("--repositioning event_aware requires --forecaster XGBoostDemandForecast")
    event_overrides = {key: value for key, value in {
        "op_event_scenario_path": args.event_scenario and str(Path(args.event_scenario).resolve()),
        "op_event_policy": args.event_policy}.items() if value is not None}
    if event_overrides and args.repositioning != "event_aware":
        parser.error("--event-scenario/--event-policy require --repositioning event_aware")
    overrides.update(event_overrides)
    if overrides and not args.scenario_name:
        parser.error("Forecast overrides require a fresh --scenario-name")
    required = [ROOT / "FleetPy/data/networks/Manhattan_2019_corrected",
                ROOT / "FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv",
                ROOT / "FleetPy/data/zones/Manhattan_Taxi_Zones_repositioning"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        parser.error("Missing Manhattan benchmark data; install the verified Zenodo archive into FleetPy/data "
                     "and run evaluation/scripts/prepare_manhattan_tlc_repositioning.py. Missing: " + ", ".join(missing))
    from run_scenarios import run_scenarios
    scenarios = STUDY / "scenarios"
    stem = {"myopic": "repo_greedy_tlc_15min", "DummyZoneForecast": "repo_greedy_dummy_tlc_15min",
            "GaussianNoiseForecast": "repo_greedy_gaussian_tlc_15min",
            "XGBoostDemandForecast": "repo_greedy_xgboost_tlc_15min"}[args.forecaster]
    if args.repositioning == "event_aware":
        stem = "repo_event_xgboost_tlc_15min"
    scenario_file = scenarios / (stem + ("_repeat.csv" if args.repeat else ".csv"))
    with tempfile.TemporaryDirectory(prefix="fleeteval-greedy-") as directory:
        if args.scenario_name:
            with scenario_file.open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, list(reader)
            for row in rows:
                row["scenario_name"] = args.scenario_name
                row.update(overrides)
            fields = list(dict.fromkeys([*fields, *overrides]))
            scenario_file = Path(directory) / "scenario.csv"
            with scenario_file.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        with scenario_file.open(newline="") as stream:
            scenario_names = [row["scenario_name"] for row in csv.DictReader(stream)]
        run_scenarios(str(scenarios / ("constant_config_" + stem + ".yaml")),
                      str(scenario_file), n_parallel_sim=1, n_cpu_per_sim=1,
                      evaluate=1, log_level="info", keep_old=True)
    from comparison import print_run_comparison
    for name in scenario_names:
        print_run_comparison(STUDY / "results" / name,
                             STUDY / "results/manhattan_basic_seed0", args.warmup_seconds)


if __name__ == "__main__":
    main()
