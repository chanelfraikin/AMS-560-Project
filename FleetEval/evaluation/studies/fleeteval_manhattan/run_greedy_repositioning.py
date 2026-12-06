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
    parser.add_argument("--forecast-event-scale", type=float,
                        help="XGBoostDemandForecast only: scale of the event part (match add_event_riders.py)")
    parser.add_argument("--fleet-size", type=int, help="number of vehicles (default: the scenario config's 80)")
    parser.add_argument("--rq-file", help="request file name in the Manhattan demand folder "
                                          "(e.g. one written by evaluation/scripts/add_event_riders.py)")
    parser.add_argument("--events-path", help="XGBoostDemandForecast only: event CSV")
    parser.add_argument("--repositioning", choices=["greedy", "event_aware"], default="greedy",
                        help="event_aware: EventAwareRepositioning (requires --forecaster XGBoostDemandForecast)")
    parser.add_argument("--event-scenario", help="event_aware only: event scenario JSON")
    parser.add_argument("--event-policy", choices=["none", "generic", "confidence", "decision_aware"],
                        help="event_aware only: verification policy")
    parser.add_argument("--optimizer", choices=["single", "lookahead"],
                        help="event_aware only: OptimizerRT for 15 minutes (single) or a multi-slot look-ahead plan")
    parser.add_argument("--lookahead-slots", type=int, help="event_aware lookahead only: 15-minute slots (default 8)")
    parser.add_argument("--llm-url", help="event_aware only: public LLM link printed by the model-server notebook")
    parser.add_argument("--llm-model", help="event_aware only: model name (default: ask the server)")
    parser.add_argument("--llm-usage", type=float, help="event_aware only: share of reports sent to the LLM (0-1]")
    parser.add_argument("--llm-generator", action="store_true",
                        help="event_aware only: also write the report text with the LLM")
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
        "op_forecast_event_scale": args.forecast_event_scale,
        "op_forecast_model_path": args.model_path and str(Path(args.model_path).resolve()),
        "op_forecast_events_path": args.events_path and str(Path(args.events_path).resolve()),
    }.items() if value is not None}
    if xgb_overrides and args.forecaster != "XGBoostDemandForecast":
        parser.error("--forecast-quantile/--forecast-scale/--forecast-event-scale/--model-path/--events-path "
                     "require --forecaster XGBoostDemandForecast")
    overrides.update(xgb_overrides)
    if args.repositioning == "event_aware" and args.forecaster != "XGBoostDemandForecast":
        parser.error("--repositioning event_aware requires --forecaster XGBoostDemandForecast")
    event_overrides = {key: value for key, value in {
        "op_event_scenario_path": args.event_scenario and str(Path(args.event_scenario).resolve()),
        "op_event_policy": args.event_policy, "op_event_llm_url": args.llm_url,
        "op_event_optimizer": args.optimizer, "op_event_lookahead_slots": args.lookahead_slots,
        "op_event_llm_model": args.llm_model, "op_event_llm_usage": args.llm_usage,
        "op_event_llm_generator": True if args.llm_generator else None}.items() if value is not None}
    if event_overrides and args.repositioning != "event_aware":
        parser.error("--event-scenario/--event-policy/--optimizer/--lookahead-slots/--llm-* "
                     "require --repositioning event_aware")
    if args.lookahead_slots is not None and args.optimizer != "lookahead":
        parser.error("--lookahead-slots requires --optimizer lookahead")
    if (args.llm_model or args.llm_usage is not None or args.llm_generator) and not args.llm_url:
        parser.error("--llm-model/--llm-usage/--llm-generator require --llm-url")
    overrides.update(event_overrides)
    if args.fleet_size is not None:
        if args.fleet_size < 1:
            parser.error("--fleet-size must be at least 1")
        overrides["op_fleet_composition"] = {"default_vehtype": args.fleet_size}
    if (overrides or args.rq_file) and not args.scenario_name:
        parser.error("Overrides and --rq-file require a fresh --scenario-name")
    if args.rq_file and not (ROOT / "FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected"
                             / args.rq_file).exists():
        parser.error(f"Request file not found: {args.rq_file}")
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
                if args.rq_file:
                    row["rq_file"] = args.rq_file
            scenario_file = Path(directory) / "scenario.csv"
            with scenario_file.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        with scenario_file.open(newline="") as stream:
            scenario_names = [row["scenario_name"] for row in csv.DictReader(stream)]
        constant_config = scenarios / ("constant_config_" + stem + ".yaml")
        override_config = None
        if overrides:
            # Overrides go into a copy of the YAML config, not the scenario CSV: FleetPy's CSV parser
            # reads any value containing ":" as a dict, which breaks URLs and Windows paths (C:\...).
            # The copy must sit in this study's scenarios folder: FleetPy names the study after it.
            import yaml
            config = yaml.safe_load(constant_config.read_text())
            config.update(overrides)
            override_config = scenarios / f"_override_{args.scenario_name}.yaml"
            override_config.write_text(yaml.safe_dump(config, sort_keys=False))
            constant_config = override_config
        try:
            run_scenarios(str(constant_config),
                          str(scenario_file), n_parallel_sim=1, n_cpu_per_sim=1,
                          evaluate=1, log_level="info", keep_old=True)
        finally:
            if override_config is not None:
                override_config.unlink(missing_ok=True)
    from comparison import print_run_comparison
    for name in scenario_names:
        print_run_comparison(STUDY / "results" / name,
                             STUDY / "results/manhattan_basic_seed0", args.warmup_seconds)


if __name__ == "__main__":
    main()
