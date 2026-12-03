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
    parser.add_argument("--forecaster", choices=["myopic", "DummyZoneForecast", "GaussianNoiseForecast"], default="myopic")
    parser.add_argument("--noise-mean", type=float)
    parser.add_argument("--noise-std", type=float)
    parser.add_argument("--noise-mode", choices=["relative", "absolute"])
    parser.add_argument("--forecast-seed", type=int)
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
    if overrides and (args.forecaster != "GaussianNoiseForecast" or not args.scenario_name):
        parser.error("Noise overrides require --forecaster GaussianNoiseForecast and a fresh --scenario-name")
    from run_scenarios import run_scenarios
    scenarios = STUDY / "scenarios"
    stem = {"myopic": "repo_greedy_tlc_15min", "DummyZoneForecast": "repo_greedy_dummy_tlc_15min",
            "GaussianNoiseForecast": "repo_greedy_gaussian_tlc_15min"}[args.forecaster]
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
