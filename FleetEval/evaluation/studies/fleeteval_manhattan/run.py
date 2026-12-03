"""Run the isolated FleetEval Manhattan baseline (or its repeatability run)."""
import argparse
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2] / "FleetPy"
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', action='store_true')
    args = parser.parse_args()
    required = [
        ROOT / 'data/networks/Manhattan_2019_corrected',
        ROOT / 'data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv',
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        parser.error('Missing Manhattan benchmark data; install the verified Zenodo archive into FleetPy/data. Missing: ' + ', '.join(missing))
    from run_scenarios import run_scenarios
    run_scenarios(
        str(STUDY / 'scenarios/constant_config.yaml'),
        str(STUDY / 'scenarios' / ('repeat.csv' if args.repeat else 'baseline.csv')),
        n_parallel_sim=1, n_cpu_per_sim=1, evaluate=1, log_level='info',
        keep_old=True,
    )
    from comparison import print_run_comparison
    name = "manhattan_basic_seed0_repeat" if args.repeat else "manhattan_basic_seed0"
    print_run_comparison(STUDY / "results" / name, STUDY / "results/manhattan_basic_seed0")


if __name__ == '__main__':
    main()
