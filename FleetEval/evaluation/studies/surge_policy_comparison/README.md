# Greedy versus Surge Reservation: 5% event comparison

This is a new study and dashboard. It preserves the existing event dashboard and the earlier 10% Midtown experiments.

The refined `ReservedSurgeRepositioning` controller is presented as **Surge Reservation**. It remains a general forecast-driven policy, evaluated separately on Midtown Center and Flatiron. Neither venue IDs nor injected event labels are passed to the controller.

Six full midnight-to-midnight runs compare three setups at each venue:

| Setup | Decisions | Normal horizon | Surge detector |
| --- | --- | --- | --- |
| Greedy | 15 minutes | 60 minutes | None |
| Surge Reservation | 5 minutes | 60 minutes | 90 minutes |
| Surge Reservation | 15 minutes | 60 minutes | 90 minutes |

Common settings: existing Monday `2018-11-12_sample_5_1.csv` (10,700 daily requests), 200 single-seat vehicles uniformly distributed over all 63 zones, 480-second maximum pickup wait, no pooling, Monday mean traffic, seed 0. Warm-up is midnight–08:00; scoring uses requests made 08:00–24:00 and their eventual completions, including after-midnight drain.

Each location receives exactly 200 additional origin requests (4,000 full-scale people × 5%) at random times from 18:00–18:20. The two events share arrival times and destination random quantiles; each uses its own historical origin-zone destination pool from the 5% sample. Conditional on the fixed count, arrival times are uniform, as in the earlier experiments. Background rows precede appended event rows at tied 30-second simulation steps.

Forecasts retain Gaussian relative OD noise, mean 0, standard deviation 0.2, seed 0 and scale 1. They use actual future loaded demand including the event: this is an oracle benchmark. Different query windows and decision times produce different seeded noise draws. The comparison therefore evaluates complete policy setups, rather than an identical-noise ablation. Neither XGBoost nor the old event-input model is used.

Scaling from the 10% study halves fleet size, event count and the minimum surge-excess threshold (100 to 50). The staging cushion rounds up from 7.5 to eight vehicles. Percentage rules and all timing parameters remain fixed. The earlier priority to pursue 70% surge service and report background losses remains in force; no five-point donor guardrail is imposed. Different sample size and integer constraints mean percentages need not match the 10% experiment.

## Artifacts

- `dashboard/index.html`: self-contained local dashboard with a shared local Plotly asset; no CDN or data fetch required.
- `RUN_LOG.md`: completed-run results and interpretation.
- `dashboard/metrics.json` and CSV exports: audited results behind the figures.
- `events/manifest.json`: exact demand generation settings, paired arrivals and source hashes.
- `reports/input_hashes.json`: frozen static configurations, demand, initialization and controller sources.
- `reports/preserved_hashes.json`: hashes of the prior dashboards and Midtown study, checked during the build.
- `scenarios/`: separate static YAMLs and scenario CSVs for all three setups.

## Reproduction

Use the `fleetpy` Python environment. `prepare.py` creates new inputs once and refuses to overwrite them. From the FleetPy directory, with FleetPy and `.runtime/xgboost` on `PYTHONPATH`, execute `studies/surge_policy_comparison/run_all.py`. It runs all six scenarios sequentially and preserves existing results. From this study, execute `build_dashboard.py` after all six runs finish.

For a fresh checkout, first install the original Manhattan assets described in the repository's `RUNNING_TESTS.md`, then run `python FleetEval/evaluation/scripts/restore_event_study_inputs.py` from the repository root. It verifies the existing base-file hashes, reconstructs ignored generated event files from the committed event rows, and restores FleetPy's ignored study symlinks without overwriting different files. Saved run configurations and provenance manifests retain the original checkout paths.

Cross-study chronology and the reasons behind these settings are recorded in [WORK_LOG.md](../../WORK_LOG.md) and [DECISIONS.md](../../DECISIONS.md).

The dashboard build reconstructs every forecast query from the demand source and noise seed; validates source request IDs and timestamps, completion/rejection accounting, the wait limit, capacity, prior accepted-request preservation, frozen hashes and shared configuration; then writes the separate dashboard. No prior dashboard is rebuilt.
