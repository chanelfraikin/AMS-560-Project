# Milestone 1: basic Manhattan run

## Goal

Run a reproducible basic Manhattan scenario and verify operational output. This milestone establishes functionality, not historical travel-time accuracy. No 15-minute requirement applies.

## Planned scenario

- Network: `Manhattan_2019_corrected`; router: `NetworkTTMatrix`.
- Dynamics: `2018-11-12_mean_tt_factor_hourly.csv`: one constant daily-mean multiplier, 2.532810987436982, effective from time 0. Despite its name, this is not an hourly-varying file.
- Demand: `Manhattan_2018`, `2018-11-12_sample_5_1.csv`; verified as a 5% sample with sampling seed 1.
- Time: seconds since midnight, 25200–36000 (07:00–10:00), with first hour excluded from headline service metrics.
- Simulation: `ImmediateDecisionsSimulation`, `PoolingIRSOnly`, `BasicRequest`, immediate decision.
- Fleet: 80 `default_vehtype` vehicles, one operator, seed 0; retain default seeded initialization and document it.
- Timestep: 30 seconds; maximum wait: 480 seconds; boarding: 30 seconds; additional boarding: 0.
- Pooling: retain benchmark detour factor 40 and vehicle capacity. Verify percentage semantics in source.
- Objective: benchmark `distance_and_user_times_man`, vot 0.45833, dc 0.0694.
- Disable repositioning, charging, and dynamic pricing. Preserve benchmark fare constants for BasicRequest.
- One process/CPU; enable route and replay outputs. Use a new study; preserve upstream examples.

Alternatives and tradeoffs are listed in EVALUATION_PLAN.md. In particular, this first run permits pooling; exclusive taxi service is a later configurable requirement.

## Checklist

### Preparation

- [x] Locate existing checkout and Conda environment; core imports passed in previous attempt.
- [x] Record source commit and installed packages (`reports/python_packages.txt`).
- [x] Download archive; verify MD5 `8b11882ae9c6d87f666bf6e006806744`.
- [x] Read included README and extract data without overwriting unrelated files.
- [x] Verify demand schema, sample rate, node references, matrix dimensions, and dynamics coverage.
- [x] Run only the tiny immediate-insertion example as an environment smoke test.

### Execution

- [x] Create separate study configuration and runner.
- [x] Run Manhattan baseline and retain console log and runtime measurements. Peak-memory measurement remains unavailable: macOS time -l was denied sysctl access.
- [x] Confirm request, vehicle, final-state, and standard evaluation outputs exist.
- [x] Repeat same scenario/seed under a distinct output name and compare deterministic outputs.

### Verification

- [x] Reconcile source rows, horizon filter, identical-origin/destination filter, loaded requests, and output IDs.
- [x] Separate completed, rejected/unserved, and boundary-outstanding requests using actual output semantics.
- [x] Check request/pickup/drop-off ordering, nonnegative durations, vehicle occupancy against capacity, and vehicle task chronology.
- [x] Report whole-run and post-warm-up outcomes with clearly defined denominators.
- [x] Inspect a route/state visualization if supported by the supplied network files.
- [x] Record warnings, limitations, source changes, and follow-up tasks.

## Completion gate

A completed run with consistent accounting, valid basic chronology/capacity, repeatability, and documented warnings passes the functional gate. High rejection rates are diagnostic, not automatically a software failure. Historical accuracy and realistic fleet sizing remain later milestones. Do not classify requests still active at the boundary as rejected without checking FleetPy's end-of-run behavior.

## Execution record

Updated October 31, 2026. Manhattan baseline and repeat completed. Input checksum and basic consistency checks passed. See reports/MANHATTAN_RESULTS.md. Functional run gate passed with documented warnings; detailed routing validation and peak memory remain follow-up work.

The isolated `fleeteval_smoke` example completed successfully: five vehicles, two simulated hours, approximately four seconds of simulation compute time. Outputs are under `evaluation/studies/fleeteval_smoke/results/fleeteval_smoke_seed0`; console output is in `reports/example_smoke.log`. This is the small example network, not Manhattan.

The upstream command-line entry point passes string arguments to an API expecting integer CPU/process counts, so the first smoke-test invocation failed. Calling `run_scenarios()` directly with typed arguments succeeded. The new Manhattan runner uses that API; no upstream source modification was needed.

Manhattan YAML and inputs have been verified. The missing-data preflight was tested before installing the archive. Run commands:

```sh
cd /Users/talhakhan/Documents/FleetEval
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python evaluation/studies/fleeteval_manhattan/run.py
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python evaluation/studies/fleeteval_manhattan/run.py --repeat
```

Both commands preserve existing results via `keep_old=True`; use a new scenario name for subsequent intentional reruns with changed settings. Source inspection confirmed four seats, a 40% detour allowance, and default uniform random initialization over boarding nodes (all nodes if no boarding nodes are specified). End-of-run handling saves final state and records remaining assignments/users; the completed audit confirms 973 drop-offs before 10:00 and 110 assigned requests completed during the post-cutoff drain.
