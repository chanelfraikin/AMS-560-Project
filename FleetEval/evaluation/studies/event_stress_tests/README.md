# Event location stress tests

Separate study and dashboard; the pre-event fleet-size and forecasting dashboards remain unchanged.

Confirmed: Monday 2018-11-12, existing 10% sample seed 1, 400 single-seat taxis, identical zone-balanced initial state, simulation seed 0, midnight–08:00 warm-up and 08:00–24:00 scoring, 480-second maximum wait, Monday mean traffic. Greedy repositioning every 15 minutes, 60-minute horizon, unlocked, demand weight 1. Saved median XGBoost model with output scale 0.10. Active comparison: each location has an unaware XGBoost run and a Gaussian oracle run. The two learned event-uplift XGBoost results were discarded from the active dashboard at the user’s request.

Scenarios: Midtown Center (TLC 161) and Flatiron (TLC 90), starting 18:00 with configurable 20-minute duration. Fixed added counts with random times (a homogeneous Poisson process conditioned on a fixed count). Final definition: outgoing pickup demand only, exactly 400 added requests in [18:00,18:20), destinations drawn from historical base-file trips starting in the respective zone. Incoming demand was explicitly dropped by the user. Event locations use the established zone representative nodes.

Pre-event snapshot and preservation manifest: `../tuning_and_calibration/preserved_baselines/pre_events_2026-12-08`. Completed raw baselines remain in place and are protected by hashes. The existing no-event XGBoost run is available as a contextual reference without rerunning or changing it.

## Configuration and regeneration

`events/event_config.json` controls the start time, duration, fixed request count, sample scaling, seed and locations. For the current experiment: exactly 400 requests, 18:00–18:20, average 20 requests/minute, seed 0. Request times are a homogeneous Poisson process conditioned on that fixed count (uniform times within the window). Destinations are sampled with replacement from all background-file trips starting in the event's zone; choosing the exact representative origin node as destination is excluded.

Create a new config and choose a distinct output folder/tag for another duration or event size. The generator refuses silent overwrites:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/event_stress_tests/generate_event_demand.py --config FleetEval/evaluation/studies/event_stress_tests/events/new_config.json --output-dir FleetEval/evaluation/studies/event_stress_tests/events/new_variant --tag new_variant
```

For a different size, update both `full_scale_people` and `sampled_requests` consistently with the 0.1 sample fraction. Update scenario request-file references from the new manifest before executing a new experiment. Existing scenario/result names must not be reused for changed inputs.

The simulator groups requests into 30-second steps and preserves file order within each step. Generated files preserve the original background row order, then append event rows. Therefore background requests have priority over event requests within shared time steps. This is an explicit processing-order assumption and can affect absolute event service rates. Both location cases use the same convention and paired event times. An initial sorted-input attempt was stopped and archived; it is not used as evidence.

## Dashboard and Gaussian event runs

The active dashboard compares Gaussian event runs with the original unaware XGBoost event runs, plus the no-event XGBoost reference. The two built-in event-uplift XGBoost runs are superseded and excluded from all active plots and exports. Their previous dashboard and analysis are saved in `archived_event_aware_xgboost/`; raw historical outputs are retained for provenance.

`scenarios/constant_config_gaussian.yaml` uses `GaussianNoiseForecast`, relative noise mean 0, standard deviation 0.2, seed 0 and output scale 1.0. The Gaussian oracle consumes the already sampled loaded request stream, including all 400 event pickups; applying another 0.1 scale would incorrectly shrink demand again. The model uses future OD counts, so this is a controlled oracle benchmark. It is not a deployable event predictor or an isolated awareness-only comparison with XGBoost, which uses different forecasting and destination information throughout the day.

The request files, 400 taxis, initial distribution, traffic, 480-second wait, 15-minute decisions, 60-minute horizon, seed and scoring window remain unchanged. `scenarios/events_gaussian.csv` and its YAML mirror define the two new runs. `events/gaussian_run_manifest.json` records settings and input hashes.

Run from `FleetEval/FleetPy`:

```sh
PYTHONPATH=../.runtime/xgboost:. /Users/talhakhan/miniconda3/envs/fleetpy/bin/python -c 'from run_scenarios import run_scenarios; run_scenarios("studies/event_stress_tests/scenarios/constant_config_gaussian.yaml", "studies/event_stress_tests/scenarios/events_gaussian.csv", n_parallel_sim=1, n_cpu_per_sim=1, evaluate=1, log_level="info", keep_old=True)'
```

After both runs finish, regenerate from the project root:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/event_stress_tests/build_event_dashboard.py
```

The dashboard separates event-only, matched background and overall outcomes. It includes hourly service and rejection counts, the event minute distribution and served waits, all-zone background service, fleet time, driving distance and runtime. Daily service is demand-weighted. Wait statistics describe served requests only; eventual completions during final drain count as served.

`forecast_event_comparison.csv` contains venue actual demand and forecasts for each clock hour, taking exactly one 60-minute forecast issued at the hour start. `forecast_zone_hourly.csv` contains all 63 zones. `forecast_rolling.csv` contains venue forecasts at 15-minute decision times for the next 60 minutes: actual demand, Gaussian prediction and integrated XGBoost prediction for the same interval. Overlapping windows are never summed. The builder independently reconstructs Gaussian actual OD counts and seeded predictions and verifies that the controller consumed them.

Gaussian completed trips before 17:00 are checked against the preserved no-event Gaussian run; event anticipation begins when the 60-minute horizon reaches the surge. XGBoost completed trips before 18:00 match its no-event reference. Forecast-model changes can affect earlier hours, so compare these checks with their respective model references. The Gaussian forecast has no loaded demand after midnight, while XGBoost may forecast beyond it. One day and seed do not establish uncertainty. See `EVENT_LOG.md` for measured results.

## PavoneFCV2 / SciPy-HiGHS

`PavoneFCV2HiGHS` is a separately registered policy inheriting native PavoneFCV2 balance and assignment behavior, with an exact integer transport backend in `pavone_highs_solver.py`. It minimizes movement travel time, enforces original balance inequalities and caps outbound flows by currently idle vehicles. It does not add slack, change targets, impose a new movement deadline or add event-specific rules. Infeasible/non-optimal decisions issue no moves. Four small-network tests include exhaustive optimum comparison and explicit infeasibility checks (`evaluation/scripts/test_pavone_highs.py`).

Run from `FleetEval/FleetPy`:

```sh
PYTHONPATH=../.runtime/xgboost:. /Users/talhakhan/miniconda3/envs/fleetpy/bin/python -c 'from run_scenarios import run_scenarios; run_scenarios("studies/event_stress_tests/scenarios/constant_config_pavone_highs.yaml", "studies/event_stress_tests/scenarios/events_pavone_highs.csv", n_parallel_sim=1, n_cpu_per_sim=1, evaluate=1, log_level="info", keep_old=True)'
```

The two event files, 400 single-seat taxis, Gaussian settings, initial state, traffic, wait constraints, 15-minute decisions and 60-minute horizon remain fixed. Config/input/code hashes are in `events/pavone_run_manifest.json`. Native Pavone assignment behavior is retained, including its difference from greedy's custom cancellation of optional repositioning waypoints when bookings arrive. The previous dashboard is preserved under `preserved_pre_pavone/`.

The dashboard adds both Pavone cases beside greedy and exports `pavone_solver_decisions.csv`. Raw decisions, per-zone balance inputs and dispatched movements are `4-0_pavone_decisions.csv`, `4-0_pavone_zones.csv` and `4-0_pavone_moves.csv`. Integer fractional-deficit rounding and insufficient idle donor supply can make original hard balance requirements infeasible. These failures are displayed rather than silently relaxed. A softer formulation requires a separate policy decision and experiment.

## Midtown greedy: 180-minute horizon

One additional run uses the same Midtown event file, greedy policy, Gaussian parameters and all service/fleet settings, changing only `op_repo_horizons: [0,10800]`. Configurations are `scenarios/constant_config_greedy_3h.yaml` and `scenarios/event_midtown_greedy_3h.csv`. Run them using the same `run_scenarios` invocation pattern above. Input hashes and interpretation are in `events/greedy_3h_run_manifest.json`; the prior dashboard is retained in `preserved_pre_greedy_3h/`.

The dashboard's dedicated horizon section compares event/background/overall service and waits, plus instructions into Midtown from 15:00–18:00 inclusive. Forecast queries have a 180-minute duration and are exported separately to `horizon_180min_forecasts.csv`; hourly service remains grouped by request hour in `horizon_180min_hourly_service.csv`. `horizon_comparison.csv` contains paired cohort metrics. The original seven-case comparison remains intact.

The horizon jointly controls lookahead, reserve targets and maximum repositioning travel time. It also changes the Gaussian RNG query key despite the fixed seed. Three-hour forecasts are not interchangeable with one-hour forecast totals, and no loaded demand exists beyond midnight. These coupled effects limit attribution of any change to advance notice alone.

## Responsive repositioning (2026-12-09)

`ResponsiveZoneRepositioning` is a separate solver-free comparison; greedy and Pavone remain unchanged. It queries four non-overlapping 15-minute bins over the same 60-minute lookahead. Peak bin demand times a configurable 15-minute service-cycle approximation defines raw vehicle targets. Integer targets are capped by known available fleet using largest-remainder allocation. Under light demand, unused fleet is not forcibly distributed. Donors retain the larger protection implied by their fleet-budgeted target and 50% of near-term estimated need. Only idle surplus can move; scheduled current-plan arrivals are counted once, and forecast destinations are not added as fleet supply. The largest actionable remaining shortage receives vehicles before smaller shortages; donors are ranked by travel time. Partial fulfillment is permitted. Planned arrivals must be before peak-bin start plus customer max wait and within the independent 60-minute movement allowance. A one-vehicle deadband avoids small balancing moves. Booking-time cancellation of unlocked repositioning follows greedy's existing behavior.

No event-specific zone IDs, times or counts enter the policy. The Gaussian oracle still has actual future demand. Querying bins changes noise draws relative to greedy's one-hour query, even at the same seed. This is not an identical-noise policy ablation. The shared settings are chosen before evaluating either venue, not tuned separately to their results. New parameters are in `scenarios/constant_config_responsive.yaml`; scenario definitions are `scenarios/events_responsive.csv` and the YAML mirror. Code/input hashes are in `events/responsive_run_manifest.json`. Eight focused tests cover target budgets, partial allocation, reserves, shortage priority, deadlines and no relay of incoming supply.

Run from `FleetEval/FleetPy`:

```sh
PYTHONPATH=../.runtime/xgboost:. /Users/talhakhan/miniconda3/envs/fleetpy/bin/python -c 'from run_scenarios import run_scenarios; run_scenarios("studies/event_stress_tests/scenarios/constant_config_responsive.yaml", "studies/event_stress_tests/scenarios/events_responsive.csv", n_parallel_sim=2, n_cpu_per_sim=1, evaluate=1, log_level="info", keep_old=True)'
```

Build the new section from the project root after both runs complete:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/event_stress_tests/build_responsive_dashboard.py
```

This companion builder uses the frozen pre-responsive dashboard under `preserved_pre_responsive/` and inserts the new comparison without changing prior cohort exports or raw results. Rebuilding only `build_event_dashboard.py` produces the earlier dashboard; run the responsive companion afterward to restore the new section. Responsive exports have distinct `responsive_*.csv/json` filenames. `4-0_responsive_zones.csv` records targets, reserves and planner shortage diagnostics (remaining shortage is after planned moves); actual assignments are in `4-0_responsive_moves.csv`. The report checks realized assignment limits, forecast reconstruction, service accounting and prior-result preservation. Instruction counts and arrivals at a representative node do not establish continued idle availability there at event time.

## Rolling-hour service fairness

The user selected a rolling 60-minute objective and at most five percentage points of **projected** donor service loss. `FairResponsiveZoneRepositioning` starts from a shadow responsive plan on the same current fleet state and exact same forecast bins, then adds idle transfers toward lower projected service fractions. `MagnitudeFairZoneRepositioning` changes that ranking to `forecast requests × (1 − projected service fraction)^2`, explicitly weighting coverage shortfalls by demand volume. Both retain a 2:1 minimum projected customer-gain/donor-loss ratio, the near-term reserve and arrival deadlines. No offline future baseline service outcomes or event labels enter either controller. Coverage is estimated from known vehicle availability and the existing 15-minute service-cycle approximation; trips induced by future requests and movement interruptions make it an approximation.

The two variants have separate configurations:

- `scenarios/constant_config_fair.yaml`, `scenarios/events_fair.csv`
- `scenarios/constant_config_magnitude_fair.yaml`, `scenarios/events_magnitude_fair.csv`

Use the same `run_scenarios` pattern as the responsive runs, supplying the matching constant/scenario paths. After completion, build each comparison from the project root:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/event_stress_tests/build_fair_dashboard.py
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/event_stress_tests/build_magnitude_fair_dashboard.py
```

Each builder uses its frozen predecessor dashboard (`preserved_pre_fair/` or `preserved_pre_magnitude_fair/`), retaining prior sections and numerical exports. The magnitude builder retains the coverage-first diagnostic trial as well. Forecast inputs are identical to the responsive reference and independently reconstructed. Source/input hashes are in `events/fair_run_manifest.json` and `events/magnitude_fair_run_manifest.json`. Raw logs have `4-0_fair_responsive_` and `4-0_magnitude_fair_` prefixes.

Exports use `fair_` or `magnitude_fair_` prefixes: cohort metrics, hourly service, per-zone rolling rates, actual five-point exceedances, venue forecasts and compact comparison JSON. Realized rates count eventual completed requests by request time; all positive-demand zones enter the audit. Zero-demand rates are undefined. Rolling windows start every 15 minutes from 08:00 through 23:00 and overlap. The additional >=20-request view describes sparse-sample effects; it does not exempt smaller zones from the audit. The planning floor is checked separately from actual differences between complete trajectories: actual losses can exceed five points and must not be presented as guaranteed protection. See `EVENT_LOG.md` for measured results and limitations.
