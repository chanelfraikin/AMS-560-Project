# Event location stress tests

Separate study and dashboard; the pre-event fleet-size and forecasting dashboards remain unchanged.

Confirmed: Monday 2018-11-12, existing 10% sample seed 1, 400 single-seat taxis, identical zone-balanced initial state, simulation seed 0, midnight–08:00 warm-up and 08:00–24:00 scoring, 480-second maximum wait, Monday mean traffic. Greedy repositioning every 15 minutes, 60-minute horizon, unlocked, demand weight 1. Saved median XGBoost model with output scale 0.10 and no event input: both added surges are unannounced.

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

## Dashboard

After the two scenarios complete, regenerate with:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/event_stress_tests/build_event_dashboard.py
```

The dashboard separates all scored requests, the matched background cohort, and the 400 new event customers. It includes background service losses/gains versus the preserved no-event XGBoost reference, hourly spillover, event request and served counts by minute, served event wait times, venue demand versus the unchanged XGBoost forecast, all-zone background outcomes, fleet-time breakdowns, event trip-duration distributions, distance and runtime. JSON/CSV exports accompany the self-contained HTML.

The venue forecast is hourly XGBoost pickups divided by 60, matching the adapter's constant within-hour rate. Actual event demand is generated independently and is not disclosed to the forecaster. Historical destination pools differ between Midtown and Flatiron, so the comparison combines origin location with its typical destination mix. The direct-duration plots make this difference visible.

Wait and ride statistics describe completed customers only. Service cohorts include eventual completions during final drain. Vehicle activity is separated into warm-up, scoring, the 18:00–20:00 impact/recovery period, and final drain. Distance allocation across period boundaries is proportional to elapsed leg time. Idle time does not prove dispatch eligibility. These are single-day, single-seed stress tests; saved model training dates are unverified.
