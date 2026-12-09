# Event study log

Current navigation (December 9, 2026): the cross-study [work log](../../WORK_LOG.md) and [decision record](../../DECISIONS.md) cover the subsequent target-focused Surge Reservation work. Historical entries below retain their original outcomes and validation limits. The later [10% Midtown target study](../midtown_surge_target/README.md) is report-only; the [separate 5% comparison](../surge_policy_comparison/RUN_LOG.md) and its dashboard include both Midtown and Flatiron and both reservation decision cadences. The original event dashboard is not replaced by those studies.

## Planning

Baseline dashboards, configurations, analysis code, initial states, request sources and model checkpoint were snapshotted before event changes. SHA256 manifests protect nine completed raw result directories retained in place. New event work uses this independent study.

User selected both outgoing and incoming demand, exactly fixed sampled request counts with random times, and unannounced shocks with unchanged normal XGBoost pickup forecasts. Pending: whether 400 is total or per direction, and whether the time window describes requests or incoming physical drop-offs. No event requests have been generated or simulations started.

## Confirmed event definition

User revised the direction to outgoing pickup requests only. Each location gets exactly 400 sampled requests (4,000 full-scale people × 0.10), with request times in [18:00,18:20), at the established representative node. Both cases share all 400 request times and random destination quantiles. Destinations are bootstrapped from base-file trips starting in the respective zone, excluding destination equal to the representative origin node. This gives realistic but location-specific trip mixes; it does not isolate origin geography from trip-duration/destination differences. No event information is supplied to XGBoost. Fixed-count uniform times correspond to a homogeneous Poisson process conditioned on 400 requests, with average 20 requests/minute. Duration, count, start and seed are configurable in `events/event_config.json`. Each demand file contains 21,800 daily requests and leaves the 21,400 background records unchanged. Scoring includes 19,043 background + 400 event requests.

Status: both corrected event runs completed; separate dashboard generated.

### Input-order correction

The initial event demand construction sorted rows, but FleetPy preserves file order within each rounded 30-second request-time group. That would change baseline sequencing even before the event. Interrupted the first Midtown attempt and preserved it with `_superseded_request_order`; its inputs and manifest are archived under `events/superseded_sorted_inputs` and its outputs are not performance evidence. Corrected combined demand files retain the exact original background row order and append paired event rows. Thus every pre-event request sequence matches the established no-event reference, and background requests precede event requests in shared time steps. Restarting both scenarios with corrected inputs.

## Completed runs — 2026-12-08

Both runs use 400 single-seat vehicles, no pooling, a 480-second maximum wait, the established Monday 10% sample and mean traffic, midnight–08:00 warm-up and 08:00–midnight scoring. Greedy repositioning decides every 15 minutes with a 60-minute horizon. The existing median XGBoost model retains demand scale 0.10 and receives no event input. The preserved no-event XGBoost run provides a matched background reference.

| Metric | No-event reference | Midtown Center | Flatiron |
| --- | ---: | ---: | ---: |
| Scored requests | 19,043 | 19,443 | 19,443 |
| Total served | 18,800 | 18,809 | 18,823 |
| Overall service | 98.72% | 96.74% | 96.81% |
| Event served / event requests | — | 12 / 400 | 42 / 400 |
| Event service | — | 3.00% | 10.50% |
| Event rejected | — | 388 | 358 |
| Mean pickup wait, served event requests | — | 7.73 min | 7.35 min |
| P95 pickup wait, served event requests | — | 7.85 min | 7.97 min |
| Background served | 18,800 | 18,797 | 18,781 |
| Background service | 98.72% | 98.71% | 98.62% |
| Previously served background requests now unserved | — | 72 | 100 |
| Previously unserved background requests now served | — | 69 | 81 |
| Net background served change | — | −3 | −19 |
| Simulation wall time (excluding initialization/evaluation) | 5m 07s | 5m 17s | 5m 11s |

Each new run took 5m 26s including initialization and evaluation. Wait statistics describe served requests only; rejected event requests are excluded. All scored requests reached a terminal outcome after allowing already accepted trips to finish beyond midnight.

### Findings

The normal, unaware forecast and greedy policy serve very little of this concentrated surge. Overall service near 97% conceals event service of only 3.0% and 10.5%. Background service changes little in aggregate, although the lost/gained request counts show that which customers are served changes more than the net totals suggest.

Flatiron serves 30 more event requests, a 7.5 percentage-point difference. This comparison includes differing historical destination mixes: mean direct travel time across all injected requests is 8.56 minutes for Midtown and 9.52 minutes for Flatiron. It therefore does not establish a purely geographic causal effect. Both cases also give background requests priority within each shared 30-second simulation step, an explicit consequence of preserving the original background request order. A future event-aware forecast or policy comparison should retain these exact demand files and conventions.

### Validation and artifacts

- All 13,981 background trips completed before 18:00 match the reference request IDs and pickup/drop-off times within 0.03 seconds.
- Each case contains the unchanged 21,400 daily background records plus exactly 400 event requests. Event request times are paired across locations and lie within [18:00,18:20).
- Dashboard checks cover demand/cohort accounting, identical unaware pickup forecasts, single-seat occupancy, matching simulation settings, and eight generated plots. The dashboard includes event-only, matched-background and overall metrics, local actual-versus-forecast demand, waits, fleet activity, zone service and distance.
- SHA256 verification passed for the preservation snapshot, all 100 tracked files across nine completed baseline result directories, and both original dashboards. No baseline artifacts were overwritten.
- The self-contained dashboard is `dashboard/index.html`; numerical exports are alongside it. Interactive browser visual inspection was unavailable because local file navigation was blocked, so layout has not been visually verified.
- Event settings are in `events/event_config.json`; generation and reproduction commands are documented in `README.md`. The interrupted superseded run remains archived and excluded.

## Built-in event awareness — 2026-12-08

**Superseded:** user subsequently discarded these two event-aware XGBoost results from the active comparison. They remain below as historical provenance only. The active dashboard replaces them with Gaussian event runs; see the later section.

User selected option 1: retain the built-in event prediction unchanged. Two additional runs reuse the exact Midtown/Flatiron demand files, initial state, seed and controller parameters. Each receives its own event's location, 18:00 start and full-scale attendance 4,000 from simulation initialization. Normal output and event uplift are both scaled by 0.10. The model does not receive exact generated request times/count or use the 20-minute duration. No oracle forecast, event uplift calibration or retraining is included.

Archived the earlier event dashboard, builder, README and this log under `preserved_unannounced_2026-12-08/`; its manifest hashes 28 files from the two completed unaware result directories. New scenario definitions are `scenarios/events_aware.csv` and the corresponding YAML. Event schedules are `events/*_forecast_events.csv`; input/model hashes and disclosure settings are in `events/awareness_run_manifest.json`.

Status: both additional simulations completed and included in the dashboard. Existing XGBoost forecast adapter/model tests: 19 passed.

### Paired outcomes

| Metric | Midtown unaware | Midtown aware | Flatiron unaware | Flatiron aware |
| --- | ---: | ---: | ---: | ---: |
| Event served / 400 | 12 | 12 | 42 | 42 |
| Event service | 3.00% | 3.00% | 10.50% | 10.50% |
| Event rejected | 388 | 388 | 358 | 358 |
| Mean served-event pickup wait | 7.73 min | 7.73 min | 7.35 min | 7.40 min |
| P95 served-event pickup wait | 7.85 min | 7.85 min | 7.97 min | 7.96 min |
| Background served / 19,043 | 18,797 | 18,795 | 18,781 | 18,783 |
| Background service | 98.71% | 98.70% | 98.62% | 98.63% |
| Total served / 19,443 | 18,809 | 18,807 | 18,823 | 18,825 |
| Overall service | 96.74% | 96.73% | 96.81% | 96.82% |

Event service changes by 0.00 percentage points in each case. Background service changes by −2 requests in Midtown and +2 in Flatiron. These are paired single-seed outcomes; identical aggregate event service does not establish identical dispatch behavior or individual served requests. The aware Midtown simulation took 5m 59s, or 6m 13s including initialization/evaluation; aware Flatiron took 5m 30s, or 5m 44s including initialization/evaluation.

### Forecast response and conclusion

| Event zone, 18:00–19:00 | Actual total requests | Unaware forecast | Aware forecast | Learned increase |
| --- | ---: | ---: | ---: | ---: |
| Midtown Center | 475 | 30.877 | 31.778 | 0.901 |
| Flatiron | 433 | 9.226 | 10.126 | 0.901 |

The actual totals include local background demand and all 400 event requests. The model receives correct event metadata but predicts taxi demand using its saved learned uplift, rather than equating attendance to requests. Its sampled hourly increases at offsets −1 through +4 hours are approximately 0.979, 0.901, 1.113, 2.386, 2.440 and 1.902 requests, confined to the respective event zone. Thus complete metadata produces a much smaller expected pickup response than this deliberately injected surge. The built-in response did not increase event service in either run. Midtown serves the same 12 event request IDs; Flatiron loses nine previously served event request IDs and gains nine others, leaving the total at 42. This evaluates the unchanged learned forecast plus greedy controller; it does not measure the controller's potential with an exact 400-request event forecast, which was explicitly not selected.

### Completed validation

- Independently reconstructed every all-zone hourly aware forecast as the preserved normal forecast plus the saved additive event table at attendance 4,000 and scale 0.10. Other zones/hours are unchanged. Verified scheduled event attendance in the actual forecast logs.
- Verified identical request-file hashes, background source records, fleet, initial state, traffic, seed and controller settings. Only event schedule disclosure and its explicit scale differ. All aware completed trips before 16:00 match the reference, before the first learned event uplift enters the planning horizon.
- Direct raw request counts reconcile with overall, background and event service. Hourly served/rejected totals sum to each daily cohort; daily percentages use demand weighting. Verified the generated Plotly service, rejection-count and hourly forecast arrays against the exported metrics. Nine charts generated successfully.
- Preservation checks passed for all 100 tracked files in the nine established baselines, both old calibration dashboards, all 28 tracked unaware event-result files, and model/input hashes. Archived unaware cohort summaries match the first three cases in the updated dashboard exactly.
- Browser visual inspection remains unavailable for local file navigation; numerical exports and chart data have been validated. The updated dashboard is `dashboard/index.html`; the prior event dashboard remains available under `preserved_unannounced_2026-12-08/dashboard/index.html`.

## Gaussian event-injection comparison — 2026-12-08

User requested replacing the two built-in event-uplift XGBoost results with Gaussian forecasts of the same event-injected demand. The previous dashboard and builder are archived in `archived_event_aware_xgboost/`; its hash manifest protects 56 files from the four completed event runs. No historical raw results are deleted, but the two event-aware XGBoost runs are excluded from active charts and exports.

Settings: Gaussian oracle of actual future loaded OD demand, including the 400 event requests, with relative noise mean 0, standard deviation 0.2, seed 0, clipped at zero. Output scale 1.0 because the source request stream is already the 10% sample. Demand files, fleet, initial state, traffic, wait constraints, repositioning and scoring parameters are unchanged. The Gaussian forecaster also changes destination information and forecasts outside the event period; comparison with unaware XGBoost does not isolate awareness alone.

Configurations: `scenarios/constant_config_gaussian.yaml`, `scenarios/events_gaussian.csv` and its YAML mirror. Provenance: `events/gaussian_run_manifest.json`. Existing Gaussian forecast tests: 16 passed. Status: both simulations completed; active dashboard and exports rebuilt with Gaussian replacing the two discarded event-aware XGBoost results.

### Gaussian results

| Metric | Midtown Gaussian | Flatiron Gaussian |
| --- | ---: | ---: |
| Event served / 400 | 10 | 28 |
| Event service | 2.50% | 7.00% |
| Event rejected | 390 | 372 |
| Mean served-event pickup wait | 7.78 min | 7.78 min |
| P95 served-event pickup wait | 7.94 min | 7.97 min |
| Background served / 19,043 | 18,254 | 18,246 |
| Background service | 95.86% | 95.81% |
| Background change versus no-event Gaussian | −9 | −17 |
| Total served / 19,443 | 18,264 | 18,274 |
| Overall service | 93.94% | 93.99% |
| Simulation wall time | 4m 55s | 5m 55s |
| Including initialization/evaluation | 5m 05s | 6m 06s |

The same-model no-event Gaussian reference served 18,263 of 19,043 requests (95.90%). The no-event XGBoost reference remains 98.72%; switching forecasters changes background service even without an event. Relative to the original unaware XGBoost event cases, Gaussian serves two fewer Midtown event customers (−0.50 percentage points) and 14 fewer Flatiron event customers (−3.50 percentage points).

### Forecast and controller interpretation

At 18:00, Gaussian predicts 453.834 Midtown pickups for the next hour versus 475 actual (background plus 400 event); Flatiron predicts 449.792 versus 433 actual. Unaware XGBoost predicts 30.877 and 9.226, respectively. The injected event is present in Gaussian truth and is forecast at the appropriate scale. This is not another weak event-uplift forecast.

Accurate demand forecasts did not improve event service under the unchanged greedy controller. The move logs show zero instructions into Midtown from 17:00 through 18:00 inclusive despite the predicted surge. This merits controller investigation; it does not establish that forecasting the event is intrinsically unhelpful. The current greedy policy reserves supply against weighted forecast request counts over the entire horizon and chooses feasible moves by travel-time ordering. Controller changes were outside this run and were not made. Counts alone also do not establish fleet readiness at the event node or completed repositioning.

### Validation and dashboard

- Reconstructed every logged Gaussian query's actual OD matrix from the original request file, with FleetPy's 30-second rounding and loading rules. Reproduced seeded noisy departure and destination counts and verified that the controller consumed each logged forecast total.
- Gaussian completed trips before 17:00 match the preserved no-event Gaussian run within 0.03 seconds. The two unaware XGBoost runs continue to match their own pre-event reference.
- Raw service counts, hourly cohort sums and demand-weighted percentages reconcile. The nine generated charts' service, rejection and hourly/rolling forecast arrays were checked against their exported data.
- Preserved snapshot, both old calibration dashboards, all 100 tracked raw baseline files and all 56 tracked prior event-result files match their hashes. Original unaware event cohort metrics remain unchanged. Input/model hashes also match.
- The active run list contains only no-event XGBoost, the two unaware XGBoost event cases and the two Gaussian event cases. Discarded event-aware XGBoost runs are excluded from active metrics, plots and exports.
- Dashboard: `dashboard/index.html`. Forecast exports: `forecast_event_comparison.csv`, `forecast_zone_hourly.csv`, `forecast_rolling.csv`. Hourly forecasts select one hour-start 60-minute window; overlapping decision windows are displayed separately and never summed.
- Browser visual inspection remains unavailable for local file navigation; chart data and numerical exports have been validated.

## PavoneFCV2 / HiGHS benchmark — 2026-12-08

User authorized path 2: adapt PavoneFCV2's optimizer to SciPy/HiGHS and test the same events. Added a separately registered `PavoneFCV2HiGHS` policy; existing Gurobi/Cplex paths remain unchanged. The new backend minimizes total travel time with nonnegative integer OD movements, original zonal balance inequalities and outbound counts bounded by currently idle vehicles. No slack, target rescaling changes, extra travel-horizon restrictions or event-specific priority were introduced. Existing Pavone assignment and unlocked-stop behavior are retained; this is a native-policy comparison, not only a solver comparison with greedy's custom booking waypoint cancellation.

Four tests passed: optimum against exhaustive enumeration on a small network, a fractional-deficit infeasibility case, idle-cap infeasibility and zero-movement optimum. First 30 live decisions yielded 23 infeasible and seven optimal solves. Integer balance bounds alone prove infeasibility in 16 of those decisions. Infeasible/non-optimal decisions issue no moves, matching original Pavone behavior; changing these requirements would be a substantive policy decision requiring user agreement.

Both full-day event runs completed with identical source demand, 400 vehicles, Gaussian noise and scale, initial state, traffic, simulation seed, 480-second wait, 15-minute decisions and 60-minute horizon. Prior dashboard and result hashes are preserved in `preserved_pre_pavone/`. Configurations are `scenarios/constant_config_pavone_highs.yaml` and `scenarios/events_pavone_highs.csv` (with YAML mirror). Input/code provenance is in `events/pavone_run_manifest.json`. Per-decision solver status, per-zone balance inputs and assigned moves are logged to `4-0_pavone_*.csv`.

### Completed outcomes

| Metric | Midtown greedy + Gaussian | Midtown Pavone + Gaussian | Flatiron greedy + Gaussian | Flatiron Pavone + Gaussian |
| --- | ---: | ---: | ---: | ---: |
| Event served / 400 | 10 | 9 | 28 | 14 |
| Event service | 2.50% | 2.25% | 7.00% | 3.50% |
| Background served / 19,043 | 18,254 | 16,389 | 18,246 | 16,414 |
| Background service | 95.86% | 86.06% | 95.81% | 86.19% |
| Overall served / 19,443 | 18,264 | 16,398 | 18,274 | 16,428 |
| Overall service | 93.94% | 84.34% | 93.99% | 84.49% |
| Mean served-event wait | 7.78 min | 7.79 min | 7.78 min | 7.72 min |
| P95 served-event wait | 7.94 min | 7.93 min | 7.97 min | 7.98 min |

Each Pavone run has seven optimal decisions and 89 infeasible decisions, with zero time-limit terminations. All 64 decisions during the 08:00–24:00 scoring window are infeasible. Midtown issued 361 movement instructions during warm-up and none during scoring. Thus this is a successful solver integration but not a useful event-response policy in its unchanged hard-constraint form. Event service fell by one customer in Midtown and 14 in Flatiron versus greedy Gaussian; background service also declined substantially.

Midtown simulation wall time: 7m 10s, or 7m 23s including initialization/evaluation. Flatiron: 7m 41s, or 7m 55s including initialization/evaluation.

### Why the strict formulation fails

At 17:30, Midtown's balance constraint requires approximately 409.61 net inbound vehicles, but only 139 vehicles are idle across the full network. The global integer transport problem cannot meet that requirement, so the native fallback makes no movements. Separately, fractional balance values can become infeasible under integer movement counts even when their unrounded sums appear feasible: at simulation start, the sum of rounded-up net-inflow lower bounds is +11, whereas net inflow summed across a closed network must equal zero.

This is not a Gurobi licensing or HiGHS execution failure: the backend finds validated optimal flows when feasible and reports mathematically incompatible requirements as infeasible. A policy that permits partial balance fulfillment (for example, penalized unmet-target slack) would be a substantive change requiring user agreement; it has not been implemented or run. No performance benefit should be inferred from this unchanged-policy benchmark.

### Completed validation and artifacts

- Four backend tests passed, including exact objective comparison against exhaustive enumeration and infeasible instances. The commercial solver is never invoked by the new policy.
- Independently reconstructed all Gaussian OD truth and seeded outputs. Hourly Gaussian forecasts match greedy exactly for each venue; only the controller and its native assignment behavior change.
- For every optimal decision, verified assigned movements equal planned movements, outbound movements do not exceed idle supply, and realized OD counts satisfy logged balance inequalities. Non-optimal decisions assign no movements. Moving occupancy remains at most one passenger.
- Raw totals reconcile with hourly cohorts and weighted service percentages. Ten chart data sets, including solver outcomes and service/forecast values, were checked against exports.
- All 100 tracked raw baseline files, both historical calibration dashboards, all 84 tracked pre-Pavone event-result files, and code/input provenance hashes passed preservation checks. Existing five-case cohort metrics remain unchanged.
- Active dashboard: `dashboard/index.html`; per-decision solver export: `dashboard/pavone_solver_decisions.csv`. The two new cases are added alongside prior comparisons. Browser visual inspection of local files remains unavailable; numerical exports and chart data have been checked.

## Midtown greedy / three-hour horizon — 2026-12-08

User requested one additional Midtown greedy run with planning horizon three hours. Reused the exact event-injected demand file and changed only `op_repo_horizons` from `[0,3600]` to `[0,10800]`. All Gaussian settings, forecast seed, simulation seed, 400 taxis, initial fleet state, traffic, service constraints, warm-up/scoring windows and 15-minute decision cadence remain fixed.

This native greedy parameter couples forecast lookahead, zonal reserve demand and maximum allowed move travel time. The experiment changes all three; it is not an isolated advance-notice test. Gaussian noise is keyed by the query interval, so keeping seed 0 does not preserve the same draws when the interval changes. Three-hour counts will be exported separately rather than mislabeled as hourly predictions. Prior dashboard, analysis and raw result hashes are preserved in `preserved_pre_greedy_3h/`.

Configuration: `scenarios/constant_config_greedy_3h.yaml` and `scenarios/event_midtown_greedy_3h.csv`. Provenance: `events/greedy_3h_run_manifest.json`. Status: completed and added as a dedicated comparison in the existing dashboard.

### Results

| Metric | 60-minute horizon | 180-minute horizon |
| --- | ---: | ---: |
| Event served / 400 | 10 | 4 |
| Event service | 2.50% | 1.00% |
| Event rejected | 390 | 396 |
| Mean served-event pickup wait | 7.78 min | 7.71 min |
| P95 served-event pickup wait | 7.94 min | 7.83 min |
| Background served / 19,043 | 18,254 | 17,590 |
| Background service | 95.86% | 92.37% |
| Total served / 19,443 | 18,264 | 17,594 |
| Overall service | 93.94% | 90.49% |
| Repositioning instructions into Midtown, 15:00–18:00 inclusive | 0 | 0 |

The three-hour horizon serves six fewer event customers and 664 fewer background customers (670 fewer overall). There is no service improvement in this single-seed comparison. Wait statistics describe only the four served event customers, so their slightly lower waits should not be interpreted as improved access.

At 15:15, the three-hour forecast predicts about 478 Midtown requests versus 469 actual over that window. At 15:30, it predicts 587.82 versus 588 actual, including all 400 injected requests. Advance visibility therefore works, but does not translate into prepositioning into Midtown. This supports investigating the reserve and movement-priority logic rather than extending lookahead alone. It does not isolate the effects of lookahead from reserve targets, travel allowance or changed interval-keyed noise.

Simulation wall time was 7m 18s, or 7m 35s including initialization/evaluation. Scoring vehicle distance was approximately 62,688 km versus 65,636 km at 60 minutes; lower driving occurred alongside lower service and is not an efficiency gain by itself.

### Validation

- Actual run configurations differ only in scenario name and `op_repo_horizons`. Identical source request file, fleet, placement, traffic, seeds, constraints and cadence verified.
- Independently reconstructed every three-hour forecast OD matrix and seeded Gaussian output, and verified the controller consumed the logged forecast totals. All query intervals span exactly 10,800 seconds.
- Confirmed all 19,443 scored requests, including the same 400 event IDs. Service accounting, hourly weighted totals and plotted horizon comparisons reconcile with raw results. Moving occupancy remains at most one passenger.
- All 100 tracked raw baseline files, 112 prior event-result files, both historical calibration dashboards and provenance hashes passed preservation checks. Original seven-case cohort metrics remain unchanged. Twelve chart data sets validated.
- Dedicated comparison: dashboard anchor `#horizon`. Exports: `horizon_comparison.csv`, `horizon_180min_hourly_service.csv`, `horizon_180min_forecasts.csv`. Three-hour forecast snapshots are explicitly distinguished from hourly demand predictions. The old dashboard is archived under `preserved_pre_greedy_3h/`.
- Local browser visual inspection remains unavailable; numerical exports and chart data were validated.

## Responsive repositioning comparison — 2026-12-09

User authorized a separate improved policy and reasonable static parameter changes. Implemented `ResponsiveZoneRepositioning` without modifying greedy or Pavone behavior. Initial trial keeps 400 taxis, the Gaussian oracle (relative mean 0, std 0.2, seed 0, scale 1), identical demand files/initial state/traffic/service constraints, 60-minute lookahead, 15-minute decisions and unlocked commitments.

Algorithm: query four disjoint 15-minute forecast bins. Per-zone raw concurrent-vehicle need is its peak bin count × service-cycle/bin duration; initial service-cycle approximation is 15 minutes. Cap the sum of targets to known fleet availability within the horizon, allocate integer targets by largest remainder, and avoid distributing unused fleet under light demand. Donors protect 50% of the first bin's estimated need, plus their fleet-budgeted target. Only currently idle vehicles may move. Repeatedly choose the largest actionable remaining shortage, then the nearest donor. Arrival must be within 60 minutes and no later than the forecast peak bin start plus the 480-second customer wait allowance. A one-vehicle shortage deadband suppresses small balancing moves. Partial fulfillment is allowed without a feasibility requirement to cover all zones. Known current-plan arrivals count once; forecast trip destinations are not treated as extra fleet supply. Optional repositioning waypoints remain cancellable by customer bookings as in greedy.

No event metadata, venue IDs, injected counts or manually specified event times enter the controller. The Gaussian oracle supplies future demand, including the event. Non-overlapping bin queries use different Gaussian RNG keys from the one-hour greedy query despite the fixed seed; this is a controller/forecast-query comparison, not a replay with identical noise draws. Parameters are explicit in `scenarios/constant_config_responsive.yaml`. Inputs/code hashes: `events/responsive_run_manifest.json`. Prior results/dashboard are preserved in `preserved_pre_responsive/`.

Eight targeted tests passed: fleet-budget/integer allocation, light-demand behavior, shortage-before-distance priority, reserve/idle caps, peak deadline rejection, future-peak preparation, zero demand and no reuse of incoming supply as relay donors. Both event runs completed and the comparison is added at dashboard anchor `#responsive`.

### Completed results

| Metric | Midtown greedy | Midtown responsive | Flatiron greedy | Flatiron responsive |
| --- | ---: | ---: | ---: | ---: |
| Event served / 400 | 10 | 78 | 28 | 76 |
| Event service | 2.50% | 19.50% | 7.00% | 19.00% |
| Event rejected | 390 | 322 | 372 | 324 |
| Mean served-event wait | 7.78 min | 3.56 min | 7.78 min | 4.03 min |
| P95 served-event wait | 7.94 min | 7.95 min | 7.97 min | 7.94 min |
| Background served / 19,043 | 18,254 | 18,954 | 18,246 | 18,959 |
| Background service | 95.86% | 99.53% | 95.81% | 99.56% |
| Background service 18:00–20:00 | 89.02% | 97.76% | 88.85% | 97.89% |
| Overall served / 19,443 | 18,264 | 19,032 | 18,274 | 19,035 |
| Overall service | 93.94% | 97.89% | 93.99% | 97.90% |
| Scoring vehicle km | 65,636 | 69,651 | 65,674 | 69,676 |
| Scoring empty-distance share | 19.29% | 20.77% | 19.30% | 20.78% |
| Instructions into event zone, 17:00–18:00 inclusive | 0 | 236 | 0 | 209 |

Responsive serves 68 additional event customers and 700 additional background customers in Midtown (768 total gain), and 48 additional event customers and 713 additional background customers in Flatiron (761 total gain). There is no aggregate background-service sacrifice in these two runs, including the 18:00–20:00 period. Distance rises about 6.1%, and empty-distance share rises about 1.5 percentage points. Means and percentiles describe different served cohorts; the mean-wait reduction is not a matched-passenger causal estimate.

At 17:15 the policy dispatched 93 movements toward each venue, then continued recalculating targets. There were 65 distinct vehicles recorded arriving by repositioning at the Midtown representative node during 17:00–18:00 exclusive, and 47 at Flatiron. Instruction counts exceed arrivals because they can include repeated vehicles, interrupted movements and movements still in progress; arrival counts do not establish continued idle availability until the event. Both runs have 4,255 whole-day dispatch instructions.

### Interpretation and limits

The new policy converts advance forecast information into actual staging and improves both event and background service on this day/seed. It handles the original reserve, priority and all-or-nothing limitations without a commercial solver or event-specific exceptions. It still rejects 80.5% of Midtown event requests and 81.0% of Flatiron event requests. This is a meaningful first improvement, not a complete surge solution or proof of optimal fleet use. Remaining candidates for separate tests include faster decisions, service-cycle calibration and selective movement commitments; no follow-up tuning was performed after seeing these outcomes.

Forecast settings, fleet and service constraints match greedy, but the disjoint-bin forecast queries change noise realizations. No ablation separates reserve/target/priority/query effects, and no multi-seed or held-out-day robustness claim is made. Destinations and trip mixes still differ by venue. Gaussian remains an oracle-based benchmark using actual future demand rather than a deployable predictor. Parameters were shared between locations and selected before evaluating results.

Midtown wall time: simulation 9m 55s, total 10m 08s including initialization/evaluation. Flatiron: simulation 9m 49s, total 10m 04s. Runs executed concurrently, so timings are not an isolated compute-cost comparison against earlier sequential runs.

### Validation and delivered artifacts

- Reconstructed all logged disjoint-bin OD truth and seeded Gaussian outputs; summed only the four non-overlapping bins to match each controller decision's 60-minute total. Venue actual demand matches the baseline window exactly.
- Independently recomputed live integer fleet-budget targets and 50% reserves from the forecast logs. Validated idle/donor caps, target budgets, actual assigned counts, no duplicate vehicle assignment per decision and estimated arrival deadlines. Actual moving occupancy never exceeds one passenger.
- Both responsive cases' completed request IDs and pickup/drop-off times match before 17:00, before either event enters lookahead. All 19,443 scored requests are present per run, including the same 400 event IDs; served waits are within 480 seconds, and raw/hourly/cohort/minute totals reconcile.
- Preservation checks passed for all 128 prior event-result files, 100 raw baseline files, both old calibration dashboards, prior numerical dashboard exports and all 12 prior chart data sets. Four new charts are validated against the independent exports. Code/input hashes match the run manifest.
- Policy source: `FleetPy/src/fleetctrl/repositioning/ResponsiveZoneRepositioning.py` and `responsive_policy.py`. Static settings: `scenarios/constant_config_responsive.yaml`. Tests: `evaluation/scripts/test_responsive_repositioning.py`.
- New companion builder: `build_responsive_dashboard.py`; exports: `dashboard/responsive_metrics.json`, `responsive_summary.csv`, `responsive_hourly.csv`, `responsive_forecast_venue.csv`. The comparison JSON excludes redundant full baseline forecast logs and is approximately 163 KB. Prior result summaries are not overwritten.
- Browser visual inspection of local files remains unavailable; numerical exports and chart data were validated. The self-contained dashboard retains all previous sections, with the responsive comparison first.

## Rolling-hour fairness — 2026-12-09

User selected rolling 60-minute zone service comparisons and a five-percentage-point maximum projected donor loss versus the responsive reference. Added a separate `FairResponsiveZoneRepositioning` policy that starts with a shadow responsive plan on the same current fleet state and forecasts, then transfers unused idle capacity toward lower projected coverage. Demand volume breaks ties. A transfer must preserve each donor's shadow-reference projected service minus five points and yield at least two projected customer gains per projected customer lost. Known planned availability is distributed across the four bins; a static 15-minute service cycle estimates potential service, rather than treating every available car as immediately free for the whole hour. Near-term reserves and peak arrival deadlines remain. No saved future baseline service outcomes are read by the controller.

The five-point rule is a planning constraint, not an actual-service guarantee. Full trajectories can differ through bookings, traffic, return flows, interrupted repositioning and model error. Actual losses are explicitly measured over all 61 overlapping one-hour request windows starting every 15 minutes from 08:00 to 23:00. All positive-demand zones are included; zero-demand rates are undefined. Small samples can produce large percentage-point jumps from one changed outcome. A separate >=20-request view is reported without exempting sparse zones from the audit. Windows overlap and are not independent samples.

Eight targeted tests passed. Both full-day runs completed with identical Gaussian bins/noise to the responsive reference. Every logged projected floor and aggregate 2:1 gain/loss check passed. Results:

| Metric | Midtown responsive | Midtown coverage-first fair | Flatiron responsive | Flatiron coverage-first fair |
| --- | ---: | ---: | ---: | ---: |
| Event customers served / 400 | 78 | 88 | 76 | 83 |
| Event service | 19.50% | 22.00% | 19.00% | 20.75% |
| Background served | 18,954 | 18,965 | 18,959 | 18,970 |
| 18–19 event-zone service (all requests) | 30.74% | 32.63% | 25.17% | 26.56% |
| 18–19 other-zone pooled service | 96.44% | 96.76% | 96.41% | 96.72% |
| 18–19 demand-weighted zone service SD | 28.53 pp | 27.73 pp | 29.87 pp | 29.29 pp |

There are actual drops above five points in 19/3,408 Midtown zone-window pairs (one with >=20 requests), and 16/3,408 Flatiron pairs (three with >=20 requests). Largest actual drop is 25 points in both runs. Thus the planning guard works as coded but the actual five-point bound is not universally achieved; nearly uniform realized service is also not achieved. Maximum logged projected loss is about 4.97 points.

Configurations: `scenarios/constant_config_fair.yaml`, `scenarios/events_fair.csv`. Input/code manifest: `events/fair_run_manifest.json`. Raw logs: `4-0_fair_responsive_*.csv`. Companion dashboard builder: `build_fair_dashboard.py`. Exports: `fair_metrics.json`, `fair_summary.csv`, `fair_hourly.csv`, `fair_rolling_zones.csv`, `fair_actual_drop_violations.csv`. Prior dashboard/results preserved in `preserved_pre_fair/`.

### Magnitude-weighted refinement

The coverage-first trial improved service modestly but its planner can favor tiny zero-coverage forecast pockets over a much larger surge. To better match the requested magnitude-sensitive objective, added `MagnitudeFairZoneRepositioning`, ranking destinations by `forecast requests × (1 − projected service fraction)^2`. It retains the same shadow reference, donor floor, 2:1 projected gain requirement, reserves, deadlines and physical idle limits. This is not an exact max-min optimizer; it explicitly weights service shortfalls by demand magnitude.

Both policies remain separate and preserved. Ten tests passed for the refinement, including a constructed case where coverage-first gives the extra car to a small pocket while magnitude-weighted sends it to the large surge without donor service loss. The two magnitude-weighted event runs completed. Configurations: `scenarios/constant_config_magnitude_fair.yaml`, `scenarios/events_magnitude_fair.csv`; provenance: `events/magnitude_fair_run_manifest.json`. The prior 23-chart dashboard and all completed results are preserved in `preserved_pre_magnitude_fair/`.

### Magnitude-weighted results

| Metric | Midtown responsive | Midtown magnitude fair | Flatiron responsive | Flatiron magnitude fair |
| --- | ---: | ---: | ---: | ---: |
| Event served / 400 | 78 | 91 | 76 | 85 |
| Event service | 19.50% | 22.75% | 19.00% | 21.25% |
| Background served / 19,043 | 18,954 | 18,962 | 18,959 | 18,970 |
| Background service | 99.53% | 99.57% | 99.56% | 99.62% |
| Overall served / 19,443 | 19,032 | 19,053 | 19,035 | 19,055 |
| Mean served-event wait | 3.56 min | 3.78 min | 4.03 min | 3.96 min |
| Scoring vehicle km | 69,651 | 70,362 | 69,676 | 70,357 |
| 18–19 event-zone service, all requests | 30.74% | 33.26% | 25.17% | 27.25% |
| 18–19 other zones pooled | 96.44% | 96.70% | 96.41% | 96.78% |
| 18–19 weighted zone service SD | 28.53 pp | 27.84 pp | 29.87 pp | 29.07 pp |
| 18–19 unweighted zone service P10 | 90.09% | 84.35% | 85.72% | 84.62% |

Event gains versus responsive are 13 Midtown and nine Flatiron customers, with eight and 11 additional background customers, respectively. Versus coverage-first, magnitude weighting adds three Midtown and two Flatiron event customers. Scoring distance increases about 1% versus responsive. Mean waits compare different served cohorts. Magnitude weighting does not dominate every fairness measure: Midtown weighted SD is slightly worse than the coverage-first trial (27.84 versus 27.73), and the event-hour unweighted lower tail is worse than responsive in both locations. Thus neither fairness trial achieves roughly uniform realized zone service, and improved weighted disparity alone must not be presented as universal equity improvement.

All logged projected losses stay below five points (maximum about 4.96), with the 2:1 projected gain/loss rule satisfied. Actual drops above five points occur in 28/3,408 Midtown zone-window pairs and 17/3,408 Flatiron pairs. Seven and four of those pairs, respectively, have at least 20 requests. The maximum actual drop is 100 points in one-request windows (the same single missed Inwood request appears in overlapping windows). A non-sparse example is East Chelsea in the Flatiron run: 37/37 reference requests versus 33/37 fair requests during 17:45–18:45 and 18:00–19:00, a 10.81-point drop. This is not a hard realized five-point guarantee; the user-selected bound is enforced on the planning projection and measured separately in outcomes. No losses are hidden by the >=20-request secondary view.

There are 230 Midtown-directed instructions during 17:00–18:00 inclusive (236 reference) and 73 distinct repositioning arrivals at its representative node before 18:00 (65 reference). Flatiron has 204 instructions (209 reference) and 51 such arrivals (47 reference). Fewer instructions can coexist with more arrivals; raw instruction volume is not a substitute for effective staging. No event-specific routing or service admission rules were added.

Simulation wall time: Midtown 8m 02s (8m 13s including initialization/evaluation), Flatiron 7m 56s (8m 09s including initialization/evaluation), running concurrently. These timings are not an isolated computation benchmark versus prior sequential runs.

### Validation and outcome

- Independently reconstructed all Gaussian truth and seeded predictions. Forecast logs match the responsive reference exactly, including query intervals, removing the previous query-noise confound.
- Validated all live projected floors and aggregate 2:1 gain/loss inequalities, physical idle limits, no duplicate vehicle assignment, estimated arrival deadlines and single-passenger occupancy. Neither controller reads future baseline outcomes.
- Recomputed every actual rolling zone-window demand, served count, percentage, exceedance and demand-weighted disparity from raw request results. Service counts and all displayed chart arrays reconcile.
- Code/input hashes, all 188 prior event-result files, 100 raw baseline files, historical dashboards and prior numerical exports passed preservation checks. Seven new chart data sets and all 23 predecessor chart data sets are validated and retained.
- Latest comparison anchor: `#magnitude_fair`. Companion builder: `build_magnitude_fair_dashboard.py`. Exports have `magnitude_fair_` prefixes, including rolling zone rates and all actual exceedances. The coverage-first trial remains at `#fair`; responsive remains at `#responsive`. The baseline policy/configuration has not been replaced globally.
- The implemented priorities provide incremental gains under a projected donor-loss guard. They do not yet meet the broader outcome goal of roughly equal realized zone rates. Stronger service-capacity/arrival modeling, closed-loop service feedback or movement commitment experiments require separate evaluation; the measured violations should not be described as protected outcomes. No multi-day or multi-seed generalization is claimed.
- Local browser visual inspection remains unavailable; numerical exports and chart data were checked.
