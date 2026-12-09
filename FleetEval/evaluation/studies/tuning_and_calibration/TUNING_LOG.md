# Fleet-size tuning and calibration

## Purpose

Establish unpooled, no-repositioning service performance before changing fleet size. Use static configuration files and preserve each run's resolved configuration and raw results.

## Fixed baseline assumptions

- Network: `Manhattan_2019_corrected`, using the same daily-mean traffic-factor approach as the established runs; select the factor file for the confirmed date.
- Fleet: initially 80 vehicles of existing type `single_user_vehtype`, with one passenger seat per vehicle. Requests cannot share a vehicle simultaneously. Retain the established `PoolingIRSOnly` immediate-insertion assignment controller.
- Maximum pickup wait: 480 seconds; minimum wait: zero.
- No forecast and no repositioning.
- Simulation time step: 30 seconds; boarding time: 30 seconds.
- Simulation seed: 0 for the initial run.
- Other assignment-objective and fare assumptions match the established Manhattan configuration.

Static common configuration: `scenarios/constant_config_unpooled.yaml`. It requires a scenario supplying the confirmed demand, traffic file, time window, and initialization choices before execution.

## Metric definitions

- Input demand: source-file requests in the scored interval, before FleetPy filtering.
- Eligible demand: requests actually loaded for that interval; report exclusions such as identical origin/destination nodes separately.
- Customers served: scored requests with a recorded completed drop-off, including any completion after the request cutoff.
- Percent served: completed / eligible demand × 100; also report completed / input demand × 100.
- Average pickup wait: pickup time minus request time, among completed scored requests. Also report median and 95th percentile.
- Customer drop-out: report explicit rejections and other unserved/unfinished requests separately. `BasicRequest` does not establish a separately calibrated patience/abandonment model, so do not label all unserved requests as observed voluntary abandonment.
- Warm-up: if selected, simulate preceding requests and exclude them from the scored cohort; retain their effect on fleet state.

## Run 001 — initial 80-vehicle baseline

Status: completed and validated (2026-12-08).

Confirmed: 80 single-seat vehicles, maximum wait 480 seconds, no pooling, no forecast, no repositioning, uniform initial placement.

Confirmed run settings:

- Demand: Monday 2018-11-12, full file `2018-11-12.csv`.
- Simulation: 00:00–24:00; warm-up: 00:00–08:00; scored cohort: 08:00–24:00 (end exclusive, includes 23:59).
- Traffic: `2018-11-12_mean_tt_factor_hourly.csv` (constant Monday daily-mean factor).
- Exact balanced initialization: 46 zones have one vehicle, 17 have two; extra zones selected with Python Random seed 0. Vehicles start idle at zone representative nodes. The fleet then evolves naturally throughout warm-up; it is not reset at 08:00.
- Initialization: `initialization/fleet80_uniform_zones_seed0/final_state.csv`; allocation crosswalk stored alongside.
- Static scenario settings: `scenarios/monday_full_fleet80.yaml`; identical two-column `scenarios/monday_full_fleet80.csv` is used as the entry point because FleetPy's current scenario-list YAML loader fails before simulation. Shared settings remain in the static constant YAML.
- Results destination: `results/monday_full_unpooled_fleet80_seed0`.

Results: see the measured results below and `results/monday_full_unpooled_fleet80_seed0/calibration_summary.json`.

Conclusion: see the measured findings below. Keep service constraints and input demand fixed when comparing subsequent fleet sizes.

## Execution notes

- Initial scenario-YAML loading failed before simulation; switched to the existing supported CSV entry point without simulator changes.
- The first initialized attempt failed before processing requests because pandas upcast initial-state node IDs to floats when reading mixed numeric rows. Encoded full battery charge as integer `1` to keep the supplied numeric state rows integral. Preserved this attempt under `results/monday_full_unpooled_fleet80_seed0_failed_initialization`; it provides no performance evidence.
- Linked `FleetPy/studies/tuning_and_calibration` to this study, matching the established Manhattan study layout.
- Result extraction is reproducible with `summarize_fleet80.py`; it checks complete cohort accounting, one-passenger maximum occupancy, no repositioning, and the 80-vehicle initial allocation.

## Run 001 measured results

Scored requests: Monday 08:00–24:00 (end exclusive). Warm-up demand is excluded from these request metrics.

| Metric | Result |
|---|---:|
| Source / eligible demand | 190,522 |
| Same-node exclusions | 0 |
| Customers served (completed, including drain) | 6,338 |
| Percent served | 3.32665% |
| Explicitly rejected | 184,184 |
| Rejection / unserved rate | 96.67335% |
| Other unfinished | 0 |
| Mean pickup wait, completed requests | 439.92 s (7.33 min) |
| Median pickup wait, completed requests | 453.14 s (7.55 min) |
| 95th percentile pickup wait, completed requests | 477.63 s (7.96 min) |
| Maximum pickup wait, completed requests | 480.02 s |
| Mean onboard time, completed requests | 623.75 s (10.40 min) |

### Validation and scope

- All 190,522 scored request IDs exactly match eligible source requests. Completed + rejected + unfinished equals eligible demand.
- All 80 vehicles use the one-passenger vehicle type; maximum moving occupancy is one. No repositioning legs occurred.
- Initial placement covers all 63 zones: 46 zones with one vehicle, 17 with two. Warm-up evolves the fleet naturally, without an 08:00 reset.
- There are 1,357 stationary boarding-turnover legs recording two requests, with pickup and drop-off at the same node and zero driven distance. These are turnover bookkeeping, not shared travel.
- One completed request records a 480.02-second pickup wait, 0.02 seconds above the configured limit; all other completed waits are at most 480 seconds. Retain this small execution/rounding discrepancy explicitly rather than treating the limit as an exact observed maximum.
- The entire simulation (including warm-up and final drain) records 28,304.27 vehicle-km, including 2,933.50 empty km, and zero repositioning km. These vehicle-activity totals are not restricted to scoring hours.
- Existing assignments drained after the midnight request cutoff until next-day 01:02 (simulation time 90,120); no new requests were loaded after midnight. Request metrics include eventual completions for the scored request cohort.
- Runtime: initialization 34 seconds, simulation 4 minutes 13 seconds, standard evaluation 11 seconds.
- Average/median/percentile wait metrics apply only to completed requests. Rejection is unmet demand, not measured voluntary abandonment.

### Conclusions and next step

80 vehicles are severely insufficient for full Monday demand under this unpooled, eight-minute-wait service policy. Only 3.33% of scored requests complete, and served passengers typically wait close to the allowed maximum. This is a capacity-constrained reference point, not an acceptable service configuration.

Next proposed experiment: increase fleet size while holding the demand, scored window, traffic, seat capacity, service constraints, seed, and zone-balanced initialization rule fixed. Use a coarse fleet-size sweep to locate the service-rate transition, then refine near a chosen service target. No additional fleet sizes have been run.

### Reproduction

From `FleetEval/FleetPy`, use the existing `run_scenarios` Python function with `../evaluation/studies/tuning_and_calibration/scenarios/constant_config_unpooled.yaml` and `../evaluation/studies/tuning_and_calibration/scenarios/monday_full_fleet80.csv`, one simulation process, one CPU, evaluation enabled, and `keep_old=True`. This preserves existing results. Run `summarize_fleet80.py` with the fleetpy Python environment to regenerate the scored summary. The static scenario YAML mirrors the CSV entry point for review.

## Run 002 — 800-vehicle baseline

Status: ABORTED at user request; partial results are excluded from performance comparisons. Same Monday full demand, 00:00–08:00 warm-up and 08:00–24:00 scoring, traffic, service constraints, seed, no pooling, forecast or repositioning as Run 001. Initial allocation: 19 zones with 12 vehicles and 44 with 13, at the same zone representative nodes. Static settings: `scenarios/constant_config_unpooled_fleet800.yaml`. Results pending.

## Expanded dashboard validation

The analysis now checks identical scored request IDs, reconciled hourly and zone totals, fleet-time fractions summing to 100%, no shared moving occupancy, zero repositioning, exact zone-balanced fleet counts, and unchanged scenario settings other than fleet size and allocation. A known leg crossing a period boundary validates time clipping and proportional distance allocation. Synthetic request cases validate rejected versus unfinished requests, final-drain completion, and the served-only wait denominator.

For the 80-taxi baseline, scored-period idle time is 2.86234%, carrying time 81.63444%, empty driving 8.01934%, and boarding 7.48389%. Empty distance is approximately 8.50001% during scoring. Completed scored-cohort trips per vehicle-hour are 4.95156; 98.59577% of served customers waited more than five minutes. 104 scored requests completed after midnight.

## Change of experiment scale

At user request, Run 002 (full-demand 800 taxis) was aborted before completion because of runtime; SIGINT exited with status 130. Its partial results are excluded from calibration conclusions and the dashboard.

Replacement: a new reproducible 25% sample of Monday full demand (seed 1; no pre-existing 25% file), used identically by 20- and 200-taxi runs. These preserve the fleet-to-demand ratios of 80 and 800 taxis at full demand. Sampling manifest and hashes: `demand/monday_sample25_manifest.json`. All time, traffic and service assumptions remain fixed. Exact proportional scaling is not a guarantee of equal service rates because spatial coverage and discrete vehicles change. For 20 taxis, 20 seeded zones receive one vehicle and 43 start empty; for 200 taxis, 52 zones receive three and 11 receive four. All 63 zones remain in demand and evaluation.

Runs 003/004: completed and validated; measured results below.

## Runs 003/004 — completed 25% demand comparison

Both runs use 53,499 sampled daily requests, with the same 47,483 eligible request IDs scored during 08:00–24:00. Original source files remain unchanged.

| Metric | 20 taxis | 200 taxis |
|---|---:|---:|
| Customers served | 1,487 | 11,586 |
| Service rate | 3.13% | 24.40% |
| Rejected | 45,996 | 35,897 |
| Rejection rate | 96.87% | 75.60% |
| Other unfinished after drain | 0 | 0 |
| Mean pickup wait (minutes) | 7.13 | 6.97 |
| Median pickup wait (minutes) | 7.39 | 7.29 |
| 95th percentile wait (minutes) | 7.95 | 7.94 |
| Served customers waiting over 5 minutes | 97.11% | 94.97% |
| Scoring-period idle fleet time | 3.53% | 24.60% |
| Scoring-period empty distance share (boundary allocation approximate) | 14.07% | 13.94% |
| Completed scored requests per vehicle-hour | 4.65 | 3.62 |
| Completions after midnight | 25 | 146 |
| Simulation real time (seconds) | 41 | 207 |
| Initialization + simulation + evaluation (seconds) | 62 | 228 |

### Conclusions

- Increasing from 20 to 200 taxis serves 10,099 additional customers, a gain of 21.27 percentage points, or 56.11 additional completed customers per added taxi over the scored cohort.
- Ten times the fleet yields 7.79 times as many served customers. Per-vehicle productivity decreases from 4.65 to 3.62 completed scored requests per vehicle-hour.
- Waits among served customers remain close to the eight-minute limit. The mean improves by only 9.35 seconds, and p95 barely changes. More served customers does not yet imply good pickup service.
- The 200-taxi fleet has 24.60% idle time despite substantial rejection. Inspect the spatial/hourly availability mismatch and assignment behavior before attributing all remaining rejection solely to aggregate fleet size. The recorded no-vehicle reason is too broad to isolate those causes.
- Both runs have zero other unfinished requests after drain, maximum moving occupancy one, zero repositioning, and exactly matching demand cohorts. A few execution waits can exceed 480 seconds by hundredths of a second (maximum 200-taxi wait: 480.04 seconds).
- Scaling demand and fleet preserves their ratio, not exact performance. The 20-taxi sampled baseline serves 3.13%, compared with 3.33% in the original full-demand 80-taxi run. The original full-demand result is contextual, not the matched cohort for the new comparison.

### Dashboard and verification

All proposed metrics are included in `dashboard/index.html` and downloadable JSON/CSV exports. Hourly/zone metrics reconcile with overall results; period fleet-time fractions sum to 100%; configuration comparison permits only fleet size, initialization and scenario identifier to differ. Request IDs match the sampled source exactly. The dashboard is local and offline-capable. Interactive charts provide hourly demand/service, all-zone demand/service, fleet-time breakdowns, distance/productivity, wait distribution, onboard versus direct times, rejection reasons, marginal benefit and runtime.

Static files: `scenarios/constant_config_sample25_fleet20.yaml` and `scenarios/constant_config_sample25_fleet200.yaml`, with matching scenario YAMLs and supported CSV entry points. Full raw outputs remain under `results/monday_sample25_unpooled_fleet20_seed0` and `results/monday_sample25_unpooled_fleet200_seed0`.

Browser verification: local dashboard returned HTTP 200; summary values, all 63 zone labels, hourly plots, utilization charts and metric-download links rendered successfully. Navigation between summary and zone sections worked. The HTML embeds its plotting library for offline use.

## Run 005 — 500 taxis, 25% Monday demand

Status: completed and validated. User requested a fleet of 500 taxis before testing repositioning. Same sample seed 1, simulation seed 0, midnight–08:00 warm-up and 08:00–24:00 scoring as the 20/200-taxi runs. Maximum wait 480 seconds, one passenger seat, no pooling, forecast or repositioning. Initial placement: four zones have seven vehicles and 59 have eight, with seeded extras and the same representative nodes. Static YAML: `scenarios/constant_config_sample25_fleet500.yaml`. This is a total fleet of 500, not an additional 500 on top of the previous fleet. Repositioning remains deferred.

### Run 005 measured results

Same 47,483 scored request IDs as the 20- and 200-taxi runs.

| Metric | 200 taxis | 500 taxis |
|---|---:|---:|
| Customers served | 11,586 | 26,596 |
| Served percentage | 24.40% | 56.01% |
| Rejected | 35,897 | 20,887 |
| Rejection percentage | 75.60% | 43.99% |
| Other unfinished after drain | 0 | 0 |
| Average pickup wait (minutes) | 6.97 | 6.61 |
| 95th percentile pickup wait (minutes) | 7.94 | 7.92 |
| Served customers waiting over five minutes | 94.97% | 89.57% |
| Trips per vehicle-hour | 3.62 | 3.32 |
| Idle fleet time during scoring | 24.60% | 31.31% |
| Carrying time during scoring | 59.47% | 54.02% |
| Empty-distance share during scoring (approximate at boundaries) | 13.94% | 14.10% |

Runtime: initialization 12 seconds, simulation 505 seconds (8 minutes 25 seconds), evaluation 9 seconds; total measured phases 526 seconds (8 minutes 46 seconds). All request-cohort outcomes include eventual completion during final drain.

### Run 005 conclusions

- Adding 300 taxis serves 15,010 additional customers, increasing service rate by 31.61 percentage points. Marginal benefit is 50.03 completed scored-cohort requests per added taxi, versus 56.11 in the 20-to-200 increase.
- Mean served-customer pickup wait improves by 21.63 seconds, while p95 remains near eight minutes. Wait metrics describe completed customers only.
- Service remains incomplete despite scoring-period idle fleet time of 31.31%. This supports a controlled repositioning experiment, while the broad no-vehicle rejection reason cannot establish spatial imbalance as the sole cause.
- The updated dashboard retains all three matched-demand fleet sizes. Counts reconcile overall, hourly and by zone; fleet-time fractions sum to 100%; moving occupancy is at most one and repositioning is zero. Fixed configuration settings match across all three runs except fleet size, corresponding initial allocation and scenario identifier.
- The next proposed experiment is repositioning at a fixed fleet size, using the same sample and timing. No repositioning run or forecast configuration was created or executed in this step, per the user's instruction to defer it.

Results: `results/monday_sample25_unpooled_fleet500_seed0/calibration_summary.json`. Dashboard and exports: `dashboard/index.html` and adjacent CSV/JSON files.

## Run 006 — 1,000 taxis, 25% Monday demand

Status: completed and validated. Same 25% sample (seed 1), simulation seed 0, midnight–08:00 warm-up, 08:00–24:00 scoring, 480-second wait limit, and single-seat vehicles as the preceding runs. No forecast or repositioning. Initial allocation: eight zones with 15 taxis and 55 with 16, at the same representative nodes. Only fleet size and corresponding initial allocation change. Also examine hourly service rates against demand, physical idle time and the spatial distribution of idle vehicles.

### Hourly-service investigation while Run 006 executes

In the completed 500-taxi run, hourly service is not strictly monotone: 65.6% at 08:00, 69.1% at 11:00, 46.3% at 18:00, 38.4% at 22:00, and 47.6% at 23:00. Demand rises toward the evening peak, but cannot alone explain late deterioration: fleet idle time rises from approximately 25% around midday to 48.0% at 22:00 and 57.2% at 23:00.

Reconstructing idle intervals from active-leg gaps reconciles with all 16 hourly fleet-time totals. Washington Heights South accounts for 37.4 idle vehicle-hours at 08:00–09:00 and 98.1 at 23:00–24:00. Across the full day's completed request cohort (including warm-up and drain completions), that zone originates 52 served trips and receives 150; Washington Heights North originates 10 and receives 47. These are passenger-trip flows, not exact vehicle-stock balances, because empty pickup movements also transfer taxis.

The existing directed representative-node travel matrix gives approximately 35.0 minutes from Washington Heights South to Midtown Center and 39.2 from Washington Heights North. Those illustrative trips exceed the eight-minute pickup limit. This is evidence consistent with accumulated spatial imbalance in a fleet without repositioning; it does not isolate every rejection cause or establish dispatch eligibility for every idle taxi. The diagnostic dashboard will retain the demand-volume chart alongside service rates, physical idle time, idle locations and passenger flows.

Future repositioning design note (not implemented): if the same greedy policy is used, its movement feasibility check limits relocation travel time to its configured horizon. A 15-minute horizon would not permit these direct 35–39 minute representative trips to Midtown; choose and test the planning horizon explicitly rather than assuming frequent decisions alone solve long-distance imbalance.

### Run 006 measured results

All 47,483 scored request IDs match the earlier sampled runs.

| Metric | 500 taxis | 1,000 taxis |
|---|---:|---:|
| Customers served | 26,596 | 39,018 |
| Service rate | 56.01% | 82.17% |
| Rejected | 20,887 | 8,465 |
| Rejection rate | 43.99% | 17.83% |
| Other unfinished after drain | 0 | 0 |
| Mean wait (minutes) | 6.61 | 5.36 |
| 95th percentile wait (minutes) | 7.92 | 7.84 |
| Trips per vehicle-hour | 3.32 | 2.44 |
| Scoring-period idle time | 31.31% | 49.68% |
| Empty-distance share during scoring (boundary allocation approximate) | 14.10% | 13.68% |

Runtime: initialization 14 seconds, simulation 885 seconds (14 minutes 45 seconds), evaluation 5 seconds. Total measured phases: 904 seconds (15 minutes 4 seconds). There are 272 scored-cohort completions after midnight, included in service metrics. No other unfinished requests remain after drain.

### Run 006 hourly diagnosis

| Request hour | Demand | Completed | Service rate | Physical idle fleet time |
|---|---:|---:|---:|---:|
| 08:00–09:00 | 2,803 | 2,627 | 93.72% | 46.97% |
| 11:00–12:00 | 2,721 | 2,580 | 94.82% | 49.63% |
| 18:00–19:00 | 3,917 | 3,084 | 78.73% | 38.19% |
| 22:00–23:00 | 2,853 | 1,408 | 49.35% | 66.60% |
| 23:00–24:00 | 1,790 | 1,044 | 58.32% | 73.21% |

The pattern is not strictly monotone: service rebounds in the final hour as demand falls. Nevertheless, the late decline is pronounced even after the evening demand peak. At 22:00, demand is only slightly above 08:00 (2,853 versus 2,803), but service falls from 93.72% to 49.35%, while idle time rises from 46.97% to 66.60%. These are request-time cohorts with eventual drain completions, so midnight censoring does not explain the decline.

At 23:00–24:00, the top reconstructed idle locations in the 1,000-taxi run are Washington Heights South (138.0 idle vehicle-hours), East Harlem North (104.4), Manhattan Valley (83.8), Central Harlem North (74.6), and Hamilton Heights (68.4). Washington Heights South starts with 16 taxis and has 181 served destinations versus 52 served pickups across the full day, a net served passenger inflow of 129. Empty pickup movements mean this is not an exact stock balance, but it supports accumulated geographic imbalance. Idle gaps do not by themselves establish dispatch eligibility.

The candidate-search code filters vehicle positions by travel time within the remaining pickup window; an idle taxi far from an origin may not enter the candidate set. Representative routes from Washington Heights to Midtown take approximately 35–39 minutes, versus the configured eight-minute wait. The growing idle pool away from core demand is therefore a plausible contributor to late rejections. Aggregate fleet size and demand volume are not sufficient explanations on their own.

### Run 006 conclusions

Adding 500 taxis serves 12,422 additional customers, a gain of 26.16 percentage points, or 24.84 additional served customers per added taxi. This is below the previous 200-to-500 marginal benefit of 50.03. Mean pickup wait improves by 75.12 seconds, but the 95th percentile remains near eight minutes.

A controlled repositioning comparison at a fixed fleet size is supported by the spatial and temporal evidence. No repositioning or forecast was enabled in this run. Keep the same demand sample, service constraints and scored window for the next comparison, and choose a relocation horizon that can accommodate the intended movement distances.

Dashboard validation: all four configurations differ only in fleet composition, matching initial allocation and scenario identifier; request cohorts and overall/hourly/zonal counts reconcile; physical fleet-time percentages sum to 100%; idle-location reconstructions reconcile hour by hour; no shared moving occupancy or repositioning occurs. The generator requires completed simulation markers and excludes interrupted runs. Seven interactive plots and all data exports were generated. A refreshed visual inspection was blocked by the browser tool's policy for local file URLs; no new visual verification is claimed.

Artifacts: `dashboard/index.html`, `dashboard/metrics.json`, `dashboard/idle_zone_hourly.csv`, `dashboard/served_zone_flows.csv`, and `results/monday_sample25_unpooled_fleet1000_seed0/calibration_summary.json`.

## Runs 007/008 — 10% sample, 400 taxis, baseline versus greedy Gaussian repositioning

Status: completed and validated. User confirmed GreedyZoneRepositioning with 900-second decisions and horizon [0,3600], unlocked assignments, forecast weight 1.0; Gaussian relative noise mean 0, std 0.2, scale 1.0, forecast seed 0. Scale remains 1 because the oracle reads the already sampled demand. Both runs use the existing `2018-11-12_sample_10_1.csv`, identical initial state (41 zones with six taxis and 22 with seven), simulation seed 0, midnight–08:00 warm-up and 08:00–24:00 scoring, Monday mean traffic, one seat and 480-second maximum wait. Baseline has neither forecast nor repositioning. Gaussian is an oracle-based error benchmark, not an operational learned forecast. Both policies operate throughout warm-up; scoring excludes warm-up requests without resetting the fleet. Hourly forecast comparisons will use only on-the-hour 60-minute predictions, not sums of overlapping forecasts.

### Runs 007/008 measured results

The existing 10% sample contains 21,400 daily requests; 19,043 eligible requests are scored during 08:00–24:00. Both runs use identical request IDs and initial vehicle states.

| Metric | No repositioning | Greedy + Gaussian |
|---|---:|---:|
| Completed customers | 16,134 | 18,263 |
| Service rate | 84.72% | 95.90% |
| Rejected | 2,909 | 780 |
| Rejection rate | 15.28% | 4.10% |
| Other unfinished after drain | 0 | 0 |
| Mean pickup wait (minutes) | 4.82 | 3.43 |
| 95th percentile wait (minutes) | 7.78 | 7.55 |
| Served customers waiting over five minutes | 52.45% | 28.26% |
| Trips per vehicle-hour | 2.52 | 2.85 |
| Repositioning dispatches, whole simulation | 0 | 2,677 |
| Vehicle km during scoring | 56,039.46 | 65,631.30 |
| Empty km during scoring | 9,461.97 | 12,682.80 |
| Repositioning km during scoring | 0.00 | 3,249.39 |
| Empty-distance percentage during scoring | 16.88 | 19.32 |
| Idle fleet time during scoring | 45.79% | 36.74% |

Distance allocation at scoring boundaries is proportional to elapsed leg time. Empty km includes repositioning; total added km also includes extra passenger service and pickup travel, so it is not all repositioning overhead. Scoring-period repositioning dispatches: 1,904; whole-simulation dispatches: 2,677. Dispatches are instructions, not necessarily completed relocations, because passenger bookings can interrupt unlocked moves.

Runtime: baseline simulation 220 seconds (3 minutes 40 seconds), total phases 230 seconds; treatment simulation 395 seconds (6 minutes 35 seconds), total phases 406 seconds. Dashboard analysis time is excluded.

### Hourly outcomes

| Request hour | Demand | Baseline served | Greedy served |
|---|---:|---:|---:|
| 08:00–09:00 | 1,121 | 93.58% | 93.04% |
| 18:00–19:00 | 1,619 | 76.34% | 88.45% |
| 22:00–23:00 | 1,104 | 60.33% | 93.57% |
| 23:00–24:00 | 703 | 64.30% | 99.72% |

### Forecast quality and interpretation

Hourly-total MAE: 6.7602 requests; hourly-total WAPE: 0.5680%. Zone-hour MAE: 0.8904 requests; zone-hour WAPE: 4.7132%. All 16 hourly actual totals reconcile with the eligible source demand. Only the forecast issued on the hour for the following hour is selected; the intervening overlapping forecasts are not summed. Zone/hour export contains 1,008 rows.

The model is an oracle-based controlled-error benchmark, using actual future loaded demand plus independent relative Gaussian noise per directed OD cell, clipped nonnegative. It is not a learned operational predictor. The 0.2 standard deviation applies to OD-cell noise; aggregation cancels errors, so it does not imply 20% hourly-total error. Output scale stays 1.0 because the loaded demand is already a 10% sample.

### Conclusions

Greedy repositioning with the confirmed 60-minute horizon and Gaussian error model serves 2,129 extra customers, a gain of 11.18 percentage points. Rejections decrease by 73.19%. Mean served-customer wait improves by 83.65 seconds. The late-hour deterioration is substantially reduced: at 22:00, service increases from 60.33% to 93.57%, and at 23:00 from 64.30% to 99.72%. There is a small morning regression at 08:00, so benefits are not uniform across hours.

Scoring vehicle distance increases by 17.12%, with 3,249.39 km explicitly spent repositioning. Empty-distance share increases from 16.88% to 19.32%, while idle time falls from 45.79% to 36.74%. This is a service-versus-driving-cost tradeoff rather than a cost-free gain.

These outcomes support repositioning under this oracle-noise benchmark and do not establish generalization across days, seeds, or learned forecasts. The 10% baseline is the matched comparator; the earlier 25% results use a different request cohort and should not be used as the causal baseline for this treatment.

### Artifacts and validation

New dashboard: `dashboard_repositioning/index.html`, with eight interactive plots and CSV/JSON exports. The previous fleet-size dashboard is preserved. New configurations and both raw result directories remain under this study. Validation checks completed-run markers; exact source request IDs; unchanged common inputs; confirmed forecast/repositioning settings; identical balanced initial states and 400 single-seat vehicle types; moving occupancy at most one; baseline zero repositioning; hourly/zonal service accounting; physical idle reconstruction; separated repositioning activity; forecast selection without overlap double-counting; and source-demand totals. A boundary fixture validates repositioning time/distance classification. Plotly generation and data checks passed. Browser visual verification was not repeated because the browser tool previously blocked local file URLs; no new visual check is claimed.

## Run 009 — same 10% / 400-taxi treatment with saved median XGBoost

Status: completed and validated. User confirmed the existing saved median checkpoint and requested adding this run to the existing repositioning dashboard. Same request file, initial fleet, seed, traffic, warm-up/scoring windows, service constraints and greedy parameters (15-minute decisions, 60-minute horizon, weight 1, unlocked) as Gaussian. Forecast type changes to XGBoostDemandForecast, with start date 2018-11-12, output scale 0.10, destination smoothing 1.0 and seed 0. No event table is supplied. Destinations are estimated causally from observed requests; pickup predictions use calendar features. Saved metadata records zones only, not training dates, so held-out status cannot be established. Checkpoint hashes are recorded in `demand/xgboost_checkpoint_manifest.json`.

Runtime note: initial XGBoost initialization failed because the active fleetpy environment lacked xgboost and sklearn. No requests were processed. The failed directory is preserved with `_failed_missing_runtime`. Installed project-local pinned dependencies under `FleetEval/.runtime/xgboost` (xgboost 3.2.0 and scikit-learn 1.7.2, matching the project environment pins, plus joblib/threadpoolctl); no global environment was modified. Exact package pins are in `requirements_xgboost_runtime.txt`. Model loading and finite nonnegative predictions for all 63 zones passed preflight.

### Run 009 measured results

All three runs use the identical 19,043 scored request IDs. Original baseline and Gaussian results are reused unchanged.

| Metric | No repositioning | Gaussian + greedy | XGBoost median + greedy |
|---|---:|---:|---:|
| Completed customers | 16,134 | 18,263 | 18,800 |
| Service rate | 84.72% | 95.90% | 98.72% |
| Rejected | 2,909 | 780 | 243 |
| Rejection rate | 15.28% | 4.10% | 1.28% |
| Other unfinished after drain | 0 | 0 | 0 |
| Mean pickup wait (minutes) | 4.82 | 3.43 | 2.67 |
| 95th percentile wait (minutes) | 7.78 | 7.55 | 7.12 |
| Served customers waiting over five minutes | 52.45% | 28.26% | 17.03% |
| Trips per vehicle-hour | 2.52 | 2.85 | 2.94 |
| Whole-day reposition dispatches | 0 | 2,677 | 3,698 |
| Scoring vehicle km | 56,039.46 | 65,631.30 | 68,314.85 |
| Scoring reposition km | 0.00 | 3,249.39 | 4,923.43 |
| Scoring empty-distance percent | 16.88 | 19.32 | 20.16 |
| Scoring idle fleet time | 45.79% | 36.74% | 34.23% |

Successful XGBoost runtime: initialization 10 seconds, simulation 307 seconds (5 minutes 7 seconds), evaluation 1 second; total phases 318 seconds (5 minutes 18 seconds). This excludes dependency setup, failed initialization and dashboard generation.

### Forecast comparison

| Forecast metric | Gaussian | XGBoost median |
|---|---:|---:|
| Hourly-total MAE (requests) | 6.76 | 695.81 |
| Hourly-total WAPE | 0.57% | 58.46% |
| Zone-hour MAE (requests) | 0.89 | 11.28 |
| Zone-hour WAPE | 4.71% | 59.72% |

The XGBoost forecasts total 7,910.11 pickups versus 19,043 actual, and underpredict every scored hourly total. These are logged unscaled predictions multiplied once by 0.10, as the adapter applies for this 10% demand stream. Gaussian scale remains 1 because it already consumes sampled future demand. Each model's hour/zone actual totals reconcile exactly with the source demand. Each calendar hour is counted once; overlapping queries are not summed. XGBoost predictions may first be cached before the hour begins because the controller requests 60-minute horizons, but use only calendar/event features for pickup predictions.

### Conclusions and interpretation

XGBoost with the unchanged greedy controller serves 537 more customers than Gaussian, a gain of 2.82 percentage points; mean served wait improves by 45.71 seconds. Relative to no repositioning it serves 2,666 extra customers and gains 14.00 percentage points.

This improvement occurs despite much larger forecast errors. The greedy policy retains ceil(weight × forecast requests) as a zone's target supply. With weight 1 and a 60-minute horizon, systematic underprediction changes effective reserve targets and can release more vehicles for relocation. The treatment records more repositioning dispatches and 1,674.05 additional scoring-period reposition km than Gaussian. This supports a hypothesis of forecast/controller calibration interaction; the current runs do not isolate it from differences in spatial forecast shape or other model behavior. Higher end-to-end service does not establish superior forecast accuracy. A future calibration experiment could vary forecast scale and/or controller weight explicitly, rather than silently rescaling this run.

Model provenance: the user selected the existing saved median artifact. Metadata lists zones but does not record training dates; held-out status of 2018-11-12 is unverified. Model and metadata hashes are preserved. No training, hyperparameter changes or forecast recalibration were performed. No event table was supplied; the optional uplift artifact is inactive without events.

Boundary limitation: XGBoost can predict beyond midnight, whereas the Gaussian oracle is restricted to the loaded day and returns no future demand beyond the cutoff. The final overlapping planning horizons may therefore differ for this reason. Hourly forecast errors themselves use only 08:00–24:00. These are one-day, single-seed results.

### Dashboard and validation

Added XGBoost to the existing `dashboard_repositioning/index.html`; preserved the prior two runs. The same eight plots now include three policies, and both forecast models appear in hourly demand/error plots and accuracy tables. Exports identify each forecast model. Fixed common parameters, the saved median choice, 0.10 scale, full scored request-ID cohorts, 400 single-seat types, no shared moving occupancy, completed-run markers, overall/hourly/zonal accounting, physical idle-time reconstruction, and nonoverlapping forecast bins all passed checks. Existing Gaussian forecast-error metrics are unchanged. Plotly generation and HTML/data assertions passed. Browser visual QA was not repeated because local-file navigation was previously blocked by browser policy.

## Run 010 — XGBoost forecast multiplier ×2

Status: completed and validated. User requested multiplying the existing XGBoost forecast by two. Only op_forecast_scale changes, from 0.10 to 0.20 (10% sampling scale × calibration multiplier 2); request sampling remains 10%, fleet remains 400. Same saved median checkpoint and hashes, no events, initial fleet, traffic, seed, warm-up/scoring windows, service limits and greedy settings as Run 009. No retraining or controller-weight adjustment. Dashboard will retain both XGBoost scales as separate series. WAPE means Weighted Absolute Percentage Error: sum absolute errors / sum actual demand × 100. Positive uniform scaling changes magnitude but preserves hourly shape and Pearson correlation.

### Run 010 measured results

| Metric | Original XGBoost | XGBoost ×2 |
|---|---:|---:|
| Forecast total | 7,910.11 | 15,820.21 |
| Actual demand | 19,043 | 19,043 |
| Hourly-total WAPE | 58.46% | 16.92% |
| Zone-hour WAPE | 59.72% | 28.07% |
| Hourly shape correlation | 0.851961 | 0.851961 |
| Customers served | 18,800 | 18,237 |
| Service rate | 98.72% | 95.77% |
| Rejected | 243 | 806 |
| Mean wait (minutes) | 2.67 | 3.46 |
| 95th percentile wait (minutes) | 7.12 | 7.52 |
| Reposition dispatches, whole simulation | 3,698 | 2,496 |
| Reposition km during scoring | 4,923.43 | 3,359.89 |
| Idle time during scoring | 34.23% | 36.73% |

Runtime: initialization 10 seconds, simulation 284 seconds (4 minutes 44 seconds), evaluation 3 seconds; total phases 297 seconds (4 minutes 57 seconds). No unfinished scored requests remain after drain.

### Run 010 interpretation

WAPE is Weighted Absolute Percentage Error: 100 × sum absolute forecast errors / sum actual demand. It describes magnitude accuracy, while Pearson correlation describes hourly shape alignment. The user's shape observation is supported: hourly correlation is 0.851961 and remains unchanged under positive uniform scaling. Forecasted total rises from 7,910.11 to 15,820.21 against 19,043 actual. All hourly totals remain underpredicted; signed bias improves from −58.46% to −16.92%. Zone-hour WAPE also improves, from 59.72% to 28.07%, but spatial errors remain.

Despite improved forecast accuracy, doubled forecasts serve 563 fewer customers, a decline of 2.96 percentage points; mean served wait increases by 47.76 seconds. Repositioning dispatches fall from 3,698 to 2,496, and scored reposition distance falls by 1,563.55 km.

The greedy target is ceil(op_weight_on_fc × forecast requests). At fixed weight 1, doubling forecasts doubles the demand-based reserve target before rounding, affecting local surplus and shortage calculations. The observed reduction in relocation and increase in idle time are consistent with retaining more vehicles locally. This matched experiment demonstrates that better forecast magnitude does not by itself optimize this controller. Forecast calibration and controller demand weight should be considered separately; no further weight changes or runs were performed.

The scaling was selected after inspecting this Monday's outcomes, so it is calibration on the same day rather than held-out validation. Existing checkpoint-training provenance and late-horizon cutoff limitations remain applicable.

### Run 010 artifacts and validation

Existing dashboard updated in place with four policies, three forecast series, shape correlation, signed bias, and WAPE definitions. Idle heatmaps use a two-by-two layout with shared zones and color scale. Same request IDs, fleet, checkpoint hashes, static parameters, initial state, seed and service limits were used; only output scale changed. Every scored zone-hour doubled exactly within floating-point tolerance. Prior outcomes remain unchanged; source demand, hourly/zonal accounting, fleet time and idle reconstruction reconcile. Eight Plotly plots and exports were generated and checked programmatically. Local-file browser visual verification was not repeated because navigation was previously blocked by policy.
