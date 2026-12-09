# Event study log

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
