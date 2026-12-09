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
