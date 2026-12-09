# FleetEval work log

Last updated: December 9, 2026. This is the navigation and outcome log for the Manhattan fleet-calibration and surge-repositioning work. [DECISIONS.md](DECISIONS.md) records why settings and policies changed; study logs retain detailed measurements and historical alternatives.

## Current state

The refined policy is named **Surge Reservation** in the dashboard and implemented as `ReservedSurgeRepositioning`. It is a general forecast-driven policy, with Midtown and Flatiron used as evaluation scenarios. It does not receive venue IDs, injected request IDs, or event schedules. Both five-minute and 15-minute decision variants have completed full-day evaluation with a 90-minute surge detector.

Latest comparison: [5% dashboard](studies/surge_policy_comparison/dashboard/index.html), [run log](studies/surge_policy_comparison/RUN_LOG.md), [static scenarios](studies/surge_policy_comparison/scenarios/), [audited metrics](studies/surge_policy_comparison/dashboard/metrics.json). Earlier calibration and 10% dashboards are retained separately.

## Work completed, December 8–9, 2026

### Demand inspection and baseline calibration

Inspected the Manhattan request samples, day/hour distributions, origin/drop-off zones and travel-time distributions. Established static, single-seat, no-pooling baselines before changing repositioning. The initial full-demand 80-vehicle run served 6,338/190,522 scored requests (3.32665%). Aborted the costly full-demand 800-vehicle attempt at the user's request, then used existing demand samples with proportionately scaled fleets. Detailed fleet-size experiments and metric definitions are in the [calibration log](studies/tuning_and_calibration/TUNING_LOG.md).

Common conventions settled during this work: Monday November 12, 2018; midnight–08:00 warm-up; 08:00–midnight scored request cohort; uniform placement over all 63 zones; 480-second maximum pickup wait; capacity one; no pooling. Warm-up evolves the fleet without resetting it at 08:00. Accepted trips are allowed to finish after midnight.

### Forecast calibration and event definition

Compared no repositioning, greedy with Gaussian, and greedy with the saved median XGBoost forecast. The no-event XGBoost run served 98.72% at 10% demand with 400 taxis. Doubling its forecast output improved magnitude error but reduced service to 95.77%, showing that forecast accuracy and the controller's reserve calibration interact.

Preserved those baselines before injecting event-origin demand at Midtown Center and Flatiron. Each 10% event has exactly 400 requests during 18:00–18:20, representing 4,000 full-scale people. The user settled on outbound pickups only, historical same-origin-zone destinations, random request times and paired draws across locations. Retained background file order after discovering that reordering rows changes dispatch order within FleetPy's 30-second time steps.

The built-in event-aware XGBoost uplift was inspected, then removed from the active comparison at the user's request because it did not represent the injected burst adequately. Those runs remain archived. Subsequent controller comparisons use the Gaussian oracle, which sees actual future loaded demand including the injection, plus relative noise. Full chronology and original numbers: [event log](studies/event_stress_tests/EVENT_LOG.md).

### Repositioning-policy investigation

| Experiment, 10% sample | Midtown event served / 400 | Flatiron event served / 400 | Finding |
| --- | ---: | ---: | --- |
| Greedy + Gaussian, 60-minute horizon | 10 (2.50%) | 28 (7.00%) | Forecasting the surge alone did not stage usable supply. |
| Native PavoneFCV2 with HiGHS backend | 9 (2.25%) | 14 (3.50%) | Solver integration worked; hard balance constraints were infeasible at every scored decision. |
| Greedy, three-hour horizon | 4 (1.00%) | Not run | A longer aggregate horizon alone made this case worse. |
| Responsive | 78 (19.50%) | 76 (19.00%) | Fleet-budgeted peak targets and partial fulfillment improved both event and background service. |
| Coverage-first fair responsive | 88 (22.00%) | 83 (20.75%) | Rolling-hour projected donor protection helped modestly; realized losses could exceed the bound. |
| Magnitude-weighted fair responsive | 91 (22.75%) | 85 (21.25%) | Weighting by shortage magnitude improved event service further, but did not equalize realized zone service. |

These are separately preserved policies, not successive overwrites of greedy. The fairness trials enforce a projected five-percentage-point donor guardrail, not a hard realized service guarantee. Future request outcomes from a saved baseline are not controller inputs.

### Midtown target and Surge Reservation refinement

The user prioritized serving at least 70% of the surge over the earlier five-point donor guardrail, with background losses reported explicitly. The policy had to remain general even while evaluation focused only on Midtown. The user requested that these 10% target experiments remain outside the established dashboard.

Implemented forecast spike detection and timed staging commitments, using actual vehicle plan completion and travel times. Initial hard commitments exceeded the surge target but prevented too much pre-event work. The refinement uses native future terminal reservations: accepted passenger stops remain, and compatible new trips can be inserted before the staging deadline.

| Full midnight–midnight run, 10% | Event served / 400 | Background served / 19,043 | Background service 17–18 |
| --- | ---: | ---: | ---: |
| Prior magnitude-fair reference | 91 (22.75%) | 18,962 (99.57%) | See reference exports |
| Hard commitment | 303 (75.75%) | 17,395 (91.35%) | 13.31% |
| **Surge Reservation** | **339 (84.75%)** | **18,410 (96.68%)** | **67.39%** |

The full refined run followed the refinement pilot and took 6m15s of simulation time. It confirms the target on the full warm-up trajectory, not just a late-start pilot. Relative to the magnitude-fair reference it gains 248 event customers and loses 552 background customers: total service falls by 304. Thus meeting the surge target is not an overall-service improvement against that reference. See the [Midtown study report](studies/midtown_surge_target/README.md) and [audited result](studies/midtown_surge_target/reports/reserved_results.json).

Profiling identified request assignment as the runtime bottleneck: one hot hour triggered 434,102 insertion calls and 667,194 feasibility updates for 1,985 requests. Request processing, not repositioning computation, dominated elapsed time. Timings from concurrent earlier runs also include CPU contention. No assignment-pruning change was silently introduced into the experiment.

### Separate 5% dashboard and decision-cadence comparison

At the user's request, created a new dashboard comparing greedy and Surge Reservation at both venues on the existing 5% sample. The user additionally requested 15-minute reservation decisions, retaining the 90-minute detector. Completed six sequential full-day runs with 200 taxis, 200 injected requests per event and otherwise shared service/data settings.

| Location | Policy | Event served / 200 | Background served / 9,478 | Background service 17–18 | Overall service | Simulation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Midtown | Greedy, 15-minute decisions | 10 (5.00%) | 8,923 (94.14%) | 97.06% | 92.30% | 86s |
| Midtown | Surge Reservation, 5-minute decisions | 158 (79.00%) | 9,114 (96.16%) | 64.41% | 95.80% | 80s |
| Midtown | Surge Reservation, 15-minute decisions | 154 (77.00%) | 9,054 (95.53%) | 63.68% | 95.14% | 73s |
| Flatiron | Greedy, 15-minute decisions | 23 (11.50%) | 8,914 (94.05%) | 97.06% | 92.34% | 93s |
| Flatiron | Surge Reservation, 5-minute decisions | 171 (85.50%) | 9,030 (95.27%) | 61.76% | 95.07% | 88s |
| Flatiron | Surge Reservation, 15-minute decisions | 170 (85.00%) | 8,969 (94.63%) | 60.59% | 94.43% | 78s |

Both cadences exceed 70% at both venues. Five-minute decisions gain four and one event customers over 15-minute decisions, plus 60 and 61 background customers respectively. Fifteen-minute runs are faster in this experiment. The first detections occur at 16:40 and 16:45 respectively.

Unlike the 10% comparison against magnitude fairness, the 5% reservation variants improve full-day background and total service relative to greedy. They still cause substantial staging-hour losses. These comparisons use different references and sample sizes; neither outcome contradicts the other. The reservation controller also inherits the responsive normal strategy, so daily gains cannot be attributed to reservations alone.

The new dashboard includes event/background/overall service, rejects, waits, hourly recovery, forecast comparisons, physical venue inventory, all-zone background heatmaps, distance, fleet activity and runtime. Reconstructed all 6,600 logged forecast queries, checked request IDs/timestamps and accounting, 480-second waits, single-seat moving occupancy, protected accepted trips, configuration and source hashes, and preservation of prior artifacts. Browser QA verified both location tabs, the zone-period filter, all 13 charts and no horizontal overflow. Evidence: [validation report](studies/surge_policy_comparison/reports/validation.json).

## Current limits and next decisions

- Results are calibration on one day and seed with a Gaussian oracle, not held-out or causal forecast validation.
- No universal 70% surge guarantee or actual donor-service bound is established.
- A smaller staging budget could reduce the pre-event loss, but has not been tested. Keep it as an explicit next experiment rather than changing reported configurations.
- The fixed staging deadline makes the current policy principally anticipatory. Rolling post-onset replenishment and time-expanded capacity optimization remain future work.
- Candidate pruning or a capacity-one assignment path may reduce runtime; any such change requires paired validation because it can change service outcomes.
- Keep subsequent work append-only in study logs, preserving original configurations, raw evidence, forecasts and dashboards. Record decision changes in [DECISIONS.md](DECISIONS.md).

## Repository handoff

User authorized committing and pushing this repositioning work on December 9, 2026, with a brief descriptive commit message. The handoff includes policy implementations and registrations, targeted tests, static scenarios, completed-run evidence, preserved comparison artifacts, dashboards and these decision records. External network/base-demand/model assets remain subject to the existing FleetPy data setup; repository-local study links and generated event demand can be restored with `scripts/restore_event_study_inputs.py`.

Pre-commit validation: 37 targeted policy/solver tests passed (responsive and fairness 16, magnitude fairness 10, surge commitment seven, HiGHS four). Reconstructed all four generated 5%/10% event-demand files in a temporary directory and matched their recorded SHA256 hashes. Active Python sources parse, new log links resolve, and active code/documentation whitespace checks pass. Historical CSV line endings, archived source snapshots and raw logs are preserved byte-for-byte rather than reformatted. The remote branch matched local `main` before committing.
