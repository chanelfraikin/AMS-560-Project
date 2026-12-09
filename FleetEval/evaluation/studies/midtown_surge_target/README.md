# General surge policy: Midtown evaluation

Full-day evaluation completed December 9, 2026. These experiments are separate from the existing event dashboard; its file hashes were verified unchanged.

## Scope and configuration

The controller is a general forecast-driven surge policy. It receives no Midtown zone identifier, event label, injected request IDs, or prescribed event time. Midtown is selected only in the demand file and evaluation. This is one scenario and one seed, not evidence of a universal 70% guarantee.

Full runs load requests from midnight to midnight on Monday, using the existing 10% sample plus 400 event-origin requests between 18:00 and 18:20. Vehicles start uniformly across all 63 zones. Midnight–08:00 is warm-up; request cohorts from 08:00–24:00 are scored. Accepted trips may finish after midnight. Fleet remains 400, capacity one, no pooling, maximum pickup wait 480 seconds. Gaussian oracle forecasts include injected demand with the existing zero-mean relative noise, standard deviation 0.2 and seed 0.

The user prioritized serving at least 280/400 surge requests over the earlier five-percentage-point donor guardrail. Background losses are measured rather than constrained in these runs.

## Policy amendments

- Decide every five minutes. Retain a 60-minute normal repositioning horizon and use a separate 90-minute surge detector. Forecast bins remain 15 minutes. Extending the old greedy horizon to three hours alone did not solve the staging problem.
- Detect contiguous forecast spikes at least four times the median future background rate, with at least 100 excess sampled requests. No venue or event schedule is hardcoded.
- Allocate staging inventory in proportion to excess demand: 85% of excess plus expected background demand during the episode and a 15-vehicle cushion. Cap total reservations at 90% of the fleet, sharing this budget proportionally if multiple zones qualify.
- Use actual vehicle plan completion and travel times to select vehicles. Preserve accepted passenger trips.
- The first variant locks the staging commitment. The refinement uses FleetPy's future terminal reservation: compatible customer trips can be inserted before staging, provided the vehicle still reaches the staging deadline. Optional repositioning cannot silently cancel this reservation. Departure is scheduled with a ten-minute approach buffer; reservation arrival slack is two minutes.
- The refinement's fixed staging deadline makes it principally a pre-staging policy; new reservations that cannot meet that deadline are infeasible. It does not implement a full time-expanded optimization or an explicit online guarantee of service rate.

## Run log and results

| Run | Simulation window | Surge served | Background served, 08–24 | Background served, 17–18 |
| --- | --- | --- | --- | --- |
| Prior magnitude-fair reference | 00–24 | 91/400 (22.75%) | 18,962/19,043 (99.57%) | See preserved reference dashboard |
| Hard commitment pilot | 16–19:30 | 309/400 (77.25%) | Not comparable: late uniform initialization | — |
| Hard commitment full | 00–24 | 303/400 (75.75%) | 17,395/19,043 (91.35%) | 189/1,420 (13.31%) |
| Refined reservation pilot | 16–19:30 | 332/400 (83.00%) | Not comparable: late uniform initialization | 951/1,420 (66.97%) |
| **Refined reservation full** | **00–24** | **339/400 (84.75%)** | **18,410/19,043 (96.68%)** | **957/1,420 (67.39%)** |

The full refined run, rather than the pilot, establishes the result. It exceeds the 70% target by 59 requests. Compared with the prior magnitude-fair policy it serves 248 more surge requests but 552 fewer background requests: 304 fewer total served. The refinement is substantially less costly than hard commitment, but the pre-event background loss remains substantial.

For the refined full run:

- Overall: 18,749/19,443 served (96.43%); 694 rejected.
- Surge: 61 rejected; served-customer mean pickup wait 68.99 seconds and 95th percentile 458.38 seconds.
- Background 16–18: 2,159/2,623 served (82.31%); 18–19: 1,455/1,619 (89.87%); 19–20: 1,323/1,323 (100%).
- First surge detection: 16:40. Peak target: 360 vehicles. There were 360 distinct reservations; 311 vehicles were physically unoccupied at the venue immediately before 18:00. A reservation is not itself proof of arrival or unassigned availability.
- All 170 previously accepted passenger requests recorded in newly reserved plans eventually completed.
- Simulation wall time: 6 minutes 15 seconds; initialization 7 seconds and evaluation 1 second (about 6 minutes 23 seconds total, rounded component timings).

## Runtime and implementation evidence

The full refined run spent 313.32 elapsed seconds in request processing versus 7.20 seconds in repositioning. The earlier hard-commitment full run was profiled from 17:30–18:30: 1,985 requests triggered 434,102 insertion calls and 667,194 plan-feasibility updates. Request handling accounted for about 93% of that profiled interval. Repeated plan copying and insertion checks dominate, despite single-seat operation. Component timers measure elapsed time; CPU contention in earlier parallel runs prevents attributing all timing differences to policy complexity.

The low-risk experiment changes already used are sequential Midtown-only execution and disabling route/replay output. Further speed work should focus on request-assignment candidate pruning or a capacity-one insertion path, with paired validation because pruning can change service outcomes. Native `op_rvh_nr_least_load` and `op_rh_immediate_max_routes` provide possible controls; they were not changed in these experiments.

FleetPy's `LookaheadOptimizer` in `event_aware_policy.py` provides a multi-slot HiGHS linear-programming example with planned arrivals and future returns. It is a useful next step for allocating capacity by arrival time without requiring its event-input layer. Rejection-driven Alonso-Mora rebalancing alone reacts after customers have already been lost.

The design follows the anticipatory availability and travel-time principles in [Iglesias et al., Data-Driven Model Predictive Control of Autonomous Mobility-on-Demand Systems](https://arxiv.org/abs/1709.07032) and [Zhang, Rossi and Pavone, Model Predictive Control of Autonomous Mobility-on-Demand Systems](https://arxiv.org/abs/1509.03985). These papers motivate the approach; their reported outcomes are not estimates for this non-pooling experiment.

## Validation and artifacts

Seven detector/native-plan unit checks pass. Full-run audits verify the loaded request IDs against the source file, all 400 event requests, accounting of served/rejected requests, pickup waits at most 480 seconds, moving occupancy at most one, preservation of prior accepted requests, and all 2,628 Gaussian forecast queries against reconstructed source demand and seeded noise. Configuration/code hashes match the frozen run manifest. Existing dashboard hashes match their pre-experiment values.

- `reports/reserved_results.json`: audited full refined metrics.
- `reports/results.json`: audited hard-commitment result and prior reference.
- `reports/reserved_run_manifest.json`: refined configuration and code hashes.
- `reports/reserved_full_console.log`: completed full-run console log.
- `scenarios/reserved_config.yaml` and `scenarios/reserved_full.csv`: full refined run inputs.
- `summarize.py`: source-based metric and forecast audits.

Conclusion: reservation-based staging meets the Midtown surge target while preserving more background service than hard commitment. It still sacrifices substantial pre-event service. A next experiment could reduce the staging budget to find the smallest reservation level that retains 70% surge service; this has not yet been run.
