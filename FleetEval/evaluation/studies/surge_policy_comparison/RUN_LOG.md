# Surge policy comparison: run log

Completed 2026-12-09. Monday 2018-11-12, existing 5% sample; 200 vehicles, 200 event requests per location. Full midnight–midnight loading, 00–08 warm-up, 08–24 request-cohort scoring. Event 18:00–18:20; accepted trips can complete after midnight.

| Location | Policy | Event served | Background served | Background 17–18 | Overall served | Simulation seconds |
| --- | --- | --- | --- | --- | --- | --- |
| midtown | Greedy · 15 min | 10/200 (5.00%) | 8923/9478 (94.14%) | 97.06% | 92.30% | 86 |
| flatiron | Greedy · 15 min | 23/200 (11.50%) | 8914/9478 (94.05%) | 97.06% | 92.34% | 93 |
| midtown | Surge Reservation · 5 min | 158/200 (79.00%) | 9114/9478 (96.16%) | 64.41% | 95.80% | 80 |
| flatiron | Surge Reservation · 5 min | 171/200 (85.50%) | 9030/9478 (95.27%) | 61.76% | 95.07% | 88 |
| midtown | Surge Reservation · 15 min | 154/200 (77.00%) | 9054/9478 (95.53%) | 63.68% | 95.14% | 73 |
| flatiron | Surge Reservation · 15 min | 170/200 (85.00%) | 8969/9478 (94.63%) | 60.59% | 94.43% | 78 |

## Interpretation

Both reservation cadences exceed 70% event service at both locations. Five-minute decisions serve four more event requests than 15-minute decisions in Midtown and one more in Flatiron; they also serve 60 and 61 more background customers, respectively. Fifteen-minute runs have lower elapsed simulation time in this experiment. The detector first triggers at 16:40 for the five-minute cadence and 16:45 for the 15-minute cadence.

Both reservation variants improve full-day background and overall service relative to greedy, while substantially reducing background service in the 17–18 staging hour. A favorable daily total must not hide this local cost. This comparison does not establish that the reservations themselves improve ordinary daily service: the reservation controller also inherits the responsive normal repositioning strategy.

Compare surge gains with background and total losses in the dashboard. A 70% reference line is an evaluation target, not a controller guarantee. Both reservation variants use the same policy and 90-minute detector; their cadence changes both action opportunities and Gaussian query times. Greedy retains its established 15-minute cadence and 60-minute aggregate horizon. This is a comparison of complete policy configurations, not an identical-forecast-noise ablation.

Gaussian uses actual future loaded demand including events plus relative OD noise (mean 0, std 0.2, seed 0, scale 1). It is an oracle benchmark. Hourly forecast plots use only predictions issued at that hour, covering exactly one hour with disjoint windows. Never sum overlapping detector forecasts.

The 5% event has exactly 200 random-time requests (conditional homogeneous Poisson process), paired across locations. Destinations are sampled from all same-origin-zone trips in the existing 5% daily file. At tied 30-second simulation steps, original background rows precede appended event rows. This is a newly sampled experiment and is not expected to reproduce the prior 10% percentages exactly.

Absolute scaling: 400→200 vehicles; 400→200 event requests; excess threshold 100→50; vehicle cushion 15→8 (rounded up). Percentage targets and all timing values are unchanged. Uniform initialization is three or four vehicles per zone over all 63 zones. Existing policies and dashboards were preserved.

Validation: all six simulations completed; source request IDs/timestamps, cohort accounting, capacity one, maximum wait 480 seconds, preserved prior accepted requests, every logged forecast query, shared configuration fields and frozen input hashes were audited. Seven surge policy unit checks also pass.

Dashboard: `dashboard/index.html`; exported metrics and CSV files are beside it. Static inputs are under `scenarios/` and `events/`. `prepare.py`, `run_all.py`, and `build_dashboard.py` reproduce the workflow.
