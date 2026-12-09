# Fleet calibration dashboard

`index.html` is a local, offline dashboard comparing saved 20-, 200-, 500- and 1,000-taxi runs. It embeds Plotly, so no network connection or JavaScript CDN is required. Open the file in a browser; hover for exact chart values, drag to zoom, and click legend labels to toggle series. CSV/JSON downloads live beside the HTML.

Regenerate with the `fleetpy` Python environment:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/tuning_and_calibration/build_dashboard.py
```

Run that command from the AMS-560-Project root after all simulations complete. This is an analysis command, not a simulation runner. It validates equal request cohorts and fixed run assumptions, fleet initialization, single-passenger travel, zero repositioning, and reconciled service counts before writing the dashboard.

## Included metrics

- Completed customers, served percentage, explicit rejection counts/rates/reasons, and other unfinished requests.
- Hourly demand, completions, service rate, wait statistics, and physical vehicle activity.
- Demand/completions/service rates and wait statistics for all 63 pickup zones.
- Fleet time carrying passengers, driving empty, boarding, idle, and other states, separated into warm-up, scoring, and final drain.
- Empty distance percentage, vehicle and empty kilometers, and scored-cohort trips per vehicle-hour.
- Mean/median/p95 pickup wait, percentage of served customers waiting over five minutes, and wait cumulative distributions.
- Recorded onboard time compared with direct-route time for served requests.
- Accepted requests unfinished at midnight, eventual completions during final drain, and unfinished requests after drain.
- Fleet size versus service rate, additional customers served per added vehicle, and runtime by phase.

## Scope

Monday 2018-11-12 at a 25% random demand sample (seed 1), shared by all runs. Fleets 20, 200, 500 and 1,000 preserve the full-demand ratios of 80, 800, 2,000 and 4,000; actual service rates need not scale exactly. The aborted full-demand run is excluded. Simulation runs midnight–midnight, with midnight–08:00 warm-up and [08:00,24:00) request-time scoring. Eventual completion after cutoff counts toward the scored request's result. The fleet is not reset at 08:00. Rejected requests leave without retry. Vehicles have one seat, with a 480-second maximum pickup wait and no forecast or repositioning.

Idle time is reconstructed from the gaps between active vehicle legs. Leg-time contributions are clipped exactly to each period. Distances on legs crossing period boundaries are allocated in proportion to elapsed leg time, an approximation. Stationary same-node pickup/drop-off turnover may record two request IDs; moving occupancy is checked separately.

Trips per vehicle-hour uses the scored request cohort's eventual completions divided by fleet × 16 hours, not drop-offs observed strictly within the scoring interval. Wait and ride statistics describe served customers only. Runtime excludes dashboard generation and failed setup attempts. Four one-seed runs on one day do not establish uncertainty or a capacity threshold.

## Hourly service diagnosis

The dashboard also compares service rate and physical idle fraction for the two largest completed fleets, and maps hourly idle time for the latest fleet. The idle-by-zone reconstruction uses each vehicle's initial node and gaps between recorded active legs, carrying forward its last completed leg endpoint. Hourly totals must reconcile with the physical idle-time calculation. This does not establish dispatch eligibility or guarantee pickup feasibility.

`idle_zone_hourly.csv` exports all 63 zones and 16 scored hours for every run. Each idle-fleet percentage cell divides zone idle vehicle-hours by total fleet size; summing zones gives that hour's fleet idle percentage. `served_zone_flows.csv` reports completed passenger-trip origin/destination counts across the whole day, including warm-up and final-drain completions. Net passenger flow excludes empty vehicle transfers, so it is not an exact taxi-stock balance.

The builder requires the simulator's finished marker before including a run. Interrupted and incomplete results are excluded.
