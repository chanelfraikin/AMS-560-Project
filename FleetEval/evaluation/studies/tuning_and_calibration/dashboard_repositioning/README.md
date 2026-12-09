# Baseline versus repositioning

Local, offline dashboard for four matched Monday simulations using the existing `2018-11-12_sample_10_1.csv` and 400 single-seat taxis. The prior fleet-size dashboard is preserved separately.

## Confirmed experiment

- Demand: existing 10% Monday sample, sampling seed 1. Fleet 400 preserves the ratio of 1,000 taxis at 25% demand; outcomes need not scale exactly.
- All policies: midnight–08:00 warm-up, 08:00–24:00 request-time scoring, Monday mean traffic, maximum pickup wait 480 seconds, no pooling, simulation seed 0, identical balanced initial state across 63 zones.
- Baseline: no repositioning or forecast.
- Treatment: `GreedyZoneRepositioning`, decisions every 900 seconds, horizon `[0,3600]`, unlocked assignments, demand weight 1.
- Forecast: `GaussianNoiseForecast`, relative mean 0, standard deviation 0.2, seed 0, output scale 1. This is an oracle-based benchmark using actual future loaded demand, not a learned or deployable forecast. The stream is already sampled, so scale must not be reduced to 0.1 again.
- All policies operate during warm-up and scoring. The fleet is not reset at 08:00.

## Hourly forecast comparison

For each scored hour, use only the forecast issued at the hour's start for the following 60 minutes. Do not sum the four overlapping forecasts issued every 15 minutes. Logged actual demand is checked against the eligible source requests for each hour. Actual demand includes rejected requests. Total and zone-hour MAE/WAPE are exported; aggregate errors may cancel across zones.

Noise applies independently to each directed OD count cell before aggregation and is clipped to nonnegative values. A standard deviation of 0.2 is not equivalent to 20% error in the aggregated hourly total.

## Metrics

Request counts, service/rejection rates, mean/median/p95 waits, served waits exceeding five minutes, ride/direct comparisons, unfinished requests, drain completions, hourly and all-zone outcomes, fleet time by warm-up/scoring/drain, empty and repositioning distance, repositioning dispatches, productivity, runtime, and rejection reasons. CSV and JSON files accompany the self-contained HTML.

Wait/ride metrics describe served customers only. Completed requests include eventual final-drain completion. Activity is split by actual event time. Distances crossing a period boundary are allocated proportionally by elapsed leg time. Empty distance includes repositioning; its distance is also shown separately. A dispatch may be interrupted before reaching its target. Idle time does not establish dispatch eligibility. The greedy target uses forecast request counts with weight 1, rather than a calibrated trips-per-vehicle throughput model.

## Regeneration

After all runs finish, from the AMS-560-Project root:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python FleetEval/evaluation/studies/tuning_and_calibration/build_repositioning_dashboard.py
```

The analyzer does not run simulations. It verifies completion markers, exact request cohorts, fixed assumptions, single-passenger travel, no baseline repositioning, forecast interval selection and demand totals, and reconstructed hourly idle-time accounting.

## Added XGBoost treatment

The existing dashboard now also includes `greedy_xgboost`: the saved median checkpoint, date 2018-11-12, full-demand output scaled by 0.10, destination smoothing 1, no event table, forecast seed 0. All other greedy settings and simulation inputs match the Gaussian treatment. The no-repositioning and Gaussian runs are reused unchanged.

XGBoost logs unscaled calendar-hour pickups once per zone/hour; the dashboard multiplies by its logged output scale and compares with source demand for that hour. A prediction may be cached during the preceding 60-minute horizon; its issue time must be before or at that hour start. Training dates are not saved in checkpoint metadata, so held-out status is unverified. The checkpoint hashes are recorded separately. Gaussian uses noisy future OD counts; XGBoost supplies pickup forecasts and causal historical destination shares. Greedy currently targets pickup shortages.

For simulation reproduction, the active fleetpy environment is supplemented by project-local dependencies from `FleetEval/.runtime/xgboost`, via PYTHONPATH, pinned in `requirements_xgboost_runtime.txt`. These match the project environment's XGBoost/scikit-learn versions; global packages were not changed. Dashboard analysis itself does not require loading XGBoost.

## XGBoost ×2 calibration run

The fourth series changes only `op_forecast_scale` from 0.10 to 0.20. The dataset is still the same 10% sample and the fleet remains 400. The new value is the 0.10 sampling conversion multiplied by a calibration factor of two. Raw model, checkpoint hashes, quantile, initialization, seeds, service constraints, and repositioning settings remain fixed. Both original and doubled forecasts are retained in the comparison.

WAPE (Weighted Absolute Percentage Error) = 100 × sum(abs(predicted − actual)) / sum(actual), over the units being evaluated. Hourly-total WAPE compares aggregate hourly counts; zone-hour WAPE compares individual zone/hour cells. Shape is measured separately using Pearson correlation of hourly totals. Positive uniform scaling changes magnitude and bias but preserves that correlation. Model output is multiplied exactly once.

The dashboard validates that the doubled predictions equal twice the originals in every scored zone-hour. This is a one-day calibration experiment using the same evaluation day to inspect bias; it is not held-out validation. The greedy controller retains ceil(weight × forecast count) as target supply, so changing forecast magnitude also changes its reserve and relocation behavior.
