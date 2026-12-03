# Dummy forecast adapter

`DummyZoneForecast` plugs into the existing `GreedyZoneRepositioning` controller.
It is a persistence model for testing the integration, not trained ML. The
default reproduces myopic request counts at the simulated demand scale.

## Run

In the fleetpy environment, from the workspace root:

```sh
python evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster DummyZoneForecast
python evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster DummyZoneForecast --repeat
python evaluation/scripts/test_dummy_forecast.py
python evaluation/scripts/audit_dummy_forecast.py
```

Existing results are preserved. Add `--scenario-name a_fresh_name` for a new run.
The audit targets the default experiment and repeat names.

## Configuration

```yaml
op_fc_type: DummyZoneForecast
op_temporal_resolution: 900
op_forecast_lookback: 900
op_forecast_scale: 1.0
op_forecast_seed: 0
# op_forecast_model_path: /absolute/path/to/prior.json
```

The lookback and prediction resolution are separate. The dummy predicts counts
per resolution, and the adapter scales them by query duration. It assumes a
constant rate for future queries; it is not a multi-step time-series forecast.
The first snapshot includes any requests already observed at that timestamp.
With no observations, predictions are zero unless a prior artifact is supplied.
It returns to the prior after a completely quiet lookback window as well.

`op_forecast_scale` multiplies model counts. Use 1.0 for this dummy observing
the already sampled 5% demand. A future model outputting full-market demand
could use 0.05; do not scale the current sampled-history forecasts twice.
Sampling has its own RNG and does not consume the simulator's global RNG.

## Model replacement boundary

`src/fleetctrl/forecast/dummy_model.py` defines `ForecastFeatures` and the pure
model method `predict(features)`. Features contain:

- `zone_ids`: ordered tuple of FleetPy internal IDs.
- `as_of`: current simulated seconds on the demand clock.
- `lookback_seconds` and `resolution_seconds`: time units for inputs/outputs.
- `observed_od_counts`: read-only N x N observed request counts from the lookback,
  excluding observations after `as_of`.

The model returns a finite, nonnegative N x N array of expected OD request counts
over `resolution_seconds`, with rows/columns ordered by `zone_ids`. Replace
`_load_model()` in the adapter to load a trained model once, and implement this
contract. The dummy JSON loader is only a prior loader, not a generic ML loader.
A departure-only ML model would need an explicit destination distribution to
provide the OD/sample interfaces; do not invent destination accuracy claims.
Calendar/weather or additional lag features can be added to ForecastFeatures.

The adapter caches one prediction per decision timestamp. Repeated forecast
queries do not reload the model or rerun inference. Requests observed after the
snapshot affect the next decision. It never reads `self.demand.future_requests`.

## FleetPy methods

All three count methods accept `(t0, t1, aggregation_level=None, scale=None)`.
They require `time_trigger(as_of)` first and `t1 >= t0 >= as_of`.

- `get_trip_departure_forecasts`: `{origin_zone: expected_count}` (row sums).
- `get_trip_arrival_forecasts`: `{destination_zone: expected_count}` (column
  sums). These are trip destination counts, not completion-time forecasts or
  additional available vehicles. Greedy uses actual vehicle plans for supply.
- `get_trip_od_forecasts`: `{origin_zone: {destination_zone: expected_count}}`.
- `draw_future_request_sample`: Poisson draws of OD counts, uniform times in
  `[t0, t1)`, and nodes drawn in those zones; returns sorted
  `(time, (origin_node, None, None), (destination_node, None, None))` tuples.
- `register_new_request`: records observed origin/destination zones and time.
- `register_rejected_request`: no-op to avoid counting the same demand twice.
- `time_trigger`: expires old history and invalidates the cache at a new time.

Alternative spatial aggregation and request-attribute-filtered sampling raise
explicit NotImplementedError. Requests outside the mapped zones and malformed
model outputs raise ValueError. A future production adapter should define a
deliberate missing-feature/model-failure fallback rather than silently hiding it.

## Optional JSON prior

Provide `zone_ids`, `zone_id_type` (`fleetpy` or `tlc`), and `prior_od_counts`.
The IDs must cover every active zone exactly once; matrix rows/columns follow
their supplied order. TLC IDs are translated using `general_information.csv`'s
`taxi_zone` column. Prior counts must be for the configured prediction resolution.
The adapter validates and reorders the array once during initialization.

Each inference writes one row per zone to `dummy_forecast.csv`, including
decision time, outgoing/destination predictions, observation count, cold-start
flag and output scale. The separate validation JSON checks observed-history
counts, 12 inference times, 63 zones, same-seed repeatability, and parity with
myopic behavior. Train any replacement on separate data and keep feature
construction causal; this dummy provides no forecast-accuracy benchmark.
