# Gaussian-noise oracle forecast

`gaussian_noise_model.py` is the pure seeded noise model. `GaussianNoiseForecast`
is its FleetPy adapter. The original persistence dummy remains available for
reproducing earlier experiments. Select the new behavior explicitly:

```yaml
op_fc_type: GaussianNoiseForecast
op_forecast_noise_mode: relative
op_forecast_noise_mean: 0.0
op_forecast_noise_std: 0.2
op_forecast_seed: 0
op_forecast_scale: 1.0
op_temporal_resolution: 900
```

## Meaning

The adapter snapshots the loaded demand once when FleetPy registers it, before
requests are consumed. It aggregates exact future requests in each query's
half-open interval `[t0, t1)` by their origin/destination zones. Request times
already reflect FleetPy's simulation timestep discretization. The snapshot
covers the configured simulation request window, not the whole raw demand day.
Each interval includes requests at t0 and excludes those at t1.

This intentionally uses future ground truth: an oracle experiment measuring
sensitivity to forecasting error. It is not a causal predictor and has no training
or lookback/cold-start requirement. A ground-truth interval with no demand is
handled directly; no historical fallback is used.

Noise is independent per directed OD cell. With actual count `D`:

- relative: `max(0, D * (1 + Normal(mean, std)))`; std=0.2 means a 20% relative
  standard deviation per OD cell. Zero-demand cells stay zero. Marginal zone
  departure errors need not have 20% standard deviation after summing cells.
- absolute: `max(0, D + Normal(mean, std))`; std is in requests per OD cell per
  query interval. This can create demand in empty cells. For 63 zones there are
  3,969 OD cells, so absolute noise plus clipping can inflate total demand greatly.

Both preserve fractional predicted counts, not integer realized demand. Counts
are clipped at zero; this creates bias even when noise mean is zero. Totals are
not renormalized. Mean=0 and std=0 recovers exact actual demand. Empty-duration
queries always return zero. `op_forecast_scale` is applied after noise; keep it
at 1.0 since this oracle already uses the loaded 5% sample.

The seed is independent of simulation `random_seed`. A deterministic key from
the forecast seed, decision time, interval and ordered zones gives repeatable
noise independent of query order. Sampling synthetic requests uses a separate
local RNG, so it does not advance noise or simulator random streams. Exact
replication assumes the same inputs, code and numerical library environment.

## APIs

The adapter supports the same departure, destination-count, OD and synthetic
request sample methods as the dummy. The noise model method is:

```python
prediction = model.predict(actual_od_counts, key=(as_of, t0, t1, zone_ids))
```

Inputs/outputs are N x N arrays with rows/columns in `zone_ids` order. Repeated
queries of the same interval at the same decision time share one noisy matrix;
different intervals get distinct keyed errors. Arbitrary interval forecasts are
not guaranteed additive, since they receive independent noise. Unlike the old
dummy, this adapter aggregates actual demand for each interval rather than
extrapolating a constant rate from one cached bin.

`get_trip_arrival_forecasts` means destination counts of requests originating in
the query interval, not forecasts of drop-off times or available vehicles.
Unsupported spatial aggregations and sampled request-attribute filters raise
NotImplementedError. Noisy future demand does not alter the requests FleetPy
actually serves; it only changes the forecasts passed to repositioning.

## Running

In the fleetpy environment, from the workspace root:

```sh
python evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster GaussianNoiseForecast
python evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster GaussianNoiseForecast --repeat
python evaluation/scripts/test_gaussian_forecast.py
python evaluation/scripts/audit_gaussian_forecast.py
```

For another reproducible experiment:

```sh
python evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster GaussianNoiseForecast --noise-mode relative --noise-mean 0 --noise-std 0.3 --forecast-seed 42 --scenario-name gaussian_std03_seed42
```

Noise overrides require a scenario name to avoid silently reusing old results.
The runner preserves existing results and the audit targets the default named
run/repeat. Actual/noisy marginal counts and noise settings are recorded in
`gaussian_forecast.csv`; full scenario settings are in `00_config.json`.

## Terminal comparison

The runner prints metrics after simulation timing output, including when an
existing run is reused. The reference is `manhattan_basic_seed0`, the original
`PoolingIRSOnly` run without repositioning. It shows post-warm-up (08:00-10:00)
and whole-window (07:00-10:00) request outcomes, plus whole-simulation vehicle
distance and repositioning activity. Request cohorts use request arrival time
and include eventual completion after the cutoff. Wait and onboard-time metrics
are conditional on completion. Vehicle activity includes warm-up and final drain.

Changes are current minus baseline; completion-rate changes are percentage
points. Different demand IDs or key configuration inputs produce comparison
notes. Missing baseline results show n/a instead of stopping the run. A numeric
copy is saved as `comparison.json` in the current result directory. Override
`--warmup-seconds` to change the primary evaluation window; this affects reporting
only, not simulation dynamics or request generation.
