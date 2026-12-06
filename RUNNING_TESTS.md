# Running the tests and simulations

How to set up the project, check that it works, and run the FleetPy simulations
(XGBoost forecaster, event-aware repositioning, event experiments, LLM reading).
All commands are run from the **repository root** (`AMS-560-Project/`) unless a
step says otherwise. Windows commands are for PowerShell.

---

## 1. One-time setup

### 1.1 Python environment

Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) if you don't have it, then:

```powershell
conda env create -f FleetEval/environment.yaml
conda activate fleetpy-xgboost
```

This is FleetPy's environment (Python 3.10) plus `xgboost==3.2.0`, `scikit-learn`,
`duckdb` and `predicthq`. Activate it in every new terminal before running anything.
Use this environment to train models too: older xgboost may not read models saved by a newer one.

### 1.2 Manhattan data (not in Git)

FleetPy's `data/` folder is not on GitHub. Get the Manhattan files from the team's
shared drive (or the Zenodo archive, record 15187906) and place them so these folders exist:

```
FleetEval/FleetPy/data/networks/Manhattan_2019_corrected/          (base/, ff/, *_tt_factors*.csv)
FleetEval/FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/
                                                                    (2018-11-12_sample_5_1.csv, ...)
FleetEval/FleetPy/data/zones/Manhattan_Taxi_Zones/
FleetEval/FleetPy/data/zones/Manhattan_Taxi_Zones_repositioning/   (general_information.csv,
                                                                    Manhattan_2019_corrected/node_zone_info.csv)
```

If you have `Manhattan_Taxi_Zones` but not `Manhattan_Taxi_Zones_repositioning`, create it with:

```powershell
python FleetEval/evaluation/scripts/prepare_manhattan_tlc_repositioning.py
```

### 1.3 Link the study folder (once per computer)

FleetPy writes results to `FleetEval/FleetPy/studies/fleeteval_manhattan`, while the run
script reads them from `FleetEval/evaluation/studies/fleeteval_manhattan`. Make the first a
link to the second. Git does not store this link.

Windows (PowerShell, from the repository root):
```powershell
New-Item -ItemType Junction -Path FleetEval\FleetPy\studies\fleeteval_manhattan -Target (Resolve-Path FleetEval\evaluation\studies\fleeteval_manhattan)
```

macOS / Linux:
```bash
ln -s ../../evaluation/studies/fleeteval_manhattan FleetEval/FleetPy/studies/fleeteval_manhattan
```

If a real folder `FleetEval/FleetPy/studies/fleeteval_manhattan` already exists, move its
`results/` contents into `FleetEval/evaluation/studies/fleeteval_manhattan/results/` and
delete it first.

### 1.4 Trained model

`Demand_Predictor/saved_models/` is in Git and must contain `model_lower.json`,
`model_median.json`, `model_upper.json`, `metadata.json` and `event_uplift.json`.
Nothing to do unless you want to retrain (section 7).

---

## 2. Unit tests (about 10 seconds)

```powershell
cd FleetEval
python -m unittest discover -s evaluation/scripts -p "test_*.py"
cd ..
```

Expected ending:

```
Ran 82 tests in ...s
OK
```

These need no Manhattan data and no GPU. They cover the XGBoost forecaster and event table,
the optimizers (`OptimizerRT` port and look-ahead, checked against brute force), the
fact-checking controller, the LLM link (with a stand-in LLM server), and the existing
Dummy/Gaussian forecasters and greedy repositioning.

---

## 3. Standard simulations (about 15 seconds each)

Each run simulates Manhattan on 2018-11-12, 07:00–10:00, with a 5% sample of taxi requests
and 80 taxis, and prints a comparison against the no-repositioning baseline
(`results/manhattan_basic_seed0`, scored after the 07:00–08:00 warm-up).
`--scenario-name` must be new each time (existing results are never overwritten).

| What | Command | Expected completion |
|---|---|---|
| Greedy + Gaussian forecast (original test) | `python FleetEval/evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster GaussianNoiseForecast --noise-std 0.3 --forecast-seed 42 --scenario-name my_gaussian` | 67.31% |
| Greedy + XGBoost forecast | `python FleetEval/evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster XGBoostDemandForecast --scenario-name my_greedy_xgb` | 64.95% |
| Event-aware repositioning (OptimizerRT, 15-min plan) | `python FleetEval/evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster XGBoostDemandForecast --repositioning event_aware --scenario-name my_event_aware` | 72.96% |
| Same, look-ahead optimizer (2-hour plan, ~2 min) | add `--optimizer lookahead` to the line above | |

Runs are deterministic: the same command gives the same numbers on any machine with the same data.
If your numbers match the table, the setup is correct.

The default event-aware run reads a Madison Square Garden event ending at 09:00
(`scenarios/event_msg_0900.json`) with the regex reader. That event is **not** in the
request file, so it cannot change the outcome; section 4 adds event riders.

---

## 4. Event experiments

### 4.1 Add the event's riders to a request file

The 2018 request files contain no event. This writes a copy with the event's extra passengers,
sized by the fitted event table (`Demand_Predictor/saved_models/event_uplift.json`):

```powershell
python FleetEval/evaluation/scripts/add_event_riders.py --event FleetEval/evaluation/studies/fleeteval_manhattan/scenarios/event_quiet_0800.json --event-scale 1.0 --out-suffix event_quiet_0800_x20
```

* `--event`: an event scenario JSON (see 4.3). Available: `event_msg_0800.json` (Penn Station /
  Madison Square Garden, zone 186) and `event_quiet_0800.json` (Washington Heights North, zone 243),
  each 15,000 people ending 08:00, with planted wrong-location messages; `*_clean.json` are the same
  events without errors.
* `--event-scale`: `0.05` = same 5% sample as everything else (realistic: adds only ~3–4 riders);
  `1.0` = the event's full crowd (stress test: ~70–80 riders in 08:00–10:00).
* `--seed`: different random rider samples (default 0). Same seed, same file.

It prints the new file name, e.g. `2018-11-12_sample_5_1_event_quiet_0800_x20.csv`, written next to
the original in the demand folder, plus a `..._riders.csv` listing only the added riders.

### 4.2 Run the policies on it

Use the same `--forecast-event-scale` as `--event-scale` above, so the plan and the riders agree.

```powershell
$RQ = "2018-11-12_sample_5_1_event_quiet_0800_x20.csv"
$SC = "FleetEval/evaluation/studies/fleeteval_manhattan/scenarios"
$RUN = "FleetEval/evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py"

# No event information (the optimizer alone)
python $RUN --forecaster XGBoostDemandForecast --rq-file $RQ --forecast-event-scale 1.0 --repositioning event_aware --event-scenario $SC/event_none.json --scenario-name q_no_event

# Perfect information (error-free messages, no checking)
python $RUN --forecaster XGBoostDemandForecast --rq-file $RQ --forecast-event-scale 1.0 --repositioning event_aware --event-scenario $SC/event_quiet_0800_clean.json --event-policy none --scenario-name q_clean

# Messages with errors, each fact-checking policy: none, generic, confidence, decision_aware
python $RUN --forecaster XGBoostDemandForecast --rq-file $RQ --forecast-event-scale 1.0 --repositioning event_aware --event-scenario $SC/event_quiet_0800.json --event-policy decision_aware --scenario-name q_errors_decision_aware
```

Useful options:

| Option | Meaning |
|---|---|
| `--optimizer lookahead` | plan 2 hours ahead (8 slots) instead of 15 minutes; `--lookahead-slots N` to change |
| `--fleet-size 120` | number of taxis (default 80, which leaves about a third of requests unserved) |
| `--event-policy none \| generic \| confidence \| decision_aware` | how the controller chooses facts to check |
| `--forecast-scale 0.05` | background demand scale (default 0.05 for the 5% request file) |

The printed comparison is against the baseline **without** event riders. To compare runs on the
same event file, compare them with each other (section 5).

### 4.3 Event scenario JSON

```json
{
  "events": [{"event_id": "uptown", "event_type": "concert", "location": 243,
              "end_time": "08:00", "magnitude": 15000}],
  "error_spec": "location/medium/duplicated",
  "seed": 0, "stream_hours": 3, "event_duration_h": 2.0, "cost_per_mile": 1.0,
  "controller": {"budget_per_step": 1, "budget_total": 3}
}
```

* `location`: TLC zone ID. `end_time`: `HH:MM` on 2018-11-12. `magnitude`: attendance. One true event per file.
* `error_spec`: mistakes the generator plants, `attribute/size/kind`, e.g. `location/medium/duplicated`,
  `end_time/medium/stale`; `null` for none.
* `controller`: optional overrides of `ControllerConfig` in `event_aware_policy.py`. Thresholds default to
  $25 verify / $50 focus / $25 drop for the look-ahead optimizer and a quarter of that for the 15-minute one.
* `optimizer` (optional): `{"kind": "lookahead", "horizon_slots": 8, "max_move_minutes": 30}`.

---

## 5. Where the results are

Each run writes `FleetEval/evaluation/studies/fleeteval_manhattan/results/<scenario-name>/`:

| File | Contents |
|---|---|
| `comparison.json` | the numbers printed at the end (completion, waits, repositioning) vs the baseline |
| `1_user-stats.csv` | one row per request: `rq_time`, `pickup_time` (empty = not served), ... |
| `4-0_event_decisions.csv` | per 15-minute step: reports read, idle taxis, forecast, planned/assigned moves, predicted cost, checks used, LLM calls |
| `4-0_event_beliefs.csv` | per step and event: status, P(exists), most likely location/end/size, and the $ stake of each fact |
| `4-0_event_signals.csv` | every signal: focus, verify (which fact), accept, drop, request_missing |
| `4-0_event_moves.csv` | every repositioning trip |
| `00_config.json` | the exact settings used |

Completion of the event's own riders: requests in `1_user-stats.csv` whose `request_id` appears in
the `..._riders.csv` from step 4.1 and that have a `pickup_time`.

---

## 6. Reading messages with the LLM

1. Start the model server in the team notebook; it prints a public link such as
   `https://xxxx.trycloudflare.com`.
2. Add `--llm-url <link>` to any event-aware run:

```powershell
python FleetEval/evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --forecaster XGBoostDemandForecast --repositioning event_aware --llm-url https://xxxx.trycloudflare.com --scenario-name llm_test
```

* `--llm-generator` also has the LLM write the messages (otherwise they are template text, which is easy to read).
* `--llm-usage 0.5` sends only half the messages to the LLM.
* The run stops with an error if the link doesn't answer. Check `extractor`, `llm_calls`, `llm_errors`
  and `llm_failed` in `4-0_event_decisions.csv` to confirm the LLM was used.

To test the LLM path without a GPU, start the stand-in server in a second terminal and use
`--llm-url http://127.0.0.1:8765`:

```powershell
python FleetEval/evaluation/scripts/test_event_llm_link.py --serve 8765
```

---

## 7. Retraining the demand model (optional)

`Demand_Predictor/training_data.csv` is in Git. To retrain the normal-day XGBoost and the event table
(about 5 minutes; overwrites `Demand_Predictor/saved_models/`):

```powershell
python Demand_Predictor/fit_event_uplift.py
```

It prints the event table and hold-out errors, also saved in `saved_models/event_uplift.json`.
Rebuilding `training_data.csv` itself needs `Demand_Predictor/data_pipeline.py` and a `PREDICTHQ_TOKEN`.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Missing Manhattan benchmark data` | section 1.2 |
| Results appear under `FleetEval/FleetPy/studies/...` and the comparison fails | section 1.3 (the link is missing) |
| `FileNotFoundError ... saved_models/metadata.json` | pull the latest `Demand_Predictor/saved_models/` from GitHub |
| `XGBoostError` loading a model | use the `fleetpy-xgboost` environment (xgboost 3.2.0) |
| `ModuleNotFoundError: No module named 'xgboost'` (or `tqdm`) | `conda activate fleetpy-xgboost` |
| `Request file not found` | run step 4.1 first; the file goes in the Manhattan demand folder |
| `--scenario-name` already exists | pick a new name, or delete that folder under `results/` |
| LLM link error at start-up | the notebook server is down or the link changed; restart it and copy the new link |
