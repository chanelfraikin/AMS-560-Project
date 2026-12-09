## Zone Repositioning
### Adapter
```python
FleetPy/src/fleetctrl/repositioning/GreedyZoneRepositioning.py:

def determine_and_create_repositioning_plans(self, sim_time, lock=None):
```

### Define Cost
repositioning cost =  empty-driving cost + avg distance traveled per trip + avg wait time + customers lost through drop out (unserved demand)

### Greedy Policy
```python
FleetPy/src/fleetctrl/repositioning/greedy_policy.py:

def decide(zone_ids, travel_times, idle_counts, available_supply, demand, weight=1.0, max_travel_time=900):
```

| Argument           | Format                                             | Meaning                                                                                                                                 |
| ------------------ | -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `zone_ids`         | List of unique integers                            | Zone IDs defining the matrix’s row and column order. Our setup uses **FleetPy’s internal IDs `0–62`**, not TLC `LocationID`s.           |
| `travel_times`     | Square nested list, or equivalent indexable matrix | Directed travel times **in seconds** between representative zone nodes. Entry `[i][j]` means `zone_ids[i] → zone_ids[j]`.               |
| `idle_counts`      | Dictionary `{zone_id: integer_count}`              | Vehicles currently empty and with no remaining planned tasks in each zone. These are eligible for dispatch.                             |
| `available_supply` | Dictionary `{zone_id: count}`                      | Idle vehicles **plus known scheduled vehicle arrivals** becoming available in the planning horizon. Idle vehicles are already included. |
| `demand`           | Dictionary `{zone_id: expected_requests}`          | Forecast number of requests originating in each zone during the horizon. Values can be fractional.                                      |
| `weight`           | Nonnegative finite number                          | Converts forecast requests into a target number of vehicles: `ceil(weight × demand)`. Currently `1.0`.                                  |
| `max_travel_time`  | Positive number, seconds                           | Maximum zone-to-zone travel time allowed for a repositioning move. Currently `900`.                                                     |
## Forecaster
### Adapter
```python
FleetPy/src/fleetctrl/forecast/GaussianNoiseForecast.py
```
### Model
```python
FleetPy/src/fleetctrl/forecast/gaussian_noise_model.py
```

## Metrics
```python
evaluation/scripts/audit_greedy_repositioning.py

completion_percent=round(100 * len(completed) / len(users), 2),
mean_wait_seconds=round(float((completed.pickup_time - completed.rq_time).mean()), 2))
```
### Initial Results
| Post-warm-up metric               | Baseline |   Greedy |
| --------------------------------- | -------: | -------: |
| Requests                          |    1,187 |    1,187 |
| Completed                         |      749 |      816 |
| Completion rate                   |   63.10% |   68.74% |
| Mean pickup wait, completed trips | 322.62 s | 309.80 s |
## Configuration and Execution
### Runner
```python
evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py
```

### Configuration
```python
evaluation/studies/fleeteval_manhattan/scenarios/constant_config_repo_greedy_tlc_15min.yaml

evaluation/studies/fleeteval_manhattan/scenarios/constant_config_repo_greedy_gaussian_tlc_15min.yaml
```

#### Simulation and routing
| Parameter                                            | Meaning                                                                                                                                                               | Why we chose it                                                                                                   |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `sim_env: ImmediateDecisionsSimulation`              | Each request receives an offer and immediately accepts or rejects it before the next request is processed.                                                            | Matches an immediate booking service and works with `PoolingIRSOnly`.                                             |
| `network_type: NetworkTTMatrix`                      | Looks up precomputed node-to-node travel times and distances.                                                                                                         | Makes the many routing-cost queries needed for assignment fast.                                                   |
| `network_name: Manhattan_2019_corrected`             | Selects our 4,411-node Manhattan road network.                                                                                                                        | The supplied demand and zone mappings reference this network.                                                     |
| `nw_dynamic_f: 2018-11-12_mean_tt_factor_hourly.csv` | Applies a traffic scaling factor to the base travel times. Despite “hourly” in the name, this file uses a **constant daily-average factor**, approximately `2.53281`. | Preserves the original baseline’s traffic assumptions. It does not simulate congestion generated by our vehicles. |
| `demand_name: Manhattan_2018`                        | Selects the dataset containing requests derived from November 2018 TLC trips.                                                                                         | This is our Manhattan evaluation dataset. The separate scenario CSV selects the actual request file.              |
| `random_seed: 0`                                     | Controls random initialization and other stochastic choices.                                                                                                          | Makes runs reproducible and keeps comparisons on the same seed.                                                   |
#### Time window and passenger decisions
| Parameter                   | Meaning                                                                                      | Why we chose it                                                     |
| --------------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `start_time: 25200`         | Start at 07:00:00; times are seconds after midnight on the demand clock.                     | Covers the morning period used in our baseline.                     |
| `end_time: 36000`           | Stop processing new demand at 10:00:00. Already assigned trips can finish afterward.         | Gives a three-hour request window.                                  |
| `time_step: 30`             | **Advance the simulation in 30-second steps. Request times are floored to this resolution.** | A manageable initial timing resolution, retained for comparability. |
| `user_max_decision_time: 0` | Passengers make booking decisions immediately.                                               | Required by `ImmediateDecisionsSimulation`.                         |
#### Output and fleet
| Parameter                                     | Meaning                                                                                                | Why we chose it                                                                                                                                   |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `route_output_flag: true`                     | Records complete vehicle routes.                                                                       | Lets us inspect actual movement and diagnose routing issues.                                                                                      |
| `replay_flag: true`                           | Records node-passing times for trajectory inspection and replay.                                       | Supports movement auditing; it does not automatically launch an animation.                                                                        |
| `nr_mod_operators: 1`                         | One mobility operator controls the fleet.                                                              | Keeps the experiment focused on assignment and repositioning, without competition between operators.                                              |
| `rq_type: BasicRequest`                       | A passenger accepts the available offer from the operator.                                             | Avoids adding an uncalibrated behavioral choice model. Passengers do not independently reject offers because of price or perceived inconvenience. |
| `op_module: PoolingIRSOnly`                   | Assigns each new request by trying feasible pickup/drop-off insertions into current vehicle schedules. | Provides a simple assignment baseline that does not need a mathematical-programming solver.                                                       |
| `op_fleet_composition: {default_vehtype: 80}` | Creates 80 vehicles using the `default_vehtype` definition, which has four passenger seats.            | This was our initial supply assumption. **It is not a calibrated estimate of historical Manhattan fleet supply.**                                 
#### Assignment Objective (Passenger Assignement, not zone/fleet assignment)
| Parameter                               | Meaning                                                                                     | Why we chose it                                                                                                                 |
| --------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `func_key: distance_and_user_times_man` | Combines vehicle distance cost and passenger time cost, with a reward for serving requests. | Accounts for operator efficiency and passenger experience.                                                                      |
| `vot: 0.45833`                          | Weight applied to passenger time, including waiting and riding time in this objective.      | Retains the original baseline’s coefficient. Higher values place more emphasis on reducing passenger time relative to distance. |
| `dc: 0.0694`                            | Weight applied to vehicle distance.                                                         | Retains the baseline coefficient. Higher values favor saving vehicle distance relative to passenger time.                       |
#### Service Constraints
|Parameter|Meaning|Why we chose it|
|---|---|---|
|`op_min_wait_time: 0`|Allows pickup immediately after a request, if a vehicle can reach it.|Imposes no artificial minimum delay.|
|`op_max_wait_time: 480`|Maximum permitted pickup wait: eight minutes.|Establishes a finite service promise and prevents distant vehicles from accepting arbitrarily late pickups. Retained from the baseline.|
|`op_max_detour_time_factor: 40`|Allows a 40% increase over the direct-trip-plus-boarding baseline when constructing the trip-duration limit.|Allows pooling while bounding passenger inconvenience. `40` means 40%, not a multiplier of 40.|
|`op_const_boarding_time: 30`|Adds a base 30-second service-stop duration for pickup/drop-off handling.|Represents time spent handling passengers rather than treating stops as instantaneous.|
|`op_add_boarding_time: 0`|Adds no extra duration for additional requests sharing an existing service stop.|Simplifies the initial experiment; this assumption could be refined later.|
#### Repositioning Policy and Timing
| Parameter                                 | Meaning                                                                                                            | Why we chose it                                                                                  |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| `op_repo_method: GreedyZoneRepositioning` | Moves surplus idle vehicles toward forecast zonal shortages, considering shorter travel-time moves first.          | Gives us a transparent, solver-free baseline and a replaceable policy interface.                 |
| `op_repo_timestep: 900`                   | Calls the repositioning controller every 15 minutes.                                                               | Tests your desired slower strategic decision interval while movement continues every 30 seconds. |
| `op_repo_horizons: [0, 900]`              | Plans for the interval from **now through 15 minutes ahead**. These are offsets in seconds, not absolute times.    | Aligns the planning horizon with the decision interval.                                          |
| `op_repo_lock: false`                     | Leaves repositioning targets unlocked. Our adapter removes optional targets when a passenger booking is confirmed. | Gives passenger service priority over completing an empty repositioning trip.                    |
#### Forecasting and Zones
| Parameter                                              | Meaning                                                                                                    | Why we chose it                                                                                                                                            |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `op_fc_type: myopic`                                   | Projects recently observed request patterns into the future.                                               | Uses information available during the simulation rather than reading future demand.                                                                        |
| `op_temporal_resolution: 900`                          | For this forecast, uses a 15-minute lookback window. Counts are scaled to the requested forecast duration. | Matches the 15-minute planning horizon, so recent 15-minute demand estimates upcoming 15-minute demand.                                                    |
| `zone_system_name: Manhattan_Taxi_Zones_repositioning` | Uses the supplied 63 TLC taxi-zone memberships, augmented with representative road nodes.                  | Aligns repositioning geography with TLC data while keeping detailed node-level routing.                                                                    |
| `op_weight_on_fc: 1.0`                                 | Converts forecast requests into target vehicle supply: `target = ceil(1.0 × forecast requests)`.           | Provides an easy-to-understand initial rule. **It is uncalibrated** and does not explicitly model vehicle turnover or pooling capacity within the horizon. |
## Manhattan Roads + Travel Time Config
```python
FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv

FleetPy/data/networks/Manhattan_2019_corrected/2018-11-12_mean_tt_factor_hourly.csv

demand_name: Manhattan_2018
network_name: Manhattan_2019_corrected
rq_file: 2018-11-12_sample_5_1.csv
```

| Filename component | Meaning                           |
| ------------------ | --------------------------------- |
| `2018-11-12`       | Date of the source taxi trips     |
| `sample_5`         | Pre-generated 5% random sample    |
| Final `_1`         | Seed used to generate that sample |
#TODO: Add the source for taxi trips data


## Other Config Settings
FleetEval/evaluation/scripts/analyze_manhattan.py
Define a warmup period: `28800` means 08:00. The simulation starts at `25200`, or 07:00.
- 'post_warmup_requests': metrics(u[u.rq_time >= 28800])



##LLM, Event_stream_generator and event_ingestor integration:

To use LLM, First run evaluation/studies/fleeteval_manhattan/Event_Ingestor_and_Generator
/CSE_542_AMS560_AI_Colab.ipynb (the first cell)on google colab or kaggle, and copy and paste the link into the below command

Run the second cell to make sure google colab/kaggle doesn't time out.

RUN: 
FOR BOTH STREAM GENERATOR/INGESTOR:	

evaluation/studies/fleeteval_manhattan/run_greedy_repositioning.py --llm-url [put the llm_url]


FOR STREAM GENERATOR ONLY:

run_everything.py --mode generator --output-file raw_stream.jsonl --llm-url https://<your-colab-tunnel>.trycloudflare.com

FOR INGESTOR ONLY:

run_everything.py --mode ingestor --input-file raw_stream.jsonl --llm-url https://<your-colab-tunnel>.trycloudflare.com


IMPORTANT NOTICE:
THE LLM is very slow for this simulation, only handling a maximum of 15 LLM calls/generations/etc. per live minute. For simulation, we should
lower them drastically due to the fact that the simulation would take many hours. 

To adjust configuration files to limit LLM usage, go to:

\evaluation\studies\fleeteval_manhattan\Event_Ingestor_and_Generator\

config.txt --> adjust generator settings:

"llm_usage_scale": 0.5 <-- how often we use LLM (0.5 is 50% of the time)

"output_rate": 1.0, <-- How often a specific source emits a message (per second)


file_event_ingestor_config.json --> adjust ingestor settings

 "LLM_usage" : 0.0 <-- 0 rules/formula only | 0.5 = LLM parsing + formula | 1.0 = full LLM scoring 

"llm_usage_scale": 0.85 <-- How often an message is routed to LLM 


"llm_fast_path": false <--True is trusted sources bypass LLM usage



"batch_min": 1 ->  Controls how often EventIngestor wakes up in simulated minutes. Probably raise this to 15 minutes for 15 minute frequency for ingesting "llm_pack_size": 8 -> 8 messages/llm prompt Colab requests into 1 combined request.
"llm_cache_size": 8192 -> keep at 8192: Caches prior LLM prompt responses in memory so repeated message texts never trigger duplicate remote calls.'



TO RUN using GEMINI API KEY:

GEMINI API KEY (choose one):
    1) Bash/Zsh:   export GEMINI_API_KEY="your-api-key"
    2) PowerShell: $env:GEMINI_API_KEY="your-api-key"
to run everything:
python3 run_everything.py --llm-provider gemini 


For gemini api key, the performance is roughly the same. 

