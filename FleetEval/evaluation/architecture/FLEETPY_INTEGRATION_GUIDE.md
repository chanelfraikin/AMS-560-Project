# FleetPy integration guide

Reviewed November 17, 2026 against the local checkout. This is a source-level architecture review, not validation of every selectable algorithm. The first Manhattan baseline is the only Manhattan configuration exercised so far. No new simulations or FleetPy source modifications accompany this review.

## Recommended boundary

Keep demand generation, historical traffic calibration, forecast production, and experiment accounting in the project. Use FleetPy for request lifecycles, vehicle movement, dispatch, plan feasibility, and execution of repositioning commands. Implement small adapters for forecasts and repositioning. Keep realized demand, forecast information, and actual traffic distinct.

```text
Historical trips + synthetic events -> realized request schedule -> FleetPy Demand
Historical traffic + traffic events -> routing engine -> movement and dispatch
Observed history -> prediction model -> forecast adapter -> reposition controller
                                                   FleetPy vehicle state -> controller
All request / vehicle / action logs -> cost ledger -> paired forecast comparison
```

A forecast changes decisions; it must not replace the customers who actually arrive. Otherwise comparing predictions changes the experiment's ground truth. Synthetic events can alter realized demand, traffic, and what the controller knows; give those three effects separate settings and seeds.

## Module map: coverage of the framework

| Family | Role | Relevance / decision |
|---|---|---|
| Simulation environments (`ImmediateDecisionsSimulation`, `BatchOfferSimulation`, broker environments, `RLBatchOfferSimulation`) | Order movement, network updates, arrivals, offers, acceptance, and controller triggers | Essential orchestration. Keep immediate decisions initially. A custom stepping wrapper is needed only for online interaction; the RL environment is not automatically a generic external-control API. |
| `FleetSimulationBase` | Load scenario/data/operators; maintain simulation state; execute loop and end-of-window drain | Essential. Preserve its lifecycle when adding injection or step controls. |
| `demand/demand.py` | Load/schedule actual requests; manage active/undecided/completed users | Primary customer input boundary. |
| `demand/TravelerModels.py` and specialized models | Acceptance, individual constraints, price sensitivity, parcels, intermodal behavior | `BasicRequest` for controlled experiments; more realistic behavior later needs calibration. |
| `routing/road` | Query times/distances, construct paths, advance vehicles | Primary historical traffic boundary. |
| `routing/road/NetworkBase.py` and `routing/pt` | Common routing contract and public-transport routing | Road implementations are the immediate target. Public transport is optional. |
| `fleetctrl/FleetControlBase.py` | Fleet state, request constraints, vehicle-plan assignment, trigger optional strategies | Primary operational interface; avoid bypassing its plan bookkeeping. |
| `PoolingIRSOnly`, batch fleet controllers | Match arriving requests to vehicle plans | Keep dispatch fixed while measuring repositioning forecast value. Batch assignment is a separate experimental variable. |
| `fleetctrl/pooling` | Insertion heuristics, batch optimizers, plan objectives | Relevant to dispatch and potential later policy work. Objective scores are not realized monetary costs. |
| `fleetctrl/planning` | `PlanRequest`, `VehiclePlan`, `RoutingTargetPlanStop`; time/capacity/stop feasibility | Essential for safe controller commands and feasible routes. |
| `fleetctrl/repositioning` | Choose where unused supply moves | Main custom-controller extension. |
| `fleetctrl/forecast` | Supply forecast queries and future request samples to strategies | Main prediction-model adapter. |
| `infra/Zoning.py` | Node-to-zone mapping and zone node/centroid selection | Use taxi zones initially for forecasts and actions; retain node-level execution. |
| `simulation/Vehicles.py`, `Legs.py`, related simulation objects | Execute vehicle route legs and passenger actions; record movement | Execution and diagnostics, generally retain unchanged. |
| `broker` | Mediate requests/offers among operators and modes | Keep basic single-operator broker; expand for competition or multiple services. |
| `fleetctrl/reservation` | Manage advance requests and revelation | Optional; needed if events include prebooked trips. |
| `fleetctrl/charging`, `infra` charging/depot facilities | Charging and infrastructure constraints | Optional until EV energy limits matter. SOC alone is not a calibrated energy/cost model. |
| `fleetctrl/fleetsizing` | Time- or utilization-based fleet activation | Hold fixed initially to isolate repositioning effects. |
| `fleetctrl/pricing` | Time/utilization-based price changes | Hold fixed initially; price-sensitive demand adds another feedback loop. |
| `ptctrl`, intermodal components | Public transport integration | Low immediate relevance. |
| `coupling` | SUMO/MATSim and other external simulation integration | Consider if endogenous congestion becomes a requirement; substantially more setup/calibration. |
| `evaluation`, `result_analysis`, `python_plots`, replay tools | Summaries, temporal analysis, diagnostics | Reuse outputs; add a project-specific cumulative ledger and counterfactual comparison. |
| `preprocessing` | Data/network preparation utilities | Useful references for ingestion and mapping; benchmark provenance still needs verification. |
| `misc` | Configuration, names/constants, class registries and loaders | Register adapters here or through the development extension mechanism. |
| `scenario_gui` | Scenario-authoring UI | Optional convenience; versioned configuration is sufficient. |

## 1. Customer demand

Entry point: `Demand.load_demand_file(...)` in `src/demand/demand.py`. Existing example columns are `request_id,rq_time,start,end`, with `start/end` network node indices. Optional attributes depend on request class. Our benchmark sample defaults passenger counts to one. Do not interpret sampled node locations as observed exact street pickup coordinates without checking preprocessing.

**First interface:** generate a FleetPy-compatible CSV from actual TLC trips plus synthetic requests, select `demand_name` and `rq_file`, and let the normal loader schedule it. Preserve source IDs and separately record event ID, sampling seed, parent historical record, and scenario date. Validate IDs, node reachability, timestamps, party size, and filters. The loader filters to the request horizon and floors request times to the internal timestep.

**Online interface, if needed:** implement injection before the environment retrieves new travelers for a step. Construct requests through the existing request factory and schedule them in the same future-request mechanism. `Demand.add_request(...)` exists, but it places requests in active/undecided stores; it is not a complete externally supported injection service. Validate offer delivery, decision deadlines, direct-route attributes, output recording, and cancellations end to end. Prefer offline event generation first.

Keep the **actual request stream** separate from a forecast file. Neither a zonal forecast nor an expected count creates actual customers automatically.

## 2. Travel time and historical traffic

`network_type` loads a registered routing class. `NetworkTTMatrix` is implemented in `src/routing/road/NetworkTTMatrix.py`; its data are the benchmark matrices, not a traffic-data service. Core methods include:

- `return_travel_costs_1to1(origin_position, destination_position, ...)`: cost/time/distance query.
- `return_best_route_1to1(...)`: route reconstruction.
- `move_along_route(...)`: physical movement over a timestep.
- `update_network(simulation_time, ...)`: activate scheduled time changes.

### Options

1. **Global historical factors:** existing hourly or 15-minute benchmark files. Cheap time-of-day baseline. The current daily-mean file is constant. Global factors cannot represent a localized closure or differing neighborhood congestion.
2. **Time-dependent matrices:** the matrix router accepts `travel_time_folder` schedules or timestamp-named folders with `tt_matrix.npy`. More spatial flexibility, substantial preprocessing/memory. Verify route reconstruction, edge movement, and distance consistency when matrices change: arbitrary fitted OD times need not describe a consistent road graph. Source updates travel-time matrices, so do not assume distance tables also change with the selected fastest path.
3. **Time-dependent edge weights:** `NetworkBasic` and cached/C++ variants provide graph-routing alternatives. Calibrated edge weights support local congestion, closures, changed paths, and event footprints more naturally. Verify their input formats, cache invalidation, movement semantics, and runtime before switching.
4. **External calibrated traffic simulation:** SUMO/MATSim coupling if fleet/background traffic must affect congestion endogenously. More complexity; historical fidelity still depends on calibration.

### Recommended accuracy process

Start with the historical time-varying factors as a baseline, then assess whether spatial calibration is necessary. Reconstruct historical date/time semantics, benchmark zone-to-node mapping, pickup/drop-off durations, and matching filters. Calibrate on training dates and evaluate held-out dates and OD/time strata. Report MAE, bias, tail errors, coverage, and uncertainty; avoid percentage errors dominated by very short trips. Compare direct trip durations separately from waiting, boarding, and pooled detours. Benchmark request CSVs lack observed trip durations, requiring a join or raw TLC pipeline.

Validate travel predictions **and vehicle execution** across time-change boundaries, including trips spanning them. Existing operator travel-time-update warnings and six route-transition warnings are unresolved. Check plan feasibility refresh and actual route continuity before declaring historical reliability. A snapshot-time query is not automatically a full departure-time-dependent path forecast across future congestion changes.

Synthetic traffic events should modify explicit edge conditions or coherent matrices, separately from extra customers. The basic router does not infer congestion from increased requests. Record actual traffic and any traffic forecasts available to the controller separately to avoid attributing traffic uncertainty to demand prediction.

## 3. Forecasts and your repositioning controller

### Forecast adapter

`ForecastZoneSystemBase` defines `get_trip_departure_forecasts`, `get_trip_arrival_forecasts`, `get_trip_od_forecasts`, `draw_future_request_sample`, and observation/time-trigger methods. Implement only using the precise signatures expected by the chosen strategy, with explicit errors for unsupported calls. Departures correspond to request origins; verify arrival semantics: the perfect model groups destination zones by request time, rather than predicting realized vehicle drop-off times.

Registered choices:

- `perfect`: reads future realized requests directly; useful oracle-information comparator.
- `perfect_dist`: perfect-forecast distribution variant; inspect sampling behavior before use.
- `myopic`: uses observed recent demand; useful simple comparator.
- `perfect_o_random_d`, `perfect_o_myopic_d`: isolate origin/destination forecast assumptions.
- `aggregate_o_and_d`: file-based zonal origin and destination counts (`AggForecastZoneSystem`).
- `aggregate_o_to_d`: file-based OD counts (`ODForecastZoneSystem`), columns `time,o_zone_id,d_zone_id,trips`.
- `perfect_trips`: registry alias for the aggregate reader; its name does not make an arbitrary file an oracle.
- `MATSimIterationForecast`: specialized coupling use.

For your model, start with a custom forecast adapter returning expected counts by zone/OD for a requested horizon. Log `issued_at`, target window, forecast version, and information cutoff. File readers alone do not enforce forecast-vintage restrictions: loading a full file must not reveal revised forecasts before their issuance. The development forecast registration branch in `init_modules.py` appears to update a dictionary with itself instead of the main registry; verify/fix this path if using it.

### Direct policy adapter

Subclass `RepositioningBase` and register it under a new `op_repo_method`. Its main method is `determine_and_create_repositioning_plans(sim_time, lock=None)`. It assigns plans and returns IDs of changed vehicles. Base initialization loads a forecast-enabled zone system and provides the routing engine and fleet-controller reference.

At each scheduled callback:

1. Read `fleetctrl.sim_vehicles` and `fleetctrl.veh_plans`: positions, occupancy, commitments, and current targets. Query available/incoming/repositioning supply with the base helper, checking its assumptions rather than treating all incoming vehicles as immediately controllable.
2. Query the forecast adapter with an explicit horizon; pass only permitted state/history to an external controller. Built-in perfect forecasts have future access intentionally; your normal controller should not.
3. Obtain actions: zone-to-zone counts, explicit `(vehicle_id, destination_node)` pairs, or target distributions translated by an allocator.
4. Validate controllability, reachability, reservations, capacity/plan constraints, and action budget. Default to idle/uncommitted vehicles for initial integration.
5. Convert commands into `RoutingTargetPlanStop(..., planstop_state=REPO_TARGET)` objects and submit through `fleetctrl.assign_vehicle_plan(...)`. Preserve existing commitments and check feasibility; do not write vehicle coordinates or assigned routes directly.
6. Return changed IDs and log commanded, accepted, rejected, superseded, and executed actions.

The base helper `_od_to_veh_plan_assignment(...)` can select a destination node and a vehicle. It randomly selects among candidate vehicles; pass a singleton candidate list to select a specific vehicle and `destination_node` to select an exact location. It appends a stop, so replacing an old reposition target requires deliberate handling rather than repeatedly appending targets. Inspect locking carefully: `lock=True` also invokes `lock_current_vehicle_plan`. Prefer interruptible repositioning for customer-responsive operation, then test how the chosen dispatcher handles diversion. These underscored helpers are internal implementation points, not stable public APIs.

If your controller runs outside Python, wrap it with a local request/response adapter, define latency/timeouts and a no-action fallback, and use simulated-time deadlines. FleetPy does not supply a general ready-made remote repositioning endpoint.

### Activation parameters

- `op_repo_method`: registered custom policy name.
- `op_repo_timestep`: policy invocation interval in seconds; align with internal simulation steps. Fleet control can also trigger repositioning after fleet activation.
- `op_repo_horizons`: strategy horizon definition, e.g. `[0, 1800]`; interpretation depends on selected strategy.
- `op_repo_lock`: locking policy.
- `op_zone_system`: installed node-to-zone mapping, e.g. `Manhattan_Taxi_Zones`, present in the installed benchmark.
- `op_fc_type`: forecast adapter name, e.g. `perfect`, `myopic`, or custom.
- `op_temporal_resolution`: forecast aggregation interval.
- `op_forecast_f`: forecast filename for file-based readers, with required directory layout/schema.

Existing repositioning families include Pavone balance-based strategies, density frontiers, linear hailing rebalancing, Alonso-Mora repositioning, and multistage sampled ride-pooling strategies. Use them as comparators or implementation references; some require optimization solvers and additional settings. Keep one policy fixed and change its forecast to measure forecast value. Replacing both policy and forecast measures their combined effect.

## 4. Accumulated cost of prediction error

FleetPy's standard evaluation computes distance-based variable costs, vehicle fixed costs, revenues, emissions, waiting, and service metrics. The vehicle file currently specifies daily fixed cost 2,500 cents and distance cost 25 cents/km; these are benchmark assumptions. Inspect fixed-cost allocation for a short simulation: standard evaluation charges the configured vehicle fixed costs, not necessarily an hourly prorated amount. Do not use minimum fare 100 as a calibrated NYC fare or the assignment objective as realized cost.

Implement a project ledger over request and vehicle events:

`C(t) = c_km * vehicle_km(t) + c_hour * vehicle_hours(t) + c_wait * passenger_wait_hours(t) + c_delay * passenger_excess_ride_hours(t) + c_reject * rejected_requests(t)`

Choose and document coefficients. Report operator cash costs and service penalties separately before optionally summing them. Avoid double-counting energy already included in per-km costs, labor already included in fixed costs, or revenue loss already represented by a rejection penalty. Reposition distance is a subset of total distance, not an additional distance charge. Report it separately as a diagnostic. Use onboard passengers, not request counts, when parties differ in size.

Record increments and cumulative totals, with request/vehicle IDs, interval, event time, action ID, status, and cost component. Allocate route-leg distance across bins using trajectory information or an explicit approximation; do not place an entire spanning leg's cost at its start without saying so. Standard outputs do not provide a turnkey forecast-error regret ledger.

### Paired counterfactual design

For each realized historical/event scenario, run:

A. No repositioning.
B. Same repositioning policy with a myopic forecast.
C. Same policy with your predicted forecast.
D. Same policy with an oracle forecast of the realized demand.

Keep actual requests, traffic, initial vehicles, service rules, dispatch, and random streams fixed. Use separate keyed random streams where policies consume different numbers of random draws; merely matching a global seed is insufficient in general. Use identical node samples and event realizations.

Define `R(t) = C_predicted(t) - C_oracle(t)`. This is realized incremental cost relative to an oracle-informed version of the same policy, not a guarantee of globally optimal regret. It may be negative: a heuristic can make worse decisions with perfect information. Separate predictive accuracy (count/OD errors) from operational impact (extra distance, waits, rejection, lost revenue). Underprediction and overprediction can have very different effects even with equal count MAE.

The built-in `perfect` forecast is an oracle only for the representation/horizon it exposes, and scheduled synthetic requests must be visible to it consistently. A fully preloaded offline event scenario is easiest for a clean oracle. If the oracle sees events unavailable to ordinary forecasts, explicitly label that information advantage.

Use a demand observation horizon followed by a common completion/drain rule. FleetPy drains assignments past `end_time`; define whether cumulative costs include the drain and include it identically in all paired runs. Penalize rejected requests once, distinguish outstanding from rejected, and report horizon-sensitive outcomes. Repeat across dates, event severities, forecast errors, and seeds; summarize paired differences and uncertainty, not only one run.

## Suggested implementation order

1. Resolve route warnings, test time-dependent traffic/controller refresh, and establish held-out historical travel-time accuracy.
2. Add the zonal forecast adapter and an auditable simple repositioning policy. Demonstrate exact vehicle/target commands, interruption, and preserved passenger commitments.
3. Add cumulative cost accounting and run no-reposition / myopic / predicted / oracle comparisons on identical realized demand.
4. Add historically informed synthetic demand offline; then coherent local traffic events if required.
5. Add online injection or external controller transport only when the product requires it.

## Source pointers

All paths below are relative to workspace root:

- `FleetPy/src/misc/init_modules.py`: registered module families and loaders.
- `FleetPy/src/misc/globals.py`: configuration key names and directories.
- `FleetPy/src/ImmediateDecisionsSimulation.py`: per-step execution ordering.
- `FleetPy/src/FleetSimulationBase.py`: initialization, loop, drain, outputs.
- `FleetPy/src/demand/demand.py`: request loading and scheduling.
- `FleetPy/src/routing/road/NetworkTTMatrix.py`: factors, changing matrices, route queries/movement.
- `FleetPy/src/fleetctrl/FleetControlBase.py`: strategy initialization, time triggers, assignment bookkeeping.
- `FleetPy/src/fleetctrl/repositioning/RepositioningBase.py`: policy contract and plan helper.
- `FleetPy/src/fleetctrl/forecast/ForecastZoneSystemBase.py`: forecast contract.
- `FleetPy/src/fleetctrl/forecast/{PerfectForecastZoning,AggForecastZoning,ODForecastZoneSystem}.py`: oracle/file adapters.
- `FleetPy/src/fleetctrl/planning/VehiclePlan.py`: route-target stops and feasibility.
- `FleetPy/src/evaluation/standard.py`: built-in financial/service evaluation.
