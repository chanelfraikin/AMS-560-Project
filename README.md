# Reliable LLM Event Interpretation for Dynamic Fleet Optimization

AMS 560, Group 8. This folder holds the design docs (`docs/`), the code (`src/`), the NYC taxi data it runs on (`data/`), and experiment outputs (`results/`).

## System flow chart

![System flow chart](docs/system_flowchart.png)

**Figure 1. How the system works.** A taxi fleet has to decide where to send its cars before a big event lets out, but all it knows about the event comes from noisy text: tweets, news snippets, venue feeds. Some of that text is wrong. The system reads the text, keeps a running estimate of where the event is, when it ends and how big it is, and turns that estimate into a repositioning plan. The new part, shown in green, is that before acting it asks "which of these three facts would cost us the most if it were wrong?" and spends its limited fact-checking effort on that one. Blue boxes are the test rig that creates the scenario and scores the result. Pink boxes are the ordinary pipeline. Arrows show what each part sends to the next. Everything repeats every 15 minutes of simulated time.

## What is inside each box

| Box | What it is | What it does, in plain terms |
|---|---|---|
| **01 Event Stream Generator** (blue) | The fake internet. | Takes the true event, for example "concert at Madison Square Garden, ends 7:30 pm, 15,000 people", and writes a stream of short messages about it in the style of tweets, news and venue feeds. On purpose it slips in mistakes of one chosen kind: a single wrong message, one wrong message copied by several accounts, early messages that have gone stale, or a stream where every other message disagrees. Because we wrote the mistakes ourselves, we always know the truth. |
| **02 Experiment Harness** (blue) | The referee. | Sets up a scenario, runs the whole system through it, and scores it. The score is *regret*: how much more the fleet spent than an ideal fleet that knew the true event all along. It also runs the same scenario under each fact-checking strategy so they can be compared fairly. |
| **03 Event Ingestor + Event State Predictor** (pink) | The reader. | Reads every message, pulls out the three facts it may contain (where, when it ends, how many people), and combines them into a belief. Trustworthy sources count more, copies of the same message count less, and old messages fade. The result is not one answer but a set of possibilities with probabilities, for example "70% Madison Square Garden, 20% Garment District, 10% other". When asked, it can go to a trusted source to check one specific fact. |
| **04 Demand Predictor** (pink) | The forecaster. | Estimates how many taxi pickups each neighbourhood will see in the next 15 minutes. It starts from what normally happens at that time on that weekday and adds the extra pickups the event will cause around its venue when it ends. It can be asked "and if the venue were somewhere else?" which is what makes the green boxes possible. |
| **05 Fleet + Scenario Simulator** (pink) | The world. | Holds the truth. It replays real March 2026 taxi demand for the chosen evening, adds the true event, moves the taxis the way the plan says, matches them to passengers, and reports what it really cost: wasted driving plus fares lost where no taxi was available. It is also the source of the true event state: the fake internet writes about the event the simulator holds, so the text and the world always describe the same event. |
| **06 Optimizer** (green) | The planner. | Given where the taxis are and where demand is expected, works out the cheapest way to move taxis between the 66 Manhattan zones. It is fast enough to be run twenty or thirty times per step. |
| **07 Fleet + Verification Controller** (green) | The decision maker. | Takes the belief and the forecast, asks the optimizer for a plan, then tests that plan against the alternatives: what if the venue is really the second-most-likely place, what if it ends 30 minutes later, what if the crowd is twice as big? Each test re-runs the optimizer and measures how much the plan would lose. The fact whose error would hurt most is the one it sends back to be checked. It then re-plans with the checked belief and sends the final plan to the simulator. |

## What the arrows mean

- **true event state** (simulator to generator): the event the fake internet writes about. The simulator, not the controller or the harness, holds the ground truth.
- **error spec + seed** (harness to generator): which kind of mistake to plant, and the random seed so a run can be repeated.
- **report stream** (generator to ingestor): the messages, each with its text, source type and time.
- **belief** (ingestor to predictor and controller): the current probabilities for where, when and how big. The forecaster uses the single most likely values; the controller uses the full set of alternatives.
- **counterfactual event values / demand by zone** (controller and predictor): the controller asks "what would demand look like if this fact were different?" and gets a forecast back for each alternative.
- **fleet n, demand d / plan x, predicted cost** (controller and optimizer): the controller sends the taxi positions and a demand forecast; the optimizer returns the cheapest plan and what it expects it to cost.
- **verify_request(attr)** (controller to ingestor): "please check this one fact." This is the controller's feedback to the reader: it names which dimension of the event state to update its belief on. The ingestor consults a trusted source and updates the belief.
- **plan x_ij / sim_state** (controller and simulator): the plan says how many taxis move from each zone to each other zone; the simulator replies with the new positions and the time.
- **scenario / true cumulative cost** (harness and simulator): the harness tells the simulator which evening and which true event to replay, and collects the real cost at the end. From then on the simulator owns the true event.
- **predicted cumulative cost** (optimizer to harness): what the system *thought* its plans would cost, so predicted and real costs can be compared.

## The four fact-checking strategies being compared

1. **none**: never check anything.
2. **generic**: check the three facts in turn, regardless of whether they matter.
3. **confidence**: check whichever fact the reader is least sure about.
4. **decision-aware** (ours): check whichever fact would cost the most if it were wrong.

Early results, one scenario and one random seed, are in `docs/00_system_overview.txt` section 8. With only two checks allowed per evening, the decision-aware strategy roughly halved the loss of the other two on stale timing and crowd-size errors, and that ordering held when the cost of moving a taxi was halved or doubled. Differences under about $150 on an $80,000 evening are noise.

## Status

### Done

- **Data.** NYC TLC yellow-taxi trips for March and April 2026, the zone table and the zone shapes, processed into 66 Manhattan zones with centroids, a travel-time matrix, mean fares per zone, and pickups and dropoffs per zone per 15 minutes (`data/processed/`).
- **All seven components** implemented in `src/`, each with a self-test that passes on the real data: event stream generator, experiment harness, event ingestor and belief, demand predictor, fleet simulator, optimizer, and the fleet plus verification controller.
- **Proposal feedback applied.** Three attributes only (location, end time, crowd size), decision sensitivity defined as expected regret measured by re-solving the optimizer, novelty framed as applying decision-aware verification to LLM-interpreted event streams.
- **Experiment pipeline.** Four verification policies, an oracle baseline, regret as the headline metric, the 3 x 3 x 4 error grid, parallel seeds, and a config file saved beside every results CSV. Quick grids run and documented in `docs/00_system_overview.txt` section 8, including a first cost-per-minute sweep (0.25, 0.50, 1.00) that leaves the policy ranking unchanged.
- **LLM infrastructure, no model needed yet.** A local-model backend for Qwen3-8B through Ollama or vLLM, a cache so each unique message is read once, a three-step pipeline (dump, extract, score), a paraphrase bank for varied wording, and a dry-run mode that tested the whole path end to end.
- **Design docs** for every component plus the system overview (`docs/`), the annotated flow chart (`docs/system_flowchart.png`), pinned `requirements.txt`, and `.gitignore`.

### To do: the steps to the final results, in order

Steps 1 to 3 are the critical path and need no cluster. Everything after mostly runs what already exists.

1. **Build the real event table.** Collect every March and April 2026 event at the Manhattan venues in the zone map with date, scheduled end time and attendance. NBA and NHL box scores publish attendance per game, which covers most Madison Square Garden nights; venue calendars cover concerts. A few dozen rows in `data/events.csv`. About two hours. Until this exists, everything on the event side is synthetic.

2. **Check the signal and calibrate.** For each event, compare pickups around the venue in the 45 minutes after it ends with the baseline for that weekday and time. This answers the meeting's question of whether demand spikes match real events, and replaces the guessed taxi share (15 percent) and pickup timing kernel with fitted values. The fitting helper in the demand predictor already exists. About half a day.

3. **Pick the scenario evenings.** Three to five real evenings spanning small to sold-out events, set as the harness's scenarios. Fit the demand baseline on April and replay March so nothing leaks between them.

4. **Settle the parameters in one meeting.** Repositioning cost per taxi-minute, verification budget per scenario, fleet scale, idle penalty, zone count. Record the choices in the config; the cost sweep in step 7 covers sensitivity to the first one.

5. **Move to the cluster.** Initialize git and push, create the environment from `requirements.txt`, and run the dry-run pipeline there on CPU to prove the setup. Then the GPU job: dump the messages, extract them once with Qwen3-8B, score. This produces the extraction accuracy table and the claim cache. The two job scripts (GPU extract, CPU grid) still have to be written.

6. **Build the paraphrase bank** in the same GPU session, about 16 model calls, so the messages the model reads are not all identical template text.

7. **Run the full grid.** Three attributes, three error sizes, four stream conditions, four policies, five seeds, each scenario, from the cache with parallel workers, under both budget settings and the cost-per-minute sweep (0.25, 0.50, 1.00). Minutes on a cluster node, about an hour per scenario on a laptop.

8. **Analyze.** RQ1: regret and the predicted-versus-true cost gap against error size per attribute, together with the extraction accuracy that fed it. RQ2: regret against policy at fixed budget, with verifications used. State the caveats: synthetic text, one city, zone-level simulator. Optional controller extension if time allows: look-ahead sensitivity over the next few steps, since under the current demand model the location only matters in the 45 minutes after an event ends.

9. **Write and present.** The figures come straight from the results CSVs and the config files saved beside them, which record exactly what produced each number.

## Code map

| File | Component | Role |
|---|---|---|
| `src/contracts.py` | shared | data types and constants every module agrees on: zones, event, report, claim, belief, cost model |
| `src/build_inputs.py` | data | turns the raw TLC files into `data/processed/` |
| `src/event_stream_generator.py` | 01 | report streams with injected errors; paraphrase bank support |
| `src/experiment_harness.py` | 02 | wires everything for one run; oracle; grids; CSV plus config file |
| `src/event_ingestor.py` | 03 | extraction (regex or model), belief update, verification, claim cache |
| `src/demand_predictor.py` | 04 | baseline plus event effect; fitting helper |
| `src/fleet_simulator.py` | 05 | 15-minute zone-level simulator |
| `src/fleet_optimizer.py` | 06 | transportation LP |
| `src/fleet_controller.py` | 07 | sensitivities and the four verification policies |
| `src/llm_backend.py` | model | one interface for Qwen3-8B through Ollama or vLLM, the Anthropic API, or a dry run |
| `src/llm_pipeline.py` | model | dump, extract, score, paraphrase: the model runs once per unique message |
| `src/run_system.py` | demo | one scenario step by step, then all policies compared |
| `src/draw_flowchart.py` | docs | regenerates the flow chart |

Each module has a self-test: run it directly, for example `python -I src/fleet_optimizer.py`.

## Data

`data/processed/` is committed and is all the code needs: the 66 Manhattan zones with centroids, the travel-time matrix, mean fares per zone, and pickups and dropoffs per zone per 15 minutes for March and April 2026. `data/taxi_zone_lookup.csv` is the TLC zone table.

The raw downloads are not committed, about 130 MB, and are only needed to rebuild `data/processed/`: the Yellow Taxi Trip Records for March and April 2026 and the Taxi Zone Shapefile from the NYC TLC trip record page. Place them in `data/` and run `python -I src/build_inputs.py 2026-03 2026-04`.

`data/events.csv` does not exist yet; it is step 1 of the plan above.

## Running it

```
~/opt/anaconda3/bin/python3 -I src/run_system.py              # one scenario, step by step
~/opt/anaconda3/bin/python3 -I src/experiment_harness.py --quick
~/opt/anaconda3/bin/python3 -I src/draw_flowchart.py          # regenerates the figure
```

To have a language model read the messages instead of the built-in regex, run the three-step pipeline in `src/llm_pipeline.py` once (dump the unique messages, extract them with Qwen3-8B on a GPU machine, score the accuracy) and pass the resulting cache to the harness with `--claims-cache`. The simulation itself never needs the model. Section 5b of `docs/00_system_overview.txt` has the commands.

Details for each component are in `docs/01` to `docs/07`; the overall design and data contracts are in `docs/00_system_overview.txt`. `requirements.txt` pins the Python packages.

## FleetEval experiments and decision history

The Manhattan simulation [work log](FleetEval/evaluation/WORK_LOG.md) tracks fleet calibration, forecast tests and repositioning experiments. The [decision record](FleetEval/evaluation/DECISIONS.md) explains the move from greedy and fairness variants to the general Surge Reservation policy, including service trade-offs and superseded settings. The latest [5% comparison dashboard](FleetEval/evaluation/studies/surge_policy_comparison/dashboard/index.html) compares greedy with five- and 15-minute Surge Reservation decisions for Midtown and Flatiron; earlier baselines remain preserved in their own studies.
