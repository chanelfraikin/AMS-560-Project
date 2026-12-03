# FleetPy feasibility evaluation

## Objective and scope

Evaluate FleetPy as the operational engine for replaying NYC TLC demand and augmenting it with historically informed synthetic events. Historical demand fidelity, travel-time accuracy, operational behavior, and performance are separate acceptance questions. The previously discussed 15-minute interface is out of scope; no architecture depends on it.

Baseline source: FleetPy checkout at `c813728b6d188df8dd7fd5d3d36dcb0a55c898a2`. Record any subsequent source changes. Dataset: https://zenodo.org/records/15187906 (Manhattan benchmark v1.0). Upstream: https://github.com/TUM-VT/FleetPy.

## Milestones

1. **Run basic Manhattan simulation.** Verify dependencies and data, use a separate study with immediate insertion assignment, one operator, sampled benchmark demand, and supplied travel-time matrices. Reconcile inputs and outputs, inspect trip and vehicle consistency, record runtime, and repeat with the same seed. See MILESTONE_1.md.
2. **Validate historical demand.** Document sampling, filtering, pickup/request-time interpretation, passenger counts, and zone-to-node mapping. Reconcile counts by time, origin, destination, and OD pair. Build a raw TLC conversion pipeline only after understanding the benchmark. Completed TLC trips measure observed served demand, not latent or unmet demand.
3. **Validate historical travel times.** Establish the provenance of network times and hourly factors. Compare direct-route predictions against historical trip durations on held-out dates. Report median absolute error, signed bias, and tail errors by time, distance, and sufficiently populated OD groups. Agree on acceptable errors before calibration. Exclude boarding and pooling detours from direct travel-time comparisons. Evaluate spatial calibration or changing matrices if global factors are insufficient.
4. **Prototype synthetic events.** First produce an offline combined demand file. Add a localized, time-bounded event using comparable historical OD distributions. Track event provenance and unique IDs. A zero-intensity event must reproduce the baseline. Options: simple count multiplier, historical resampling (recommended first realistic model), or a conditional statistical model. Then evaluate runtime injection only if the product requires it. Treat demand increases and congestion changes as separate explicit mechanisms.
5. **Assess scale and decide.** Increase demand, fleet size, and horizon; measure wall time and peak memory. Compare seeds, timestep sensitivity, initialization, and optional repositioning. Deliver a fit/gap assessment: use FleetPy as-is, use it with data/routing/event adapters, or select another core if accuracy or performance requirements cannot be met.

## Initial configuration decisions and alternatives

| Decision | Starting choice | Alternatives |
|---|---|---|
| Scope | Trips wholly within Manhattan | Greater NYC needs additional network and demand |
| Demand | One November 12, 2018 benchmark sample | Full benchmark; custom raw TLC ingestion |
| Horizon | 07:00–10:00; 07:00–08:00 warm-up | Short debug run; full day |
| Fleet | 80 vehicles, one operator, seed 0 | Fleet-size sweep; calibrated supply |
| Assignment | ImmediateDecisionsSimulation + PoolingIRSOnly | Original batch optimizer, with additional solver dependencies |
| Pooling | Preserve supplied vehicle capacity and simple pooling | Explicit exclusive-party service implementation; one seat is not equivalent for multi-passenger parties |
| Routing | NetworkTTMatrix and supplied constant daily-mean factor | Hourly factors; calibrated factors; time-dependent matrices |
| Timestep | 30 seconds | Compare 10 and 60 seconds after startup |
| Repositioning | Disabled | Benchmark repositioning after basic validation |
| Acceptance | BasicRequest, immediate decision | Calibrated behavioral acceptance model |
| Other features | Fixed fleet, no charging or dynamic pricing | Add only product-required features |

The initial fleet size, service constraints, pooling, and initialization are experimental assumptions, not a reconstructed NYC taxi market. A successful smoke test does not establish historical accuracy.

## Final evaluation artifacts

- Reproducible environment, source version, data checksum, and scenario files.
- Input audit and output accounting with explicit boundary handling.
- Travel-time validation and calibration report with held-out results.
- Synthetic event generator and reproducibility checks.
- Runtime/memory measurements and a documented fit/gap decision.

## Milestone 1 outcome

The first Manhattan run and same-seed repeat completed. See reports/MANHATTAN_RESULTS.md for accounting, performance, and warnings. All custom studies, scripts, plans, and reports live under evaluation/. Symlinks in FleetPy/studies preserve the framework's expected layout; benchmark inputs remain in FleetPy/data.
