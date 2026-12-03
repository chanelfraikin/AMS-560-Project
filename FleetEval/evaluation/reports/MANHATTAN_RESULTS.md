# First Manhattan simulation: results

Date: October 31, 2026. **Functional baseline completed and reproduced**, with warnings requiring follow-up. Historical accuracy has not yet been established.

## Configuration and provenance

- FleetPy commit: `c813728b6d188df8dd7fd5d3d36dcb0a55c898a2`; no upstream source changes.
- User-supplied archive: `downloads/FleetPy_Manhattan.zip`; MD5 verified as `8b11882ae9c6d87f666bf6e006806744`.
- November 12, 2018; 07:00–10:00 request window. 07:00–08:00 is warm-up.
- Demand: 5% random sample, sampling seed 1; simulation seed 0. 10,700 source rows for the day; 1,661 in the window. No identical-node trips removed and no duplicate IDs.
- Demand file contains request ID, time, start node, and end node. Passenger counts default to one; original party sizes are not preserved in this file. It also lacks observed trip durations, so a separate historical join is needed for travel-time validation.
- 80 four-seat vehicles, one operator, immediate insertion pooling, no repositioning. Maximum wait 480 seconds; boarding 30 seconds; 40% detour allowance. Uniform random starting locations; this is not a calibrated supply distribution.
- Internal timestep 30 seconds. Loaded request times are floored to that timestep.
- 4,411 network nodes; travel-time and distance matrices both 4,411 × 4,411, finite and nonnegative. Demand node references are valid.
- Travel times use a constant daily-average factor of **2.532810987436982**. The `mean_tt_factor_hourly` filename does not mean hourly variation. The dataset README describes calibration against observed average TLC durations; this is not independent accuracy validation.

## Outcomes

| Metric | All requests, 07:00–10:00 | Post-warm-up requests, 08:00–10:00 |
|---|---:|---:|
| Requests | 1,661 | 1,187 |
| Completed, including post-cutoff drain | 1,083 | 749 |
| Completion rate | 65.20% | 63.10% |
| Explicitly rejected | 578 | 438 |
| Mean pickup wait, completed requests | 312.21 s | 322.62 s |
| Median pickup wait, completed requests | 331.95 s | 345.66 s |
| 95th percentile pickup wait, completed requests | 469.31 s | 471.00 s |
| Mean onboard time, completed requests | 773.93 s | 764.02 s |

These are pooled-service outcomes under arbitrary initial fleet assumptions. They do not estimate historical NYC service quality. Post-warm-up metrics select by request timestamp and include eventual completion.

## Cutoff handling

At 10:00, 973 requests had completed and 110 assigned requests were still outstanding. FleetPy drains existing assignments after the request window closes. All 110 subsequently completed; the last drop-off was at approximately 10:28:19. There were no unresolved assigned requests after drain and no unclassified unserved requests. The 578 rejections remain distinct from boundary-outstanding requests. Final-state times can extend beyond the requested horizon.

## Checks and repeatability

- All expected request IDs present exactly once.
- Pickup after request and drop-off after pickup checks passed.
- Nonnegative task durations and distances; no overlapping task intervals per vehicle.
- Observed occupancy remained between zero and four.
- Same-seed repeat produced byte-identical request statistics, vehicle statistics, final state, and standard evaluation files.
- Recorded route traces for vehicle 0 and demand/service counts were rendered and visually inspected in `manhattan_overview.png`. This is a static diagnostic, not a full animated replay or exhaustive route continuity audit.

See `manhattan_input_audit.json` and `manhattan_validation.json` for machine-readable evidence. `../scripts/analyze_manhattan.py` reproduces the output audit and figure.

## Runtime and limitations

Baseline: 15.52 seconds overall; FleetPy reported approximately 3 seconds initialization, 7 seconds simulation, and 1 second evaluation. Repeat: 13.56 seconds overall; approximately 2/6/1 seconds respectively. These are small-scenario measurements, not a full-demand performance guarantee.

The macOS `/usr/bin/time -l` wrapper printed `sysctl kern.clockrate: Operation not permitted` after each successful simulation and exited nonzero. Consequently peak memory was not captured. Completion is supported by FleetPy's completion logs and matching outputs, rather than the wrapper exit code. Future runs should use a portable process resource monitor.

Both runs logged one `inform_network_travel_time_update not implemented for this operator` warning and six `First node in position ... not found in currently assigned route []` warnings. Source inspection places the latter warning in route setup/update handling when removing the current node from a computed route. Basic output checks pass, but these warnings have not been proven harmless. Investigate affected route transitions before asserting full routing correctness. Test the update callback before switching to time-varying travel times.

## Recommended next work

1. Audit the six route transitions and confirm route continuity and movement timing.
2. Test hourly factors and the controller's travel-time update behavior.
3. Join benchmark requests to historical durations and examine zone-to-node sampling assumptions.
4. Compare fleet sizes and repositioning only after the routing baseline is understood.

## Files and commands

All custom work is under `evaluation/`. The framework sees symlinks at `FleetPy/studies/fleeteval_manhattan` and `FleetPy/studies/fleeteval_smoke`; original benchmark input data remains in `FleetPy/data`.

From the workspace root:

```sh
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python evaluation/studies/fleeteval_manhattan/run.py
/Users/talhakhan/miniconda3/envs/fleetpy/bin/python evaluation/studies/fleeteval_manhattan/run.py --repeat
MPLCONFIGDIR=/private/tmp/fleeteval-mpl /Users/talhakhan/miniconda3/envs/fleetpy/bin/python evaluation/scripts/analyze_manhattan.py
```

The runner preserves existing results. Create a new scenario name for a changed experiment. Results are in `evaluation/studies/fleeteval_manhattan/results/`.
