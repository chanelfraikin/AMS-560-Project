"""Export centroid travel costs using the same node router as repositioning.

Run from any working directory with the fleetpy environment. These are
representative-node costs, not means over every node pair in each zone.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.routing.road.NetworkTTMatrix import NetworkTTMatrix


def main():
    network = ROOT / "FleetPy/data/networks/Manhattan_2019_corrected"
    zoning = "Manhattan_corrected_8min_max"
    nodes = pd.read_csv(ROOT / "FleetPy/data/zones" / zoning /
                        "Manhattan_2019_corrected/node_zone_info.csv")
    centroids = nodes.loc[nodes.is_centroid.eq(1)].sort_values("zone_id")
    assert centroids.zone_id.is_unique
    assert set(centroids.zone_id) == set(nodes.zone_id)
    router = NetworkTTMatrix(str(network), "2018-11-12_mean_tt_factor_hourly.csv")
    router.update_network(25200)
    ids = centroids.zone_id.tolist()
    tt, distance = np.zeros((len(ids), len(ids))), np.zeros((len(ids), len(ids)))
    for i, origin in enumerate(centroids.node_index):
        for j, destination in enumerate(centroids.node_index):
            _, tt[i, j], distance[i, j] = router.return_travel_costs_1to1(
                (int(origin), None, None), (int(destination), None, None))
    assert np.isfinite(tt).all() and (tt >= 0).all()
    assert np.isfinite(distance).all() and (distance >= 0).all()
    assert np.allclose(np.diag(tt), 0)
    out = ROOT / "evaluation/reports/manhattan_zone_tt"
    out.mkdir(parents=True, exist_ok=True)
    centroids.to_csv(out / "centroids.csv", index=False)
    pd.DataFrame(tt, index=ids, columns=ids).rename_axis("origin_zone").to_csv(out / "travel_time_seconds.csv")
    pd.DataFrame(distance, index=ids, columns=ids).rename_axis("origin_zone").to_csv(out / "distance_meters.csv")
    metadata = dict(zone_system=zoning, shape=list(tt.shape), simulation_time=25200,
                    travel_time_factor=router.tt_factor,
                    method="Directed centroid-to-centroid node-router queries; not zonal means",
                    node_count=len(nodes), finite_nonnegative=True)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
