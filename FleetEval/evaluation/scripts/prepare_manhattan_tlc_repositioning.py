"""Prepare the supplied 63 TLC zones for centroid-based repositioning.

Preserves source zone membership and internal IDs. Chooses the node minimizing
mean inbound plus outbound travel time within each zone (a network medoid).
Writes derived data only; the supplied taxi-zone data is left unchanged.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.infra.Zoning import ZoneSystem
from src.routing.road.NetworkTTMatrix import NetworkTTMatrix


def main():
    data = ROOT / "FleetPy/data"
    network_name = "Manhattan_2019_corrected"
    zone_name = "Manhattan_Taxi_Zones_repositioning"
    source = data / "zones/Manhattan_Taxi_Zones"
    nodes = pd.read_csv(source / network_name / "node_zone_info.csv")
    info = pd.read_csv(source / "general_info.csv").sort_values("zone_id")
    assert len(info) == 63 and info.zone_id.is_unique and info.taxi_zone.is_unique
    assert set(nodes.zone_id) == set(info.zone_id)
    assert nodes.node_index.is_unique and len(nodes) == 4411
    base_tt = np.load(data / "networks" / network_name / "ff/tables/nn_fastest_tt.npy")
    nodes["is_centroid"] = 0
    for _, group in nodes.groupby("zone_id", sort=True):
        group = group.sort_values("node_index")
        ids = group.node_index.to_numpy(dtype=int)
        costs = base_tt[np.ix_(ids, ids)]
        assert np.isfinite(costs).all() and (costs >= 0).all()
        scores = costs.mean(axis=0) + costs.mean(axis=1)
        chosen = group.index[int(np.argmin(scores))]
        nodes.loc[chosen, "is_centroid"] = 1
    destination = data / "zones" / zone_name
    (destination / network_name).mkdir(parents=True, exist_ok=True)
    nodes.to_csv(destination / network_name / "node_zone_info.csv", index=False)
    # This filename is the one expected by FleetPy's ZoneSystem loader.
    info.to_csv(destination / "general_information.csv", index=False)
    zoning = ZoneSystem(str(destination / network_name), {}, {})
    assert len(zoning.get_all_zones()) == 63
    representatives = nodes[nodes.is_centroid.eq(1)].merge(info, on="zone_id").sort_values("zone_id")
    assert representatives.zone_id.is_unique and len(representatives) == 63
    for row in representatives.itertuples():
        assert zoning.get_random_centroid_node(row.zone_id) == row.node_index
    router = NetworkTTMatrix(str(data / "networks" / network_name),
                             "2018-11-12_mean_tt_factor_hourly.csv")
    router.update_network(25200)
    tt, distance = np.zeros((63, 63)), np.zeros((63, 63))
    for i, origin in enumerate(representatives.node_index):
        for j, target in enumerate(representatives.node_index):
            _, tt[i, j], distance[i, j] = router.return_travel_costs_1to1(
                (int(origin), None, None), (int(target), None, None))
    for matrix in (tt, distance):
        assert np.isfinite(matrix).all() and (matrix >= 0).all()
        assert np.allclose(np.diag(matrix), 0)
    out = ROOT / "evaluation/reports/manhattan_tlc_zone_tt"
    out.mkdir(parents=True, exist_ok=True)
    representatives.to_csv(out / "centroids_and_tlc_ids.csv", index=False)
    for label, ids in (("fleetpy_zone", representatives.zone_id),
                       ("tlc_location_id", representatives.taxi_zone)):
        for quantity, matrix in (("travel_time_seconds", tt), ("distance_meters", distance)):
            pd.DataFrame(matrix, index=list(ids), columns=list(ids)).rename_axis(label).to_csv(
                out / f"{quantity}_{label}.csv")
    metadata = dict(zone_system=zone_name, source="Manhattan_Taxi_Zones",
                    node_count=len(nodes), zone_count=63, shape=[63, 63],
                    representative_method="Minimum mean inbound + outbound intra-zone base travel time; ties by node ID",
                    matrix_method="Directed representative-node router queries; not zonal average trip times",
                    simulation_time=25200, travel_time_factor=router.tt_factor,
                    membership_preserved=True, finite_nonnegative=True)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    base = ROOT / "evaluation/studies/fleeteval_manhattan/scenarios"
    config = yaml.safe_load((base / "constant_config_repo_15min.yaml").read_text())
    config["zone_system_name"] = zone_name
    (base / "constant_config_repo_tlc_15min.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (base / "repo_tlc_15min.csv").write_text(
        "scenario_name,rq_file\nmanhattan_repo_tlc_15min_seed0,2018-11-12_sample_5_1.csv\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
