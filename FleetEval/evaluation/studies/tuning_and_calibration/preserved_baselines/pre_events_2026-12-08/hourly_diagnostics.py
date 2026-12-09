"""Reconstruct stationary gaps in active vehicle legs, without changing simulations."""
from pathlib import Path
import numpy as np
import pandas as pd


def idle_zone_hours(study, fleet, node_zone, zones, start=28800, end=86400, *, run_path=None, initial_path=None):
    """Return hourly idle vehicle-hours by location; not a dispatch-eligibility estimate.

    Active leg records omit idle intervals. Reconstruct the complement per vehicle
    using its initial position and the last completed leg's endpoint.
    """
    run=Path(run_path) if run_path is not None else study/'results'/f'monday_sample25_unpooled_fleet{fleet}_seed0'
    legs=pd.read_csv(run/'2-0_op-stats.csv').sort_values(['vehicle_id','start_time','end_time'])
    initial_file=Path(initial_path) if initial_path is not None else study/f'initialization/fleet{fleet}_uniform_zones_seed0/final_state.csv'
    initial=pd.read_csv(initial_file).set_index('vehicle_id')
    matrix=np.zeros((63,16))
    intervals=[]
    for vid,group in legs.groupby('vehicle_id'):
        previous=0.0;node=int(initial.loc[vid,'final_node_index'])
        for row in group.itertuples():
            a=float(row.start_time);b=float(row.end_time)
            if a>previous:intervals.append((previous,min(a,end),node))
            if a>=end:previous=end;break
            if b>=previous:
                previous=b
                node=int(float(str(row.end_pos).split(';')[0]))
        if previous<end:intervals.append((previous,end,node))
    seen=set(legs.vehicle_id)
    for vid in set(initial.index)-seen:intervals.append((0,end,int(initial.loc[vid,'final_node_index'])))
    for a,b,node in intervals:
        a=max(a,start);b=min(b,end)
        if b<=a:continue
        zone=node_zone[node]
        for h in range(8,24):matrix[zone,h-8]+=max(0,min(b,(h+1)*3600)-max(a,h*3600))/3600
    rows=[]
    for z in sorted(zones):
        for j,h in enumerate(range(8,24)):
            rows.append(dict(fleet=fleet,zone_id=z,zone_name=zones[z]['zone_name'],tlc_location_id=int(zones[z]['taxi_zone']),hour=h,idle_vehicle_hours=float(matrix[z,j]),idle_fleet_time_percent=float(matrix[z,j]/fleet*100)))
    return rows
