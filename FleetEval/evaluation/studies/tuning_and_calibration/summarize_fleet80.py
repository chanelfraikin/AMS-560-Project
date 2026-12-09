"""Summarize the static Monday fleet-80 calibration run; does not run simulations."""
from pathlib import Path
import json
import sys
import pandas as pd

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent/'fleeteval_manhattan'))
from comparison import load_run, request_metrics

run=STUDY/'results/monday_full_unpooled_fleet80_seed0'
config,users,activity=load_run(run)
source=pd.read_csv(STUDY.parents[2]/'FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12.csv')
start,end=28800,86400
raw=source[(source.rq_time>=start)&(source.rq_time<end)]
eligible=raw[raw.start!=raw.end]
metrics=request_metrics(users,start,end)
assert metrics['requests']==len(eligible), (metrics['requests'],len(eligible))
assert metrics['completed']+metrics['rejected']+metrics['other_unfinished']==metrics['requests']
vehicle=pd.read_csv(run/'2-0_op-stats.csv')
moving = vehicle[vehicle.driven_distance > 0]
assert moving.occupancy.max() <= 1
turnover = vehicle[vehicle.occupancy > 1]
assert turnover.status.eq('boarding').all() and turnover.driven_distance.eq(0).all()
assert (turnover.rq_boarding.notna() & turnover.rq_alighting.notna()).all()
assert activity['reposition_legs']==0
assert config['op_fleet_composition']=={'single_user_vehtype':80}
assert config['start_time']==0 and config['end_time']==86400
assert not config.get('op_repo_method') and not config.get('op_fc_type')
initial=pd.read_csv(STUDY/'initialization/fleet80_uniform_zones_seed0/zone_allocations.csv')
assert initial.vehicles.sum()==80 and len(initial)==63 and set(initial.vehicles)=={1,2}
result=dict(scenario=config['scenario_name'],date='2018-11-12',scoring_start=start,scoring_end_exclusive=end,warmup_seconds=28800,input_requests=len(raw),excluded_same_node=len(raw)-len(eligible),eligible_requests=len(eligible),**metrics,percent_served_of_input=100*metrics['completed']/len(raw),unserved=metrics['requests']-metrics['completed'],unserved_percent=100*(metrics['requests']-metrics['completed'])/metrics['requests'],rejected_percent=100*metrics['rejected']/metrics['requests'],max_moving_occupancy=float(moving.occupancy.max()),stationary_turnover_legs_with_two_recorded_requests=len(turnover),activity_whole_day_including_warmup_and_drain=activity)
(run/'calibration_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps(result,indent=2,allow_nan=False))
