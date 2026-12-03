"""Audit baseline/repeat output and render a static diagnostic figure."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EVAL = Path(__file__).resolve().parents[1]
ROOT = EVAL.parent
OUT = EVAL/'reports'
BASE = EVAL/'studies/fleeteval_manhattan/results/manhattan_basic_seed0'
REPEAT = BASE.with_name(BASE.name+'_repeat')
u = pd.read_csv(BASE/'1_user-stats.csv')
v = pd.read_csv(BASE/'2-0_op-stats.csv')
src = pd.read_csv(ROOT/'FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12_sample_5_1.csv')
expected = src[(src.rq_time >= 25200) & (src.rq_time < 36000) & (src.start != src.end)]
completed = u.dropoff_time.notna()
rejected = u.offers.fillna('').str.contains('rejection_reason') & u.operator_id.isna()
active_boundary = u.operator_id.notna() & (u.dropoff_time.isna() | (u.dropoff_time >= 36000))
checks = {
 'request_ids_match_input': set(u.request_id)==set(expected.request_id) and len(u)==len(expected),
 'unique_output_ids': not u.request_id.duplicated().any(),
 'pickup_after_request': bool((u.loc[u.pickup_time.notna(),'pickup_time'] >= u.loc[u.pickup_time.notna(),'rq_time']).all()),
 'dropoff_after_pickup': bool((u.loc[completed,'dropoff_time'] >= u.loc[completed,'pickup_time']).all()),
 'nonnegative_task_durations': bool((v.end_time >= v.start_time).all()),
 'capacity_valid': bool(v.occupancy.between(0,4).all()),
 'nonnegative_distance': bool((v.driven_distance >= 0).all()),
}
overlap=0
for _,g in v.groupby('vehicle_id'):
 g=g.sort_values(['start_time','end_time'])
 overlap += int((g.start_time.to_numpy()[1:] < g.end_time.to_numpy()[:-1]-1e-5).sum())
checks['no_vehicle_task_overlap'] = overlap == 0
repeat={}
for name in ['1_user-stats.csv','2-0_op-stats.csv','final_state.csv','standard_eval.csv']:
 repeat[name] = (BASE/name).read_bytes() == (REPEAT/name).read_bytes()

def metrics(frame):
 c=frame[frame.dropoff_time.notna()]
 return {'requests':len(frame),'completed_including_drain':len(c),
         'completed_percent':round(100*len(c)/len(frame),2),
         'explicitly_rejected':int((frame.offers.fillna('').str.contains('rejection_reason') & frame.operator_id.isna()).sum()),
         'mean_wait_seconds':round(float((c.pickup_time-c.rq_time).mean()),2),
         'median_wait_seconds':round(float((c.pickup_time-c.rq_time).median()),2),
         'p95_wait_seconds':round(float((c.pickup_time-c.rq_time).quantile(.95)),2),
         'mean_ride_seconds':round(float((c.dropoff_time-c.pickup_time).mean()),2)}
report={'checks':checks,'task_overlaps':overlap,'repeat_byte_identical':repeat,
        'whole_run':metrics(u),'post_warmup_requests':metrics(u[u.rq_time>=28800]),
        'completed_before_10am':int((u.dropoff_time<36000).sum()),
        'assigned_outstanding_at_10am':int(active_boundary.sum()),
        'unresolved_after_drain':int((u.operator_id.notna() & u.dropoff_time.isna()).sum()),
        'other_unserved':int((~completed & ~rejected).sum()),
        'latest_dropoff_seconds':float(u.dropoff_time.max()),
        'max_occupancy':int(v.occupancy.max())}
(OUT/'manhattan_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

nodes=pd.read_csv(ROOT/'FleetPy/data/networks/Manhattan_2019_corrected/base/nodes.csv').set_index('node_index')
fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
axes[0].scatter(nodes.pos_x,nodes.pos_y,s=.5,c='#cbd5e1')
# Draw the actual recorded node routes for one vehicle, not straight OD chords.
route_rows=v[v.vehicle_id==0]
for route in route_rows.route.dropna():
 ids=[int(x) for x in str(route).split(';') if x]
 if ids:
  p=nodes.loc[ids]; axes[0].plot(p.pos_x,p.pos_y,color='#2563eb',lw=.7,alpha=.6)
axes[0].set(title='Recorded routes: vehicle 0',xlabel='Network x',ylabel='Network y')
axes[0].set_aspect('equal')
axes[0].ticklabel_format(axis='x', style='sci', scilimits=(0,0))
axes[0].locator_params(axis='x', nbins=3)
counts=pd.DataFrame({'hour':u.rq_time//3600,'requests':1,'completed':completed.astype(int)}).groupby('hour')[['requests','completed']].sum()
counts.plot.bar(ax=axes[1],color=['#94a3b8','#2563eb'],rot=0)
axes[1].set(title='Request cohorts (includes drain)',xlabel='Hour of request',ylabel='Requests')
axes[1].set_xticklabels(['07:00','08:00','09:00'])
axes[2].hist((u.loc[completed,'pickup_time']-u.loc[completed,'rq_time'])/60,bins=20,color='#2563eb')
axes[2].set(title='Completed requests: pickup wait',xlabel='Minutes',ylabel='Requests')
fig.suptitle('Manhattan baseline | 12 Nov 2018 | 80 vehicles | 5% demand sample')
fig.savefig(OUT/'manhattan_overview.png',dpi=160)
plt.close(fig)
if not all(checks.values()) or not all(repeat.values()):
 raise SystemExit('Audit contains failed checks; inspect validation JSON')
