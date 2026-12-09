"""Prepare a separate 5% comparison without modifying established studies."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import yaml

STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[3]
DATA=ROOT/'FleetEval/FleetPy/data'
DEMAND=DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    for d in ['scenarios','events','initialization/fleet200_uniform_zones_seed0','reports','dashboard','results']:(STUDY/d).mkdir(parents=True,exist_ok=True)
    assert not (STUDY/'events/manifest.json').exists(),'Inputs already prepared'
    protected={str(p):sha(p) for folder in ['event_stress_tests/dashboard','midtown_surge_target'] for p in (STUDY.parent/folder).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    (STUDY/'reports/preserved_hashes.json').write_text(json.dumps(protected,indent=2)+'\n')
    base_path=DEMAND/'2018-11-12_sample_5_1.csv';base=pd.read_csv(base_path)
    mapping=pd.read_csv(DATA/'zones/Manhattan_Taxi_Zones_repositioning/Manhattan_2019_corrected/node_zone_info.csv').set_index('node_index').zone_id
    reps=pd.read_csv(ROOT/'FleetEval/evaluation/reports/manhattan_tlc_zone_tt/centroids_and_tlc_ids.csv').sort_values('zone_id').reset_index(drop=True)
    rng=np.random.default_rng(0);alloc=np.full(63,200//63);alloc[rng.permutation(63)[:200%63]]+=1
    init=STUDY/'initialization/fleet200_uniform_zones_seed0';rows=[]
    for r,n in zip(reps.itertuples(),alloc):
        for _ in range(n):rows.append(dict(operator_id=0,vehicle_id=len(rows),final_node_index=int(r.node_index),final_time=0,final_soc=1))
    pd.DataFrame(rows).to_csv(init/'final_state.csv',index=False)
    reps.assign(vehicles=alloc).to_csv(init/'zone_allocations.csv',index=False)
    assert len(rows)==200 and alloc.max()-alloc.min()==1 and len(reps)==63
    rng=np.random.default_rng(0);offsets=np.sort(rng.uniform(0,1200,200));times=64800+np.floor(offsets).astype(int);draws=rng.uniform(0,1,200)
    pd.DataFrame(dict(event_index=np.arange(200),rq_time=times,continuous_offset_seconds=offsets,destination_draw=draws)).to_csv(STUDY/'events/paired_arrivals.csv',index=False)
    cases=[]
    for key,tlc,label in [('midtown',161,'Midtown Center'),('flatiron',90,'Flatiron')]:
        rep=reps[reps.taxi_zone.eq(tlc)].iloc[0];origin=int(rep.node_index);z=int(rep.zone_id)
        pool=base.loc[base.start.map(mapping).eq(z)&base.end.ne(origin),'end'].to_numpy(dtype=int);assert len(pool)
        event=pd.DataFrame(dict(request_id=np.arange(base.request_id.max()+1,base.request_id.max()+201),rq_time=times,start=origin,end=pool[np.floor(draws*len(pool)).astype(int)]))
        file=DEMAND/f'2018-11-12_sample_5_1_event_{key}_1800_20min_seed0.csv';assert not file.exists()
        joined=pd.concat([base,event],ignore_index=True);assert joined.request_id.is_unique and event.start.ne(event.end).all()
        joined.to_csv(file,index=False);event.to_csv(STUDY/f'events/{key}_added_requests.csv',index=False)
        cases.append(dict(key=key,label=label,zone_id=z,origin_node=origin,request_file=file.name,source_sha256=sha(file),destination_pool_trips=len(pool)))
    cfg=yaml.safe_load((STUDY.parent/'midtown_surge_target/scenarios/reserved_config.yaml').read_text())
    cfg['op_fleet_composition']={'single_user_vehtype':200};cfg['initial_state_scenario']='../initialization/fleet200_uniform_zones_seed0';cfg['op_surge_min_excess']=50;cfg['op_surge_safety']=8
    runs=[]
    for policy,cadence in [('greedy',900),('reservation5',300),('reservation15',900)]:
        c=dict(cfg);c['op_repo_timestep']=cadence
        if policy=='greedy':
            c={k:v for k,v in c.items() if not k.startswith(('op_surge_','op_responsive_')) and k!='op_res_approach_buffer_time'};c['op_repo_method']='GreedyZoneRepositioning'
        (STUDY/f'scenarios/{policy}.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        records=[]
        for case in cases:
            name=f'monday_sample5_fleet200_{case["key"]}_{policy}_seed0';records.append(dict(scenario_name=name,rq_file=case['request_file']));runs.append(dict(location=case['key'],policy=policy,scenario=name))
        pd.DataFrame(records).to_csv(STUDY/f'scenarios/{policy}.csv',index=False)
    manifest=dict(base_request_file=base_path.name,base_sha256=sha(base_path),base_requests=len(base),sample_fraction=.05,fleet=200,event_requests=200,event_start=64800,event_end=66000,seed=0,scoring_start=28800,scoring_end=86400,cases=cases,runs=runs,notes=['Fixed count: uniform times conditional on a homogeneous Poisson process count of 200.','Paired arrival times and destination quantiles across venues; background rows precede appended events at tied simulation steps.','Gaussian is an oracle benchmark including injected demand. Different query intervals yield different deterministic noise draws.','Surge Reservation threshold 50 and cushion 8 scale the prior 100 and 15; rates, fractions and timing retained.'])
    (STUDY/'events/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    link=ROOT/'FleetEval/FleetPy/studies/surge_policy_comparison';assert not link.exists();link.symlink_to('../../evaluation/studies/surge_policy_comparison')
    frozen=[p for p in (STUDY/'scenarios').glob('*')]+[init/'final_state.csv',base_path]+[DEMAND/c['request_file'] for c in cases]+[ROOT/'FleetEval/FleetPy/src/fleetctrl/repositioning'/f for f in ['ReservedSurgeRepositioning.py','surge_commitment_policy.py','ResponsiveZoneRepositioning.py','responsive_policy.py','GreedyZoneRepositioning.py']]
    (STUDY/'reports/input_hashes.json').write_text(json.dumps({str(p):sha(p) for p in frozen},indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
