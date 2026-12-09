"""Audit the Midtown target experiment and emit reports only (no dashboard writes)."""
from pathlib import Path
import sys,json,re,hashlib,pstats
import numpy as np
import pandas as pd
STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[3]
sys.path.insert(0,str(STUDY.parent/'tuning_and_calibration'))
sys.path.insert(0,str(ROOT/'FleetEval/FleetPy'))
from build_dashboard import cohort_metrics
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel
OLD=STUDY.parent/'event_stress_tests'


def summarize(run_name,pilot=False):
    run=STUDY/'results'/run_name;cfg=json.loads((run/'00_config.json').read_text())['scenario_parameters'];raw=pd.read_csv(run/'1_user-stats.csv')
    assert (run/'final_state.csv').exists() and (run/'standard_eval.csv').exists()
    if not pilot:assert f'Scenario {run_name} finished:' in (run/'00_simulation.log').read_text()
    source=ROOT/'FleetEval/FleetPy/data/demand/Manhattan_2018/matched/Manhattan_2019_corrected'/cfg['rq_file'];loaded=pd.read_csv(source);loaded=loaded[loaded.rq_time.ge(cfg['start_time'])&loaded.rq_time.lt(cfg['end_time'])&loaded.start.ne(loaded.end)].copy();loaded.rq_time=loaded.rq_time//30*30
    assert len(raw)==len(loaded) and set(raw.request_id)==set(loaded.request_id)
    ids=set(pd.read_csv(OLD/'events/midtown_added_requests.csv').request_id)
    scoring_start=max(28800,cfg['start_time']);scored=raw[raw.rq_time.ge(scoring_start)&raw.rq_time.lt(cfg['end_time'])];event=scored[scored.request_id.isin(ids)];bg=scored[~scored.request_id.isin(ids)]
    assert len(event)==400
    result=dict(scenario=run_name,pilot_only=pilot,scoring_start=scoring_start,scoring_end=cfg['end_time'],overall=cohort_metrics(scored),background=cohort_metrics(bg),event=cohort_metrics(event))
    for c in ['overall','background','event']:
        v=result[c];assert v['served']+v['rejected']+v['other_unfinished']==v['demand'] and v['other_unfinished']==0
    done=raw[raw.dropoff_time.notna()];wait=done.pickup_time-done.rq_time;assert wait.ge(-1e-7).all() and wait.le(480+1e-6).all()
    result['background_windows']={f'{a:02d}-{b:02d}':cohort_metrics(bg[bg.rq_time.ge(a*3600)&bg.rq_time.lt(b*3600)]) for a,b in [(16,18),(17,18),(18,19),(19,20)]}
    commits=pd.read_csv(run/'4-0_surge_commitments.csv');detect=pd.read_csv(run/'4-0_surge_detection.csv')
    assert not commits.duplicated(['sim_time','vehicle_id']).any()
    assert detect.groupby('sim_time').target.sum().le(360).all()
    # Accepted passenger IDs retained in every committed plan must eventually complete.
    protected=set()
    for cell in commits.accepted_request_ids.dropna():protected.update(int(v) for v in str(cell).split(';') if v)
    assert protected<=set(done.request_id)
    result['accepted_prior_requests_protected']=len(protected)
    result['detection']=dict(first_time=int(detect.sim_time.min()),zones=sorted(map(int,detect.zone_id.unique())),peak_target=int(detect.target.max()),first_release=int(detect.start.min()),whole_day_commitments=len(commits),distinct_committed_vehicles=int(commits.vehicle_id.nunique()))
    legs=pd.read_csv(run/'2-0_op-stats.csv');assert legs.loc[legs.driven_distance.gt(0),'occupancy'].max()<=1
    t=64800-1e-6;active=legs[legs.start_time.le(t)&legs.end_time.gt(t)];stationary=active[active.driven_distance.eq(0)&active.start_pos.str.split(';').str[0].eq('1078')&active.occupancy.eq(0)]
    # Include vehicles idling between recorded legs at the representative node.
    active_ids=set(active.vehicle_id);past=legs[legs.end_time.le(t)].sort_values('end_time').groupby('vehicle_id').tail(1)
    gaps=past[~past.vehicle_id.isin(active_ids)&past.end_pos.str.split(';').str[0].eq('1078')]
    result['physically_at_venue_unoccupied_before_18']=len(set(stationary.vehicle_id)|set(gaps.vehicle_id))
    dyn=pd.read_csv(run/'3-0_op-dyn_atts.csv');result['elapsed_component_seconds']={c:float(dyn[c].sum()) for c in dyn if c!='sim_time'}
    result['scoring_vehicle_km']=float((legs.driven_distance*np.maximum(0,np.minimum(legs.end_time,cfg['end_time'])-np.maximum(legs.start_time,scoring_start))/np.maximum(legs.end_time-legs.start_time,1e-12)).sum()/1000)
    # Audit all detector and normal forecast queries against the loaded source.
    f=pd.read_csv(run/'gaussian_forecast.csv');mapping=pd.read_csv(ROOT/'FleetEval/FleetPy/data/zones/Manhattan_Taxi_Zones_repositioning/Manhattan_2019_corrected/node_zone_info.csv').set_index('node_index').zone_id
    zone_ids=tuple(sorted(map(int,mapping.unique())));index={z:i for i,z in enumerate(zone_ids)};o=loaded.start.map(mapping).to_numpy();d=loaded.end.map(mapping).to_numpy();times=loaded.rq_time.to_numpy();model=GaussianNoiseModel(mean=0,std=.2,seed=0,mode='relative')
    for (now,a,b),g in f.groupby(['as_of','t0','t1']):
        counts=np.zeros((63,63));mask=(times>=a)&(times<b);np.add.at(counts,([index[z] for z in o[mask]],[index[z] for z in d[mask]]),1)
        pred=model.predict(counts,key=(float(now),float(a),float(b),zone_ids));g=g.set_index('zone_id').loc[list(zone_ids)]
        np.testing.assert_allclose(g.actual_departures,counts.sum(axis=1),atol=1e-8);np.testing.assert_allclose(g.departures,pred.sum(axis=1),atol=1e-8);np.testing.assert_allclose(g.destinations,pred.sum(axis=0),atol=1e-8)
    result['forecast_queries_audited']=int(len(f)//63)
    if (run/'surge_hot_window.pstats').exists():
        profile=pstats.Stats(str(run/'surge_hot_window.pstats'));result['profile_total_self_seconds']=profile.total_tt
        rows=[dict(file=k[0],line=k[1],function=k[2],primitive_calls=v[0],calls=v[1],self_seconds=v[2],cumulative_seconds=v[3]) for k,v in profile.stats.items()]
        (STUDY/'reports/profile_top_self.json').write_text(json.dumps(sorted(rows,key=lambda r:-r['self_seconds'])[:35],indent=2)+'\n')
        (STUDY/'reports/profile_top_cumulative.json').write_text(json.dumps(sorted(rows,key=lambda r:-r['cumulative_seconds'])[:35],indent=2)+'\n')
        result['profile_self_seconds_by_file']={key:sum(r['self_seconds'] for r in rows if key in r['file']) for key in ['insertion.py','VehiclePlan.py','searchVehicles.py','NetworkTTMatrix.py','logging','CommittedSurgeRepositioning.py','GaussianNoiseForecast.py']}
    result['target_met']=result['event']['served']>=280
    return result


def main():
    result=summarize('midtown_commitment_full_seed0')
    for path,h in json.loads((STUDY/'reports/dashboard_hash_before.json').read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    for path,h in json.loads((STUDY/'reports/full_run_manifest.json').read_text())['inputs'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    old=json.loads((OLD/'dashboard/magnitude_fair_metrics.json').read_text());reference=next(c['fair'] for c in old['cases'] if c['location']=='Midtown Center')
    report=dict(full_run=result,reference_magnitude_fair={k:reference[k] for k in ['overall','background','event','runtime_seconds']},dashboard_unchanged=True)
    (STUDY/'reports/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
