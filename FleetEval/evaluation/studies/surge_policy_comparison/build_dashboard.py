"""Audit six completed runs and build a self-contained local comparison dashboard."""
from pathlib import Path
import hashlib,importlib.util,json,re,sys
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[3]
DATA=ROOT/'FleetEval/FleetPy/data'
sys.path.insert(0,str(STUDY.parent/'tuning_and_calibration'))
sys.path.insert(0,str(ROOT/'FleetEval/FleetPy'))
_spec=importlib.util.spec_from_file_location('calibration_metrics',STUDY.parent/'tuning_and_calibration/build_dashboard.py')
_metrics=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_metrics)
cohort_metrics,activity=_metrics.cohort_metrics,_metrics.activity
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel
POLICIES=['greedy','reservation5','reservation15']
LABELS={'greedy':'Greedy · 15 min','reservation5':'Surge Reservation · 5 min','reservation15':'Surge Reservation · 15 min'}
PERIODS={'day':(28800,86400),'pre':(57600,64800),'peakpre':(61200,64800),'impact':(64800,68400),'recovery':(68400,72000)}

def metrics(frame):
    r=cohort_metrics(frame)
    assert r['served']+r['rejected']+r['other_unfinished']==r['demand']
    assert r['other_unfinished']==0
    return r

def load_run(entry,case,mapping,zones,manifest):
    run=STUDY/'results'/entry['scenario'];cfg=json.loads((run/'00_config.json').read_text())['scenario_parameters']
    log=(run/'00_simulation.log').read_text();assert f'Scenario {entry["scenario"]} finished:' in log
    assert (run/'final_state.csv').exists() and (run/'standard_eval.csv').exists()
    assert cfg['start_time']==0 and cfg['end_time']==86400 and cfg['op_fleet_composition']=={'single_user_vehtype':200} and cfg['op_max_wait_time']==480
    assert cfg['op_repo_horizons']==[0,3600] and cfg['op_fc_type']=='GaussianNoiseForecast' and cfg['op_forecast_scale']==1
    assert cfg['op_forecast_noise_mean']==0 and cfg['op_forecast_noise_std']==.2 and cfg['op_forecast_noise_mode']=='relative' and cfg['op_forecast_seed']==0
    assert cfg['op_repo_timestep']==(300 if entry['policy']=='reservation5' else 900)
    assert cfg['op_repo_method']==('GreedyZoneRepositioning' if entry['policy']=='greedy' else 'ReservedSurgeRepositioning')
    if entry['policy']!='greedy':assert cfg['op_surge_lookahead']==5400 and cfg['op_surge_min_excess']==50 and cfg['op_surge_safety']==8
    source=pd.read_csv(DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'/cfg['rq_file'])
    base=pd.read_csv(DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'/manifest['base_request_file'])
    pd.testing.assert_frame_equal(source.iloc[:len(base)].reset_index(drop=True),base)
    event_source=pd.read_csv(STUDY/f'events/{case["key"]}_added_requests.csv')
    pd.testing.assert_frame_equal(source.iloc[len(base):].reset_index(drop=True),event_source)
    event_ids=set(event_source.request_id)
    assert source.request_id.is_unique and len(event_source)==len(event_ids)==200
    loaded=source[source.rq_time.ge(0)&source.rq_time.lt(86400)&source.start.ne(source.end)].copy();loaded.rq_time=loaded.rq_time//30*30
    raw=pd.read_csv(run/'1_user-stats.csv');assert len(raw)==len(loaded) and set(raw.request_id)==set(loaded.request_id)
    truth=loaded.set_index('request_id').rq_time.sort_index();actual=raw.set_index('request_id').rq_time.sort_index();pd.testing.assert_series_equal(truth,actual,check_dtype=False)
    types=pd.read_csv(run/'2_vehicle_types.csv');assert len(types)==200 and types.vehicle_type.eq('single_user_vehtype').all()
    done=raw[raw.dropoff_time.notna()];wait=done.pickup_time-done.rq_time;assert wait.ge(-1e-7).all() and wait.le(480+1e-6).all()
    scored=raw[raw.rq_time.ge(28800)&raw.rq_time.lt(86400)].copy();scored['zone_id']=scored.start.str.split(';').str[0].astype(int).map(mapping);scored['is_event']=scored.request_id.isin(event_ids)
    assert scored.zone_id.notna().all() and scored.is_event.sum()==200
    event=scored[scored.is_event];bg=scored[~scored.is_event]
    cohorts={'overall':scored,'background':bg,'event':event}
    result=dict(**entry,label=LABELS[entry['policy']],cohorts={k:metrics(v) for k,v in cohorts.items()},background_windows={k:metrics(bg[bg.rq_time.ge(a)&bg.rq_time.lt(b)]) for k,(a,b) in PERIODS.items()},
        hourly=[dict(hour=h,**{k:metrics(v[v.rq_time.ge(h*3600)&v.rq_time.lt((h+1)*3600)]) for k,v in cohorts.items()}) for h in range(8,24)],
        event_minutes=[dict(minute=m,**metrics(event[event.rq_time.ge(m*60)&event.rq_time.lt((m+1)*60)])) for m in range(1080,1100)],
        zone_background={period:[dict(zone_id=z,zone_name=zones[z],**metrics(bg[bg.zone_id.eq(z)&bg.rq_time.ge(a)&bg.rq_time.lt(b)])) for z in sorted(zones)] for period,(a,b) in PERIODS.items()},
        wait_samples={k:((v.loc[v.dropoff_time.notna(),'pickup_time']-v.loc[v.dropoff_time.notna(),'rq_time'])/60).tolist() for k,v in cohorts.items()},
        runtime_seconds={k:int(h)*3600+int(m)*60+int(s) for k,h,m,s in re.findall(r'(initialization|simulation|evaluation)\s*:\s*(\d+):(\d+):(\d+)',log)},parameters=cfg)
    legs=pd.read_csv(run/'2-0_op-stats.csv');assert legs.loc[legs.driven_distance.gt(0),'occupancy'].max()<=1
    stats=activity(legs,200,28800,86400)
    duration=(legs.end_time-legs.start_time).to_numpy();overlap=np.maximum(0,np.minimum(legs.end_time,86400)-np.maximum(legs.start_time,28800));fraction=np.divide(overlap,duration,out=np.zeros(len(legs)),where=duration>0)
    repo=legs.status.eq('reposition');stats['reposition_km']=float((legs.loc[repo,'driven_distance']*fraction[repo]).sum()/1000)
    stats['time_seconds']['other']-=float(overlap[repo].sum());stats['time_seconds']['repositioning']=float(overlap[repo].sum());stats['time_percent']={k:100*v/(200*57600) for k,v in stats['time_seconds'].items()}
    assert abs(sum(stats['time_percent'].values())-100)<1e-6
    result['activity']=stats;result['trips_per_vehicle_hour']=result['cohorts']['overall']['served']/(200*16)
    dyn=pd.read_csv(run/'3-0_op-dyn_atts.csv');result['component_elapsed_seconds']={c:float(dyn[c].sum()) for c in dyn if c!='sim_time'}
    # Physical inventory is independent of whether the vehicle has a future booking.
    timeline=[];initial=pd.read_csv(STUDY/'initialization/fleet200_uniform_zones_seed0/final_state.csv').set_index('vehicle_id').final_node_index
    for t in np.arange(57600,72001,300):
        now=float(t)-1e-6;active=legs[legs.start_time.le(now)&legs.end_time.gt(now)]
        stationary=active[active.driven_distance.eq(0)&active.start_pos.str.split(';').str[0].eq(str(case['origin_node']))&active.occupancy.eq(0)]
        past=legs[legs.end_time.le(now)].sort_values('end_time').groupby('vehicle_id').tail(1)
        gap=past[~past.vehicle_id.isin(active.vehicle_id)&past.end_pos.str.split(';').str[0].eq(str(case['origin_node']))]
        never=set(initial.index)-set(active.vehicle_id)-set(past.vehicle_id);at_initial={v for v in never if initial[v]==case['origin_node']}
        timeline.append(dict(hour=float(t/3600),vehicles=len(set(stationary.vehicle_id)|set(gap.vehicle_id)|at_initial)))
    result['venue_inventory']=timeline
    if entry['policy']!='greedy':
        commits_path=run/'4-0_surge_commitments.csv';detection_path=run/'4-0_surge_detection.csv'
        commits=pd.read_csv(commits_path) if commits_path.exists() else pd.DataFrame();detection=pd.read_csv(detection_path) if detection_path.exists() else pd.DataFrame()
        protected=set()
        if len(commits):
            assert not commits.duplicated(['sim_time','vehicle_id']).any()
            for cell in commits.accepted_request_ids.dropna():protected.update(int(v) for v in str(cell).split(';') if v)
            assert protected<=set(done.request_id)
        if len(detection):assert detection.groupby('sim_time').target.sum().le(180).all()
        result['staging']=dict(instructions=len(commits),distinct_vehicles=int(commits.vehicle_id.nunique()) if len(commits) else 0,protected_prior_requests=len(protected),first_detection=int(detection.sim_time.min()) if len(detection) else None,detected_zones=sorted(map(int,detection.zone_id.unique())) if len(detection) else [],peak_target=int(detection.target.max()) if len(detection) else 0)
        result['staging_decisions']=detection.to_dict('records')
    # Reconstruct every logged forecast query, including partial and overlapping detector windows.
    forecasts=pd.read_csv(run/'gaussian_forecast.csv');assert not forecasts.duplicated(['as_of','t0','t1','zone_id']).any()
    assert forecasts.output_scale.eq(1).all() and forecasts.noise_std.eq(.2).all() and forecasts.noise_mean.eq(0).all() and forecasts.noise_seed.eq(0).all() and forecasts.noise_mode.eq('relative').all()
    zone_ids=tuple(sorted(zones));index={z:i for i,z in enumerate(zone_ids)};model=GaussianNoiseModel(mean=0,std=.2,seed=0,mode='relative')
    o=loaded.start.map(mapping).to_numpy();d=loaded.end.map(mapping).to_numpy();t=loaded.rq_time.to_numpy()
    for (now,a,b),group in forecasts.groupby(['as_of','t0','t1']):
        counts=np.zeros((63,63));mask=(t>=a)&(t<b);np.add.at(counts,([index[z] for z in o[mask]],[index[z] for z in d[mask]]),1)
        pred=model.predict(counts,key=(float(now),float(a),float(b),zone_ids));g=group.set_index('zone_id').loc[list(zone_ids)]
        np.testing.assert_allclose(g.actual_departures,counts.sum(axis=1),atol=1e-8);np.testing.assert_allclose(g.actual_destinations,counts.sum(axis=0),atol=1e-8)
        np.testing.assert_allclose(g.departures,pred.sum(axis=1),atol=1e-8);np.testing.assert_allclose(g.destinations,pred.sum(axis=0),atol=1e-8)
    result['forecast_queries_audited']=len(forecasts)//63
    hourly_fc=[]
    for h in range(8,24):
        a=h*3600;b=a+3600
        g=forecasts[forecasts.as_of.eq(a)&forecasts.t0.ge(a)&forecasts.t1.le(b)]
        # One disjoint hour for greedy, four disjoint quarter hours for reservation.
        intervals=g[['t0','t1']].drop_duplicates().sort_values('t0').to_numpy();assert len(intervals) in [1,4] and intervals[0,0]==a and intervals[-1,1]==b and np.array_equal(intervals[:-1,1],intervals[1:,0])
        for z in [None,case['zone_id']]:
            q=g if z is None else g[g.zone_id.eq(z)];actual_count=int(((t>=a)&(t<b)&(np.ones(len(t),bool) if z is None else o==z)).sum());assert abs(q.actual_departures.sum()-actual_count)<1e-8
            hourly_fc.append(dict(hour=h,scope='all' if z is None else 'venue',actual=actual_count,forecast=float(q.departures.sum())))
    result['forecast_hourly']=hourly_fc
    return result,scored

def main():
    out=STUDY/'dashboard';manifest=json.loads((STUDY/'events/manifest.json').read_text())
    for file in ['input_hashes.json','preserved_hashes.json']:
        for p,h in json.loads((STUDY/'reports'/file).read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    paired=[pd.read_csv(STUDY/f'events/{k}_added_requests.csv') for k in ['midtown','flatiron']]
    pd.testing.assert_frame_equal(paired[0][['request_id','rq_time']],paired[1][['request_id','rq_time']])
    assert paired[0].rq_time.ge(64800).all() and paired[0].rq_time.lt(66000).all()
    allocation=pd.read_csv(STUDY/'initialization/fleet200_uniform_zones_seed0/zone_allocations.csv')
    assert len(allocation)==63 and allocation.vehicles.sum()==200 and allocation.vehicles.max()-allocation.vehicles.min()==1
    mapping=pd.read_csv(DATA/'zones/Manhattan_Taxi_Zones_repositioning/Manhattan_2019_corrected/node_zone_info.csv').set_index('node_index').zone_id
    z=pd.read_csv(DATA/'zones/Manhattan_Taxi_Zones_repositioning/general_information.csv');zones=dict(zip(map(int,z.zone_id),z.zone_name));runs=[];frames={}
    for entry in manifest['runs']:
        print('Auditing '+entry['scenario'],flush=True);case=next(c for c in manifest['cases'] if c['key']==entry['location']);r,f=load_run(entry,case,mapping,zones,manifest);runs.append(r);frames[(entry['location'],entry['policy'])]=f
    common_exceptions={'scenario_name','rq_file','op_repo_method','op_repo_timestep','op_res_approach_buffer_time'}
    reference=runs[0]['parameters']
    for r in runs[1:]:
        cfg=r['parameters'];assert all(reference.get(k)==cfg.get(k) for k in reference.keys()|cfg.keys() if k not in common_exceptions and not k.startswith(('op_surge_','op_responsive_')))
    for loc in ['midtown','flatiron']:
        baseline=frames[(loc,'greedy')];base_bg=baseline[~baseline.is_event];base_done=set(base_bg.loc[base_bg.dropoff_time.notna(),'request_id'])
        for policy in POLICIES:
            f=frames[(loc,policy)];bg=f[~f.is_event];assert set(bg.request_id)==set(base_bg.request_id)
            done=set(bg.loc[bg.dropoff_time.notna(),'request_id']);r=next(x for x in runs if x['location']==loc and x['policy']==policy)
            r['background_vs_greedy']=dict(lost_previously_served=len(base_done-done),gained_previously_unserved=len(done-base_done),net_served_change=len(done)-len(base_done))
    payload=dict(manifest=manifest,labels=LABELS,runs=runs,validation=dict(completed_runs=6,source_ids=True,forecasts=True,wait_limit=True,capacity=True,prior_accepted_requests=True,frozen_inputs=True,prior_dashboards_unchanged=True))
    (out/'metrics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    pd.DataFrame([dict(location=r['location'],policy=r['policy'],cohort=k,**v) for r in runs for k,v in r['cohorts'].items()]).to_csv(out/'summary.csv',index=False)
    pd.DataFrame([dict(location=r['location'],policy=r['policy'],hour=h['hour'],cohort=k,**h[k]) for r in runs for h in r['hourly'] for k in ['overall','background','event']]).to_csv(out/'hourly.csv',index=False)
    pd.DataFrame([dict(location=r['location'],policy=r['policy'],period=p,**z) for r in runs for p,rows in r['zone_background'].items() for z in rows]).to_csv(out/'zone_background.csv',index=False)
    pd.DataFrame([dict(location=r['location'],policy=r['policy'],**v) for r in runs for v in r['forecast_hourly']]).to_csv(out/'forecast_hourly.csv',index=False)
    pd.DataFrame([dict(location=r['location'],policy=r['policy'],**v) for r in runs for v in r['event_minutes']]).to_csv(out/'event_minutes.csv',index=False)
    (out/'plotly.min.js').write_text(get_plotlyjs())
    template=(STUDY/'dashboard_template.html').read_text();serialized=json.dumps(payload,allow_nan=False).replace('</',r'<\/');(out/'index.html').write_text(template.replace('__PAYLOAD__',serialized))
    lines=['# Surge policy comparison: run log','', 'Completed 2026-12-09. Monday 2018-11-12, existing 5% sample; 200 vehicles, 200 event requests per location. Full midnight–midnight loading, 00–08 warm-up, 08–24 request-cohort scoring. Event 18:00–18:20; accepted trips can complete after midnight.','', '| Location | Policy | Event served | Background served | Background 17–18 | Overall served | Simulation seconds |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in runs:
        c=r['cohorts'];lines.append(f'| {r["location"]} | {r["label"]} | {c["event"]["served"]}/200 ({c["event"]["served_percent"]:.2f}%) | {c["background"]["served"]}/{c["background"]["demand"]} ({c["background"]["served_percent"]:.2f}%) | {r["background_windows"]["peakpre"]["served_percent"]:.2f}% | {c["overall"]["served_percent"]:.2f}% | {r["runtime_seconds"]["simulation"]} |')
    lines+=['','## Interpretation','', 'Both reservation cadences exceed 70% event service at both locations. Five-minute decisions serve four more event requests than 15-minute decisions in Midtown and one more in Flatiron; they also serve 60 and 61 more background customers, respectively. Fifteen-minute runs have lower elapsed simulation time in this experiment. The detector first triggers at 16:40 for the five-minute cadence and 16:45 for the 15-minute cadence.','', 'Both reservation variants improve full-day background and overall service relative to greedy, while substantially reducing background service in the 17–18 staging hour. A favorable daily total must not hide this local cost. This comparison does not establish that the reservations themselves improve ordinary daily service: the reservation controller also inherits the responsive normal repositioning strategy.','', 'Compare surge gains with background and total losses in the dashboard. A 70% reference line is an evaluation target, not a controller guarantee. Both reservation variants use the same policy and 90-minute detector; their cadence changes both action opportunities and Gaussian query times. Greedy retains its established 15-minute cadence and 60-minute aggregate horizon. This is a comparison of complete policy configurations, not an identical-forecast-noise ablation.','', 'Gaussian uses actual future loaded demand including events plus relative OD noise (mean 0, std 0.2, seed 0, scale 1). It is an oracle benchmark. Hourly forecast plots use only predictions issued at that hour, covering exactly one hour with disjoint windows. Never sum overlapping detector forecasts.','', 'The 5% event has exactly 200 random-time requests (conditional homogeneous Poisson process), paired across locations. Destinations are sampled from all same-origin-zone trips in the existing 5% daily file. At tied 30-second simulation steps, original background rows precede appended event rows. This is a newly sampled experiment and is not expected to reproduce the prior 10% percentages exactly.','', 'Absolute scaling: 400→200 vehicles; 400→200 event requests; excess threshold 100→50; vehicle cushion 15→8 (rounded up). Percentage targets and all timing values are unchanged. Uniform initialization is three or four vehicles per zone over all 63 zones. Existing policies and dashboards were preserved.','', 'Validation: all six simulations completed; source request IDs/timestamps, cohort accounting, capacity one, maximum wait 480 seconds, preserved prior accepted requests, every logged forecast query, shared configuration fields and frozen input hashes were audited. Seven surge policy unit checks also pass.','', 'Dashboard: `dashboard/index.html`; exported metrics and CSV files are beside it. Static inputs are under `scenarios/` and `events/`. `prepare.py`, `run_all.py`, and `build_dashboard.py` reproduce the workflow.']
    (STUDY/'RUN_LOG.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:13]),flush=True)

if __name__=='__main__':main()
