"""Analyze paired event-location shocks without modifying established baselines."""
from pathlib import Path
import csv
import hashlib
import html
import json
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs

STUDY=Path(__file__).resolve().parent
CALIBRATION=STUDY.parent/'tuning_and_calibration'
sys.path.insert(0,str(CALIBRATION))
from build_dashboard import cohort_metrics,render_chart,fig_style
from build_repositioning_dashboard import period_activity
from hourly_diagnostics import idle_zone_hours

DATA=STUDY.parents[2]/'FleetPy/data'
DEMAND=DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'
OUT=STUDY/'dashboard'
START,END=28800,86400
EVENT_START,EVENT_END,ADDED_COUNT=64800,66000,400
IMPACT_END=72000
COLORS=['#246bce','#8b50ad','#d56825','#377d57','#ba4058','#009cad','#c38a00']
REFERENCE=CALIBRATION/'results/monday_sample10_fleet400_greedy_xgboost_seed0'


def load_case(run,label,key,source,event_ids,node_zone,zones,gaussian=False,pavone=False,horizon=3600):
    cfg=json.loads((run/'00_config.json').read_text())['scenario_parameters']
    log=(run/'00_simulation.log').read_text();assert f"Scenario {cfg['scenario_name']} finished:" in log
    assert cfg['op_fleet_composition']=={'single_user_vehtype':400}
    assert cfg['op_forecast_scale']==(1.0 if gaussian else .1)
    assert cfg['op_fc_type']==('GaussianNoiseForecast' if gaussian else 'XGBoostDemandForecast')
    if gaussian:
        assert cfg['op_forecast_noise_mean']==0 and cfg['op_forecast_noise_std']==.2 and cfg['op_forecast_noise_mode']=='relative' and cfg['op_forecast_seed']==0
    else:assert cfg['op_forecast_quantile']=='median'
    assert cfg['op_repo_method']==('PavoneFCV2HiGHS' if pavone else 'GreedyZoneRepositioning')
    assert cfg['op_repo_horizons']==[0,horizon] and cfg['op_repo_timestep']==900 
    assert not cfg.get('op_forecast_events_path')
    users=pd.read_csv(run/'1_user-stats.csv');scored=users[(users.rq_time>=START)&(users.rq_time<END)].copy()
    truth=source[(source.rq_time>=START)&(source.rq_time<END)&source.start.ne(source.end)]
    assert set(scored.request_id)==set(truth.request_id) and len(scored)==len(truth)
    scored['is_event']=scored.request_id.isin(event_ids)
    scored['zone']=scored.start.str.split(';').str[0].astype(int).map(node_zone)
    event=scored[scored.is_event];background=scored[~scored.is_event]
    legs=pd.read_csv(run/'2-0_op-stats.csv');assert legs.loc[legs.driven_distance>0,'occupancy'].max()<=1
    prefix='pavone' if pavone else 'greedy'
    moves_path=run/f'4-0_{prefix}_moves.csv';moves=pd.read_csv(moves_path) if moves_path.exists() else pd.DataFrame(columns=['sim_time','vehicle_id'])
    finish=max(END,float(legs.end_time.max()))
    periods={name:period_activity(legs,moves,a,b) for name,a,b in [('warmup',0,START),('scoring',START,END),('event_and_recovery',EVENT_START,IMPACT_END),('drain',END,finish)] if b>a}
    out=dict(key=key,label=label,gaussian=gaussian,pavone=pavone,scenario=cfg['scenario_name'],overall=cohort_metrics(scored),background=cohort_metrics(background),event=cohort_metrics(event),background_18_20=cohort_metrics(background[(background.rq_time>=EVENT_START)&(background.rq_time<IMPACT_END)]),activity=periods,
             hourly=[dict(hour=h,overall=cohort_metrics(scored[(scored.rq_time>=h*3600)&(scored.rq_time<(h+1)*3600)]),background=cohort_metrics(background[(background.rq_time>=h*3600)&(background.rq_time<(h+1)*3600)])) for h in range(8,24)],
             zones=[dict(zone_id=z,zone_name=zones[z]['zone_name'],overall=cohort_metrics(scored[scored.zone==z]),background=cohort_metrics(background[background.zone==z])) for z in sorted(zones)],
             event_direct_minutes=(event.direct_route_travel_time/60).tolist(),event_mean_direct_minutes=float(event.direct_route_travel_time.mean()/60) if len(event) else None,
             event_wait_points=[dict(request_id=int(r.request_id),request_hour=float(r.rq_time/3600),wait_minutes=float((r.pickup_time-r.rq_time)/60)) for r in event[event.dropoff_time.notna()].itertuples()],
             event_by_minute=[dict(minute=m,requests=int(((event.rq_time>=m*60)&(event.rq_time<(m+1)*60)).sum()),served=int(((event.rq_time>=m*60)&(event.rq_time<(m+1)*60)&event.dropoff_time.notna()).sum())) for m in range(int(EVENT_START//60),int(np.ceil(EVENT_END/60)))],
             runtime_seconds={k:int(h)*3600+int(m)*60+int(s) for k,h,m,s in re.findall(r'(initialization|simulation|evaluation)\s*:\s*(\d+):(\d+):(\d+)',log)})
    out['overall']['trips_per_vehicle_hour']=out['overall']['served']/6400
    for cohort in ['overall','background','event']:
        q=out[cohort];assert q['served']+q['rejected']+q['other_unfinished']==q['demand']
    for a in periods.values():assert abs(sum(a['time_percent'].values())-100)<1e-6
    if gaussian:
        sys.path.insert(0,str(DATA.parent))
        from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel
        log_fc=pd.read_csv(run/'gaussian_forecast.csv')
        assert not log_fc.duplicated(['as_of','t0','t1','zone_id']).any()
        assert log_fc.output_scale.eq(1).all() and log_fc.noise_std.eq(.2).all() and log_fc.noise_mean.eq(0).all() and log_fc.noise_seed.eq(0).all() and log_fc.noise_mode.eq('relative').all()
        loaded=source[source.rq_time.ge(0)&source.rq_time.lt(END)&source.start.ne(source.end)].copy()
        times=loaded.rq_time.to_numpy()//30*30
        origins=loaded.start.map(node_zone).to_numpy();destinations=loaded.end.map(node_zone).to_numpy()
        zone_ids=tuple(sorted(zones));index={z:i for i,z in enumerate(zone_ids)}
        model=GaussianNoiseModel(mean=0,std=.2,seed=0,mode='relative')
        decisions=pd.read_csv(run/f'4-0_{prefix}_decisions.csv').set_index('sim_time')
        for (now,t0,t1),rows in log_fc.groupby(['as_of','t0','t1']):
            actual=np.zeros((len(zone_ids),len(zone_ids)));mask=(times>=t0)&(times<t1)
            np.add.at(actual,([index[z] for z in origins[mask]],[index[z] for z in destinations[mask]]),1)
            pred=model.predict(actual,key=(float(now),float(t0),float(t1),zone_ids))
            rows=rows.set_index('zone_id').loc[list(zone_ids)]
            np.testing.assert_allclose(rows.actual_departures,actual.sum(axis=1),atol=1e-9)
            np.testing.assert_allclose(rows.actual_destinations,actual.sum(axis=0),atol=1e-9)
            np.testing.assert_allclose(rows.departures,pred.sum(axis=1),atol=1e-8)
            np.testing.assert_allclose(rows.destinations,pred.sum(axis=0),atol=1e-8)
            assert abs(rows.departures.sum()-decisions.loc[now,'forecast_requests'])<1e-7
        out['forecast_windows']=log_fc.to_dict('records')
        fc=log_fc[(log_fc.as_of==log_fc.t0)&(log_fc.t1-log_fc.t0==horizon)&(log_fc.t0%3600==0)&log_fc.t0.ge(START)&log_fc.t0.lt(END)].copy()
        fc['hour']=fc.t0/3600;fc['prediction']=fc.departures
    else:
        fc=pd.read_csv(run/'xgboost_forecast.csv');fc['hour']=(pd.to_datetime(fc.hour_start)-pd.Timestamp('2018-11-12')).dt.total_seconds()/3600
        fc=fc[fc.hour.ge(8)&fc.hour.lt(24)].copy()
        fc['prediction']=fc.pickups_per_hour*fc.output_scale
        assert fc.output_scale.eq(.1).all() and fc.event_attendance.eq(0).all()
    assert len(fc)==1008 and not fc.duplicated(['hour','zone_id']).any()
    if pavone:
        solver_decisions=pd.read_csv(run/'4-0_pavone_decisions.csv')
        solver_zones=pd.read_csv(run/'4-0_pavone_zones.csv')
        for decision in solver_decisions.itertuples():
            assigned=moves[moves.sim_time.eq(decision.sim_time)]
            assert len(assigned)==decision.assigned_moves==decision.planned_moves
            if decision.solver_status!='optimal':assert len(assigned)==0
            else:
                inputs=solver_zones[solver_zones.sim_time.eq(decision.sim_time)]
                for zone in inputs.itertuples():
                    incoming=int(assigned.destination_zone.eq(zone.zone_id).sum());outgoing=int(assigned.origin_zone.eq(zone.zone_id).sum())
                    assert outgoing<=zone.idle and zone.excess+incoming-outgoing>=zone.target-1e-6
        out['solver_decisions']=solver_decisions.to_dict('records')
        # CSV blanks for non-optimal objectives become NaN; retain JSON-safe nulls.
        for row in out['solver_decisions']:
            if pd.isna(row['objective']):row['objective']=None
        statuses=solver_decisions.solver_status.value_counts().to_dict()
        out['solver_status_counts']={str(k):int(v) for k,v in statuses.items()}
    out['forecast_hourly']=fc.groupby('hour').prediction.sum().reset_index().to_dict('records')
    return out,cfg,users,scored,fc


def main(manifest_path=STUDY/'events/demand_manifest.json'):
    global EVENT_START,EVENT_END,ADDED_COUNT,IMPACT_END
    OUT.mkdir(exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text())
    EVENT_START=int(manifest['window_start_seconds']);EVENT_END=int(manifest['window_end_exclusive_seconds']);ADDED_COUNT=int(manifest['config']['sampled_requests'])
    IMPACT_END=min(END,max(EVENT_START+7200,EVENT_END+3600))
    zdir=DATA/'zones/Manhattan_Taxi_Zones_repositioning';zones={int(r['zone_id']):r for r in csv.DictReader((zdir/'general_information.csv').open())};node_zone={int(r['node_index']):int(r['zone_id']) for r in csv.DictReader((zdir/'Manhattan_2019_corrected/node_zone_info.csv').open())}
    base=pd.read_csv(DEMAND/manifest['config']['base_request_file'])
    ref,rc,ru,rs,rf=load_case(REFERENCE,'No event · XGBoost reference','reference',base,set(),node_zone,zones)
    records=[ref];frames=[rs];forecasts=[rf];configs=[rc]
    gaussian_prior_users=pd.read_csv(CALIBRATION/'results/monday_sample10_fleet400_greedy_gaussian_seed0/1_user-stats.csv')
    gaussian_no_event=cohort_metrics(gaussian_prior_users[gaussian_prior_users.rq_time.ge(START)&gaussian_prior_users.rq_time.lt(END)])
    bg_ids=set(base.loc[base.rq_time.ge(START)&base.rq_time.lt(END),'request_id'])
    reference_served=set(rs.loc[rs.dropoff_time.notna(),'request_id'])
    before_reference=ru[ru.dropoff_time.lt(EVENT_START)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
    cases=[dict(c,gaussian=False,pavone=False) for c in manifest['scenarios']]+[dict(c,gaussian=True,pavone=False) for c in manifest['scenarios']]+[dict(c,gaussian=True,pavone=True) for c in manifest['scenarios']]
    for case in cases:
        gaussian=case['gaussian'];pavone=case['pavone'];key=case['key']+('_pavone' if pavone else '_gaussian' if gaussian else '')
        source_path=DEMAND/case['request_file'];assert hashlib.sha256(source_path.read_bytes()).hexdigest()==case['request_sha256']
        source=pd.read_csv(source_path);pd.testing.assert_frame_equal(source.iloc[:len(base)].reset_index(drop=True),base)
        riders=pd.read_csv(STUDY/case['added_requests_file']);event_ids=set(riders.request_id);assert len(event_ids)==ADDED_COUNT
        scenario=case.get('scenario_name',f"monday_sample10_fleet400_event_{case['key']}_xgboost_seed0")
        if gaussian:scenario=scenario.replace('_xgboost_', '_pavone_highs_gaussian_' if pavone else '_gaussian_')
        run=STUDY/'results'/scenario
        result,cfg,users,scored,fc=load_case(run,case['zone_name']+(' · Pavone/HiGHS + Gaussian' if pavone else ' · Greedy + Gaussian' if gaussian else ' · Greedy + XGBoost'),key,source,event_ids,node_zone,zones,gaussian,pavone)
        assert result['overall']['demand']==19043+ADDED_COUNT and result['event']['demand']==ADDED_COUNT and result['background']['demand']==19043
        assert set(scored.loc[~scored.is_event,'request_id'])==bg_ids
        before=users[users.dropoff_time.lt(EVENT_START)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
        if gaussian and not pavone:
            prior_users=gaussian_prior_users
            cutoff=EVENT_START-3600
            early=users[users.dropoff_time.lt(cutoff)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
            early_ref=prior_users[prior_users.dropoff_time.lt(cutoff)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
            pd.testing.assert_frame_equal(early,early_ref,check_exact=False,atol=.03,rtol=0)
        elif not pavone:pd.testing.assert_frame_equal(before,before_reference,check_exact=False,atol=.03,rtol=0)
        current=set(scored.loc[~scored.is_event&scored.dropoff_time.notna(),'request_id'])
        result['background_lost_reference_served']=len(reference_served-current)
        result['background_gained_reference_unserved']=len(current-reference_served)
        result['background_net_served_change']=len(current)-len(reference_served)
        result['event_location']=case
        records.append(result);frames.append(scored);forecasts.append(fc);configs.append(cfg)
    for c in configs[1:]:
        assert all(rc.get(k)==c.get(k) for k in set(rc)|set(c) if k not in {'scenario_name','rq_file','study_name','op_fc_type','op_repo_method'} and not k.startswith('op_forecast_'))
    forecast_checks=[];forecast_exports=[]
    baseline=rf.sort_values(['hour','zone_id']).reset_index(drop=True)
    for i,(r,fc) in enumerate(zip(records,forecasts)):
        f=fc.sort_values(['hour','zone_id']).reset_index(drop=True)
        if not r['gaussian']:np.testing.assert_allclose(f.prediction,baseline.prediction,rtol=1e-10,atol=1e-8)
        forecast_exports.extend(dict(scenario=r['key'],hour=float(row.hour),zone_id=int(row.zone_id),prediction=float(row.prediction)) for row in f.itertuples())
        if r['key']!='reference':
            z=r['event_location']['zone_id'];actual=frames[i]
            for hour in range(8,24):
                forecast_checks.append(dict(scenario=r['key'],location=r['event_location']['zone_name'],gaussian=r['gaussian'],hour=hour,actual_requests=int((actual.zone.eq(z)&actual.rq_time.ge(hour*3600)&actual.rq_time.lt((hour+1)*3600)).sum()),forecast_requests=float(f.loc[f.zone_id.eq(z)&f.hour.eq(hour),'prediction'].iloc[0]),xgboost_forecast_requests=float(baseline.loc[baseline.zone_id.eq(z)&baseline.hour.eq(hour),'prediction'].iloc[0])))
    rolling=[]
    for j,r in enumerate(records[3:],1):
        z=r['event_location']['zone_id'];hours=rf[rf.zone_id.eq(z)].set_index('hour').prediction
        for v in r['forecast_windows']:
            if v['zone_id']!=z or not EVENT_START-3600<=v['as_of']<=EVENT_START+5400:continue
            t0,t1=v['t0'],v['t1'];xgb=0.0
            for hour in range(int(t0//3600),int(np.ceil(t1/3600))):
                xgb+=float(hours.loc[hour])*(min(t1,(hour+1)*3600)-max(t0,hour*3600))/3600
            rolling.append(dict(scenario=r['key'],location=r['event_location']['zone_name'],as_of=v['as_of'],t0=t0,t1=t1,actual_requests=v['actual_departures'],gaussian_forecast=v['departures'],xgboost_forecast=xgb))
    for i in range(2):
        pd.testing.assert_frame_equal(forecasts[3+i].reset_index(drop=True),forecasts[5+i].reset_index(drop=True))
    pd.DataFrame(rolling).to_csv(OUT/'forecast_rolling.csv',index=False)
    pd.DataFrame(forecast_exports).to_csv(OUT/'forecast_zone_hourly.csv',index=False)
    pd.DataFrame(forecast_checks).to_csv(OUT/'forecast_event_comparison.csv',index=False)
    midtown=next(c for c in manifest['scenarios'] if c['key']=='midtown')
    source=pd.read_csv(DEMAND/midtown['request_file']);event_ids=set(pd.read_csv(STUDY/midtown['added_requests_file']).request_id)
    long_run=STUDY/'results/monday_sample10_fleet400_event_midtown_greedy_gaussian_3h_seed0'
    long_case,long_config,_,_,long_forecasts=load_case(long_run,'Midtown · Greedy + Gaussian · 180 min','midtown_gaussian_3h',source,event_ids,node_zone,zones,gaussian=True,horizon=10800)
    baseline_config=configs[3]
    assert all(baseline_config.get(k)==long_config.get(k) for k in set(baseline_config)|set(long_config) if k not in {'scenario_name','op_repo_horizons'})
    long_case['horizon_seconds']=10800
    long_case['forecast_180min_hour_start_snapshots']=long_case.pop('forecast_hourly')
    horizon_cases=[records[3],long_case]
    prep=[]
    for r in horizon_cases:
        moves=pd.read_csv(STUDY/'results'/r['scenario']/'4-0_greedy_moves.csv')
        prep.append(dict(scenario=r['key'],instructions_to_midtown_15_18=int((moves.sim_time.ge(EVENT_START-10800)&moves.sim_time.le(EVENT_START)&moves.destination_zone.eq(midtown['zone_id'])).sum())))
    pd.DataFrame([dict(scenario=r['key'],horizon_minutes=60 if r is records[3] else 180,cohort=cohort,**r[cohort]) for r in horizon_cases for cohort in ['overall','background','event']]).to_csv(OUT/'horizon_comparison.csv',index=False)
    pd.DataFrame([dict(scenario=long_case['key'],hour=v['hour'],cohort=c,**v[c]) for v in long_case['hourly'] for c in ['overall','background']]).to_csv(OUT/'horizon_180min_hourly_service.csv',index=False)
    pd.DataFrame(long_case['forecast_windows']).to_csv(OUT/'horizon_180min_forecasts.csv',index=False)
    payload=dict(horizon_180min=long_case,horizon_preposition=prep,gaussian_no_event_reference=gaussian_no_event,forecast_rolling=rolling,forecast_event_comparison=forecast_checks,event_start_seconds=EVENT_START,event_end_seconds=EVENT_END,impact_end_seconds=IMPACT_END,config=manifest['config'],manifest=manifest,runs=records,notes=['Event-aware XGBoost uplift results are archived and excluded.','Gaussian uses actual future loaded OD demand including event requests, with relative noise mean 0, std 0.2, seed 0 and scale 1.0. This is an oracle benchmark.','XGBoost comparison is unaware and uses a different forecasting model and destination information; this is not an isolated awareness-only experiment.','Hourly forecasts are 60-minute predictions available at each hour start, not sums of overlapping rolling windows.'])
    (OUT/'metrics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    summaries=[];hourly=[];zone_rows=[];activity_rows=[]
    for r in records:
        for cohort in ['overall','background','event']:summaries.append(dict(scenario=r['key'],cohort=cohort,**r[cohort]))
        for h in r['hourly']:
            for cohort in ['overall','background']:hourly.append(dict(scenario=r['key'],hour=h['hour'],cohort=cohort,**h[cohort]))
        for z in r['zones']:
            for cohort in ['overall','background']:zone_rows.append(dict(scenario=r['key'],zone_id=z['zone_id'],zone_name=z['zone_name'],cohort=cohort,**z[cohort]))
        for name,a in r['activity'].items():activity_rows.append(dict(scenario=r['key'],period=name,vehicle_km=a['vehicle_km'],empty_km=a['empty_km'],reposition_km=a['reposition_km'],empty_distance_percent=a['empty_distance_percent'],**{k+'_percent':v for k,v in a['time_percent'].items()}))
    for name,data in [('summary',summaries),('hourly',hourly),('zones',zone_rows),('activity',activity_rows),('event_arrivals',[dict(scenario=r['key'],**m) for r in records[1:] for m in r['event_by_minute']])]:pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    charts=[]
    def add(title,fig,height=480):charts.append((title,render_chart(fig_style(fig,height))))
    fig=make_subplots(rows=1,cols=2,subplot_titles=[f'{ADDED_COUNT} added event customers only','Matched 19,043 background customers'])
    fig.add_trace(go.Bar(x=[r['label'] for r in records[1:]],y=[r['event']['served_percent'] for r in records[1:]],marker_color=COLORS[1:],text=[f"{r['event']['served_percent']:.2f}%" for r in records[1:]],textposition='outside',showlegend=False),row=1,col=1)
    fig.add_trace(go.Bar(x=[r['label'] for r in records],y=[r['background']['served_percent'] for r in records],marker_color=COLORS,text=[f"{r['background']['served_percent']:.2f}%" for r in records],textposition='outside',showlegend=False),row=1,col=2)
    fig.update_yaxes(range=[0,105],title_text='Served (%)');add('Separate the burst from background service',fig)
    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.12,subplot_titles=['Overall service by request hour','Background-only service · identical request cohorts','Rejected requests by request hour (including event demand)'])
    for i,r in enumerate(records):
        for row,cohort in [(1,'overall'),(2,'background')]:fig.add_trace(go.Scatter(x=list(range(8,24)),y=[h[cohort]['served_percent'] for h in r['hourly']],name=r['label'],mode='lines+markers',line_color=COLORS[i],showlegend=row==1,customdata=[[h[cohort]['demand'],h[cohort]['served'],h[cohort]['rejected']] for h in r['hourly']],hovertemplate='Request hour %{x}<br>Served %{y:.2f}%<br>Demand %{customdata[0]}<br>Served %{customdata[1]}<br>Rejected %{customdata[2]}<extra>%{fullData.name}</extra>'),row=row,col=1)
        fig.add_trace(go.Scatter(x=list(range(8,24)),y=[h['overall']['rejected'] for h in r['hourly']],name=r['label'],mode='lines+markers',line_color=COLORS[i],showlegend=False),row=3,col=1)
    fig.add_vrect(x0=EVENT_START/3600,x1=EVENT_END/3600,fillcolor='#d56825',opacity=.12,line_width=0,row='all',col=1)
    fig.update_yaxes(range=[0,105],title_text='Served (%)',row=1,col=1);fig.update_yaxes(range=[0,105],title_text='Served (%)',row=2,col=1);fig.update_yaxes(title_text='Rejected requests',rangemode='tozero',row=3,col=1);fig.update_xaxes(title_text='Request hour',tickvals=list(range(8,24)));add('Hourly service and spillover',fig,900)
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Event demand and served counts · one-minute request bins','Pickup waits among served event customers'])
    fig.add_trace(go.Bar(x=[(m['minute']+.5)/60 for m in records[1]['event_by_minute']],y=[m['requests'] for m in records[1]['event_by_minute']],name='Added demand (same times)',marker_color='#d6dfe9'),row=1,col=1)
    for i,r in enumerate(records[1:],1):
        fig.add_trace(go.Scatter(x=[(m['minute']+.5)/60 for m in r['event_by_minute']],y=[m['served'] for m in r['event_by_minute']],mode='lines+markers',name=r['label']+' served',line_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Scatter(x=[v['request_hour'] for v in r['event_wait_points']],y=[v['wait_minutes'] for v in r['event_wait_points']],mode='markers',name=r['label']+' wait',marker=dict(color=COLORS[i],size=5,opacity=.6),showlegend=False),row=1,col=2)
    fig.update_xaxes(title_text='Request time',range=[EVENT_START/3600,EVENT_END/3600],tickvals=np.linspace(EVENT_START,EVENT_END,5)/3600,ticktext=[f'{int(t)//3600:02d}:{int(t)%3600//60:02d}' for t in np.linspace(EVENT_START,EVENT_END,5)]);fig.update_yaxes(title_text='Requests',row=1,col=1);fig.update_yaxes(title_text='Wait (minutes)',row=1,col=2);add(f'The {(EVENT_END-EVENT_START)/60:g}-minute burst',fig,500)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.18,subplot_titles=[c['zone_name']+': next 60 minutes at each decision' for c in manifest['scenarios']])
    for j,case in enumerate(manifest['scenarios'],1):
        rows=[v for v in rolling if v['scenario']==case['key']+'_gaussian'];x=[v['as_of']/3600 for v in rows]
        for field,label,color,dash in [('actual_requests','Actual next 60 min','#9aa9ba','solid'),('xgboost_forecast','Unaware XGBoost','#246bce','dot'),('gaussian_forecast','Gaussian oracle','#377d57','dash')]:
            fig.add_trace(go.Scatter(x=x,y=[v[field] for v in rows],name=label,mode='lines+markers',line=dict(color=color,dash=dash),showlegend=j==1),row=j,col=1)
        fig.add_vrect(x0=EVENT_START/3600,x1=EVENT_END/3600,fillcolor='#888888',opacity=.1,line_width=0,row=j,col=1)
    fig.update_yaxes(title_text='Requests in next 60 min');fig.update_xaxes(title_text='Forecast decision hour',dtick=.5);add('Rolling forecast of the event demand',fig,700)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['zone_name'] for c in manifest['scenarios']])
    for j,case in enumerate(manifest['scenarios'],1):
        rows=[v for v in forecast_checks if v['scenario']==case['key']+'_gaussian' and EVENT_START//3600-1<=v['hour']<=EVENT_START//3600+4]
        hours=[v['hour'] for v in rows]
        for field,label,color in [('actual_requests','Actual requests','#b6c3d4'),('xgboost_forecast_requests','Unaware XGBoost','#246bce'),('forecast_requests','Gaussian oracle','#377d57')]:fig.add_trace(go.Bar(x=hours,y=[v[field] for v in rows],name=label,marker_color=color,showlegend=j==1,hovertemplate='Hour %{x}<br>Requests %{y:.3f}<extra>'+label+'</extra>'),row=1,col=j)
    fig.update_layout(barmode='group');fig.update_xaxes(title_text='Request hour',dtick=1);fig.update_yaxes(title_text='Requests per hour');add('Hourly venue demand and Gaussian forecast',fig,500)
    order=sorted(range(63),key=lambda z:-ref['zones'][z]['background']['demand']);names=[zones[z]['zone_name'] for z in order]
    fig=make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.08,subplot_titles=['Midtown case versus no-event reference','Flatiron case versus no-event reference'])
    for j,r in enumerate(records[1:3],1):
        fig.add_trace(go.Scatter(y=names,x=[ref['zones'][z]['background']['served_percent'] for z in order],mode='markers',name='No event',marker_color=COLORS[0],showlegend=j==1),row=1,col=j)
        fig.add_trace(go.Scatter(y=names,x=[r['zones'][z]['background']['served_percent'] for z in order],mode='markers',name=r['label'],marker_color=COLORS[j]),row=1,col=j)
        gaussian=records[j+2]
        fig.add_trace(go.Scatter(y=names,x=[gaussian['zones'][z]['background']['served_percent'] for z in order],mode='markers',name=gaussian['label'],marker=dict(color=COLORS[j+2],symbol='diamond')),row=1,col=j)
        pavone_case=records[j+4]
        fig.add_trace(go.Scatter(y=names,x=[pavone_case['zones'][z]['background']['served_percent'] for z in order],mode='markers',name=pavone_case['label'],marker=dict(color=COLORS[j+4],symbol='cross')),row=1,col=j)
    fig.update_yaxes(autorange='reversed',tickmode='array',tickvals=names,tickfont=dict(size=14));fig.update_xaxes(range=[0,105],title_text='Background customers served (%)');fig_style(fig,1800);fig.update_layout(margin=dict(l=290,r=30,t=60,b=80));charts.append(('Background service across all 63 pickup zones',render_chart(fig)))
    fig=make_subplots(rows=2,cols=2,subplot_titles=['Warm-up','Scoring','Event and recovery window','Final drain'],vertical_spacing=.25)
    for j,period in enumerate(['warmup','scoring','event_and_recovery','drain']):
        for status,color in {'carrying':'#246bce','empty_driving':'#e09b37','boarding':'#46a18b','repositioning':'#8b50ad','idle':'#d6dfe9','other':'#888888'}.items():fig.add_trace(go.Bar(x=[r['label'] for r in records],y=[r['activity'].get(period,{}).get('time_percent',{}).get(status,0) for r in records],name=status.replace('_',' ').title(),marker_color=color,showlegend=j==0),row=j//2+1,col=j%2+1)
    fig.update_layout(barmode='stack');fig.update_yaxes(range=[0,100],title_text='Fleet time (%)');add('Fleet use around the shock',fig,800)
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Event destination mix: estimated direct travel duration','Mean pickup wait: event versus background customers'])
    for i,r in enumerate(records[1:],1):
        if not r['gaussian']:fig.add_trace(go.Histogram(x=r['event_direct_minutes'],xbins=dict(start=0,end=float(np.ceil(max(v for case in records[1:] for v in case['event_direct_minutes'])/5)*5+5),size=5),opacity=.65,name=r['label'],marker_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Bar(x=['Event','Background'],y=[r['event']['wait_mean_seconds']/60 if r['event']['wait_mean_seconds'] is not None else None,r['background']['wait_mean_seconds']/60],name=r['label'],marker_color=COLORS[i],showlegend=False),row=1,col=2)
    fig.update_xaxes(title_text='Direct trip minutes',row=1,col=1);fig.update_yaxes(title_text='Requests',row=1,col=1);fig.update_yaxes(title_text='Wait (minutes)',row=1,col=2);add('Destination mix and passenger experience',fig,500)
    fig=make_subplots(rows=1,cols=3,subplot_titles=['Scoring vehicle km','Scoring empty distance (%)','Real simulation minutes'])
    for j,values in enumerate([[r['activity']['scoring']['vehicle_km'] for r in records],[r['activity']['scoring']['empty_distance_percent'] for r in records],[r['runtime_seconds']['simulation']/60 for r in records]],1):fig.add_trace(go.Bar(x=[r['label'] for r in records],y=values,marker_color=COLORS,text=[f'{v:.1f}' for v in values],textposition='outside',showlegend=False),row=1,col=j)
    add('Driving cost and computation',fig,500)
    solver_export=[dict(scenario=r['key'],**v) for r in records[5:] for v in r['solver_decisions']]
    pd.DataFrame(solver_export).to_csv(OUT/'pavone_solver_decisions.csv',index=False)
    fig=go.Figure()
    for status in ['optimal','infeasible','limit','no_idle']:
        fig.add_trace(go.Bar(x=[r['label'] for r in records[5:]],y=[r['solver_status_counts'].get(status,0) for r in records[5:]],name=status))
    fig.update_layout(barmode='stack');fig.update_yaxes(title_text='Repositioning decisions');add('Pavone solver outcomes · failures issue no moves',fig,500)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=['Midtown: service by request hour','Matched background service by request hour'],vertical_spacing=.18)
    for r,color in zip(horizon_cases,['#377d57','#a357b0']):
        for row,cohort in [(1,'overall'),(2,'background')]:fig.add_trace(go.Scatter(x=list(range(8,24)),y=[v[cohort]['served_percent'] for v in r['hourly']],mode='lines+markers',name=r['label'],line_color=color,showlegend=row==1),row=row,col=1)
    fig.update_yaxes(title_text='Served (%)',range=[0,105]);fig.update_xaxes(title_text='Request hour',dtick=1);add('Midtown greedy: 60 versus 180-minute horizon',fig,700)
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Event customers served by request minute','Forecasted Midtown requests in the next 180 minutes'])
    for r,color in zip(horizon_cases,['#377d57','#a357b0']):fig.add_trace(go.Scatter(x=[v['minute']/60 for v in r['event_by_minute']],y=[v['served'] for v in r['event_by_minute']],mode='lines+markers',name=r['label'],line_color=color),row=1,col=1)
    windows=[v for v in long_case['forecast_windows'] if v['zone_id']==midtown['zone_id'] and EVENT_START-10800<=v['as_of']<=EVENT_START+1800]
    for field,label,color in [('actual_departures','Actual next 180 min','#9aa9ba'),('departures','Gaussian next 180 min','#a357b0')]:fig.add_trace(go.Scatter(x=[v['as_of']/3600 for v in windows],y=[v[field] for v in windows],mode='lines+markers',name=label,line_color=color),row=1,col=2)
    fig.update_xaxes(title_text='Request hour',row=1,col=1);fig.update_xaxes(title_text='Forecast decision hour',row=1,col=2);fig.update_yaxes(title_text='Served requests',row=1,col=1);fig.update_yaxes(title_text='Requests per 180-minute window',row=1,col=2);add('Three-hour event anticipation and served arrivals',fig,550)
    sections=''.join(f'<section id="chart{i}"><h2>{html.escape(title)}</h2>{chart}</section>' for i,(title,chart) in enumerate(charts))
    def fmt(value,kind):
        if value is None:return '—'
        return f'{int(value):,}' if kind=='count' else f'{value/60:.2f} min' if kind=='min' else f'{value:.2f}'+('%' if kind=='pct' else '')
    metrics=[('Requests','demand','count'),('Customers served','served','count'),('Served','served_percent','pct'),('Rejected','rejected','count'),('Unfinished after drain','other_unfinished','count'),('Mean pickup wait','wait_mean_seconds','min'),('Median pickup wait','wait_median_seconds','min'),('95th-percentile pickup wait','wait_p95_seconds','min'),('Served customers waiting >5 minutes','wait_over_300_percent','pct'),('Mean onboard time','ride_mean_seconds','min')]
    def table(cohort,include_ref=True):
        chosen=records if include_ref else records[1:]
        return '<table><thead><tr><th>Metric</th>'+''.join('<th>'+r['label']+'</th>' for r in chosen)+'</tr></thead><tbody>'+''.join('<tr><th>'+label+'</th>'+''.join('<td>'+fmt(r[cohort][key],kind)+'</td>' for r in chosen)+'</tr>' for label,key,kind in metrics)+'</tbody></table>'
    spill=''.join(f"<tr><td>{r['label']}</td><td>{r['background_lost_reference_served']}</td><td>{r['background_gained_reference_unserved']}</td><td>{r['background_net_served_change']:+d}</td></tr>" for r in records[1:])
    css='''*{box-sizing:border-box}body{margin:0;background:#edf2f7;color:#182c42;font:16px/1.55 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:36px 24px}h1{font-size:36px;margin:8px 0}h2{font-size:23px}section,.intro{background:white;border:1px solid #dce4ee;border-radius:14px;padding:24px;margin:22px 0;overflow-x:auto}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}.card{padding:20px;background:white;border-left:5px solid #246bce;border-radius:10px}.card strong{font-size:30px;display:block}table{border-collapse:collapse;min-width:650px;width:100%}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce4ee}thead{background:#edf2f7}tbody th{font-weight:500}.note{color:#4e6177;font-size:14px}a{color:#1557a8}nav{display:flex;flex-wrap:wrap;gap:16px}.eyebrow{font-size:14px;font-weight:700;color:#246bce;letter-spacing:.08em}@media(max-width:700px){main{padding:16px}section,.intro{padding:14px}h1{font-size:28px}}'''
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Event location stress tests</title><style>'+css+'</style><script>'+get_plotlyjs()+'</script></head><body><main><div class="eyebrow">AMS-560 / FLEET EVALUATION</div><h1>Event location stress tests</h1><p>Midtown Center versus Flatiron · Monday 2018-11-12 · 400 taxis · 10% sample</p><div class="intro"><strong>PavoneFCV2/HiGHS versus greedy on the same Gaussian event forecasts.</strong><p>Each event adds exactly 400 pickup requests at its zone representative node, with paired random request times from 18:00 to 18:20. Destinations follow historical trips from each origin zone. Gaussian forecasts use actual future loaded OD counts including these event requests, with independent relative Gaussian noise per OD cell: mean 0, standard deviation 0.2, seed 0, clipped at zero. Scale 1.0 because demand is already sampled at 10%. This is an oracle benchmark, not an operational event predictor.</p><p>Main greedy comparisons use 15-minute decisions and a 60-minute horizon; the separate Midtown experiment below uses 180 minutes, with 400 single-seat taxis, maximum wait 480 seconds, midnight–08:00 warm-up and 08:00–24:00 scoring. The new PavoneFCV2HiGHS runs use the same Gaussian forecasts and service constraints. Greedy Gaussian and unaware XGBoost event runs remain for comparison; the no-event XGBoost run is contextual. The two learned event-uplift XGBoost runs have been removed from the active comparison and archived.</p><p class="note">Exactly 400 event requests with uniform random times is a Poisson process conditioned on that count. Event duration, count and seed remain configurable. Changing to Gaussian also changes OD information and forecast behavior throughout the day; this is not an awareness-only comparison.</p><nav><a href="#horizon">Three-hour horizon</a><a href="#pavone">Pavone comparison</a><a href="#comparison">Gaussian comparison</a><a href="#events">Event customers</a><a href="#background">Background spillover</a><a href="#chart2">Burst timing</a><a href="#chart3">Forecasts</a><a href="#methods">Methods and downloads</a></nav></div>'
    start_label=f'{EVENT_START//3600:02d}:{EVENT_START%3600//60:02d}';end_label=f'{EVENT_END//3600:02d}:{EVENT_END%3600//60:02d}'
    page=page.replace('exactly 400 pickup requests',f'exactly {ADDED_COUNT} pickup requests').replace('from 18:00 to 18:20',f'from {start_label} to {end_label}').replace('exactly 400 requests',f'exactly {ADDED_COUNT} requests').replace('averaging 20/minute',f'averaging {ADDED_COUNT/((EVENT_END-EVENT_START)/60):g}/minute')
    page+='<div class="cards">'+''.join(f'<div class="card" style="border-color:{COLORS[i]}">{r["label"]}<strong>{r["event"]["served"]} / {ADDED_COUNT} event customers</strong>{r["event"]["served_percent"]:.2f}% served · {r["background"]["served_percent"]:.2f}% background served</div>' for i,r in enumerate(records[1:],1))+'</div>'
    page+='<section id="events"><h2>Event customers only</h2>'+table('event',False)+'</section><section id="background"><h2>Matched background customers</h2>'+table('background')+'<h3>Changes in which background customers get served</h3><table><thead><tr><th>Case</th><th>Reference-served customers lost</th><th>Reference-unserved customers gained</th><th>Net served change</th></tr></thead><tbody>'+spill+'</tbody></table></section><section><h2>Overall scored requests</h2>'+table('overall')+'<p class="note">No-event reference: 19,043 requests. Each event case: 19,443. Event and matched-background cohorts are separated above to avoid hiding burst failures in overall percentages. Wait metrics include completed customers only.</p></section>'
    paired_rows=[]
    forecast_rows=[]
    for i,gaussian in enumerate(records[3:5],1):
        unaware=records[i]
        paired_rows.append(f"<tr><td>{gaussian['event_location']['zone_name']}</td><td>{unaware['event']['served']}</td><td>{gaussian['event']['served']}</td><td>{gaussian['event']['served']-unaware['event']['served']:+d}</td><td>{gaussian['event']['served_percent']-unaware['event']['served_percent']:+.2f} pp</td><td>{gaussian['background']['served']-unaware['background']['served']:+d}</td></tr>")
        f=next(v for v in forecast_checks if v['scenario']==gaussian['key'] and v['hour']==EVENT_START//3600)
        forecast_rows.append(f"<tr><td>{f['location']}</td><td>{f['actual_requests']}</td><td>{f['xgboost_forecast_requests']:.3f}</td><td>{f['forecast_requests']:.3f}</td></tr>")
    page+='<section id="comparison"><h2>Gaussian oracle versus unaware XGBoost</h2><table><thead><tr><th>Location</th><th>Event served: XGBoost</th><th>Event served: Gaussian</th><th>Additional event customers served</th><th>Event service change</th><th>Background served change</th></tr></thead><tbody>'+''.join(paired_rows)+'</tbody></table><p class="note">Same request file, initial state, fleet and seed. Forecast type and its information change. These are single-run comparisons without uncertainty estimates.</p><h3>Venue forecast during the event hour</h3><table><thead><tr><th>Location</th><th>Actual total requests</th><th>Unaware XGBoost</th><th>Gaussian oracle</th></tr></thead><tbody>'+''.join(forecast_rows)+'</tbody></table><p class="note">Hourly forecasts are issued at the hour start for the next 60 minutes. Actual totals include background plus all injected requests. Rolling forecasts overlap and are never added together. Daily service is demand-weighted, not an unweighted average of hourly rates.</p></section>'
    rows=f"<tr><td>No-event Gaussian reference</td><td>{gaussian_no_event['served']:,}</td><td>{gaussian_no_event['served_percent']:.2f}%</td><td>—</td></tr>"
    for r in records[3:]:rows+=f"<tr><td>{r['label']}</td><td>{r['background']['served']:,}</td><td>{r['background']['served_percent']:.2f}%</td><td>{r['background']['served']-gaussian_no_event['served']:+d}</td></tr>"
    page+='<section><h2>Background impact within the Gaussian model</h2><table><thead><tr><th>Case</th><th>Background served / 19,043</th><th>Background service</th><th>Change versus no-event Gaussian</th></tr></thead><tbody>'+rows+'</tbody></table><p class="note">The preserved no-event Gaussian run provides the same-model background reference. Its service differs from the 98.72% no-event XGBoost reference shown in the main comparison.</p></section>'
    paired=[]
    for i,r in enumerate(records[5:]):
        base=records[3+i]
        paired.append(f"<tr><td>{r['event_location']['zone_name']}</td><td>{base['event']['served']} ({base['event']['served_percent']:.2f}%)</td><td>{r['event']['served']} ({r['event']['served_percent']:.2f}%)</td><td>{r['event']['served']-base['event']['served']:+d}</td><td>{r['background']['served']-base['background']['served']:+d}</td><td>{html.escape(str(r['solver_status_counts']))}</td></tr>")
    page+='<section id="pavone"><h2>PavoneFCV2/HiGHS versus greedy · identical Gaussian forecasts</h2><table><thead><tr><th>Location</th><th>Greedy event served</th><th>Pavone event served</th><th>Event served change</th><th>Background served change</th><th>Solver decisions</th></tr></thead><tbody>'+''.join(paired)+'</tbody></table><p class="note">SciPy/HiGHS solves the original integer transport objective and balance constraints, with outbound flows capped by idle supply. No slack penalties or event-specific targets are added. Infeasible/non-optimal decisions issue no moves, matching the original policy. Solver states are reported rather than hidden. Changing policy changes fleet evolution throughout the day; the no-event Gaussian reference is greedy.</p></section>'
    horizon_rows=[]
    for label,cohort,key,kind in [('Event customers served','event','served','count'),('Event service','event','served_percent','pct'),('Event rejected','event','rejected','count'),('Mean served-event wait','event','wait_mean_seconds','min'),('P95 served-event wait','event','wait_p95_seconds','min'),('Background customers served','background','served','count'),('Background service','background','served_percent','pct'),('Total customers served','overall','served','count'),('Overall service','overall','served_percent','pct')]:
        horizon_rows.append('<tr><th>'+label+'</th>'+''.join('<td>'+fmt(r[cohort][key],kind)+'</td>' for r in horizon_cases)+'</tr>')
    horizon_rows.append('<tr><th>Instructions into Midtown, 15:00–18:00 inclusive</th>'+''.join('<td>'+str(v['instructions_to_midtown_15_18'])+'</td>' for v in prep)+'</tr>')
    page+='<section id="horizon"><h2>Midtown greedy: three-hour horizon experiment</h2><table><thead><tr><th>Metric</th><th>60 minutes</th><th>180 minutes</th></tr></thead><tbody>'+''.join(horizon_rows)+'</tbody></table><p class="note">Only op_repo_horizons changes from [0,3600] to [0,10800]. Fleet, event source, initial placement, Gaussian parameters and seeds, wait constraints and 15-minute decisions are fixed. This setting jointly changes forecast lookahead, local reserve targets and the maximum allowed move travel time, throughout warm-up and scoring. Gaussian noise is keyed by query interval, so the same seed does not produce identical draws for different horizons. Three-hour forecast totals are exported separately and are not labeled as hourly predictions. The oracle has no loaded requests beyond midnight.</p><p><a href="horizon_comparison.csv">Horizon cohort comparison</a> · <a href="horizon_180min_hourly_service.csv">180-minute hourly service</a> · <a href="horizon_180min_forecasts.csv">Actual three-hour forecast queries</a></p></section>'
    page+=sections
    page+='''<section id="methods"><h2>Methods and limits</h2><ul><li>Background request rows retain their original order; event requests are appended and processed after background within shared 30-second steps. The same convention applies to every run.</li><li>Exactly 400 pickups per location use paired times and historical destination distributions. The different destination mixes mean this is not a pure origin-geography experiment.</li><li>Gaussian sees future loaded requests including the injected event, and forecasts OD counts with independent noise per cell. Destination totals describe destinations of requests made in the forecast interval, not physical drop-off times. Aggregate noise is not necessarily 20%. XGBoost remains unaware and uses historical destination information. Gaussian scale is 1, while XGBoost full-demand outputs are scaled to 0.1.</li><li>Forecast truth and seeded Gaussian outputs are independently reconstructed from the loaded source demand, with request times rounded down to 30-second steps. Hour-start snapshots and rolling 60-minute windows are shown separately. No overlapping forecasts are summed.</li><li>Greedy Gaussian pre-17:00 completed trips match the preserved no-event Gaussian run. Pavone has a different controller from the start and is not expected to match those trips. Its earlier outcomes can differ from XGBoost because its forecasts differ throughout the day. The no-event reference shown here is XGBoost.</li><li>Scored cohorts use request times [08:00,24:00); accepted trips completing during final drain count as served. Wait statistics include completed requests only. Rejections are unmet demand, not voluntary abandonment.</li><li>Fleet idle time comes from gaps between active legs and does not establish dispatch eligibility. Distance crossing time boundaries is allocated proportionally to elapsed leg time. Empty distance includes repositioning, also exported separately.</li><li>This is one day and one seed. Gaussian has no future loaded demand beyond midnight; XGBoost may forecast beyond midnight. Saved XGBoost training dates are unverified.</li><li>The discarded built-in event-uplift results are archived for provenance and excluded from all active charts and exports.</li></ul><h2>Downloads</h2><p><a href="pavone_solver_decisions.csv">Pavone solver decisions</a> · <a href="forecast_rolling.csv">Rolling venue forecasts</a> · <a href="forecast_event_comparison.csv">Hourly venue forecasts</a> · <a href="forecast_zone_hourly.csv">All-zone hourly forecasts</a> · <a href="summary.csv">Cohort summary</a> · <a href="hourly.csv">Hourly service</a> · <a href="zones.csv">Zone service</a> · <a href="activity.csv">Fleet activity</a> · <a href="event_arrivals.csv">Event arrivals</a> · <a href="metrics.json">Complete JSON</a></p></section></main></body></html>'''
    page=page.replace('19,443',f'{19043+ADDED_COUNT:,}').replace('400 new event customers',f'{ADDED_COUNT} new event customers').replace('exactly 400 valid added requests',f'exactly {ADDED_COUNT} valid added requests')
    (OUT/'index.html').write_text(page)
    summary={k:v for k,v in long_case.items() if k not in ['hourly','zones','event_wait_points','event_by_minute','event_direct_minutes','forecast_180min_hour_start_snapshots','forecast_windows']}
    (long_run/'event_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({r['key']:{k:r[k] for k in ['overall','background','event']} for r in records},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=STUDY/'events/demand_manifest.json')
    args=parser.parse_args();main(args.manifest)
