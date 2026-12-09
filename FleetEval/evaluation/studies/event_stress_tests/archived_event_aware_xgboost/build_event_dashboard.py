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
COLORS=['#246bce','#8b50ad','#d56825','#377d57','#ba4058']
REFERENCE=CALIBRATION/'results/monday_sample10_fleet400_greedy_xgboost_seed0'


def load_case(run,label,key,source,event_ids,node_zone,zones,aware=False):
    cfg=json.loads((run/'00_config.json').read_text())['scenario_parameters']
    log=(run/'00_simulation.log').read_text();assert f"Scenario {cfg['scenario_name']} finished:" in log
    assert cfg['op_fleet_composition']=={'single_user_vehtype':400} and cfg['op_forecast_scale']==.1
    assert cfg['op_fc_type']=='XGBoostDemandForecast' and cfg['op_forecast_quantile']=='median'
    assert cfg['op_repo_horizons']==[0,3600] and cfg['op_repo_timestep']==900 
    assert bool(cfg.get('op_forecast_events_path'))==aware
    if aware:assert cfg['op_forecast_event_scale']==.1
    users=pd.read_csv(run/'1_user-stats.csv');scored=users[(users.rq_time>=START)&(users.rq_time<END)].copy()
    truth=source[(source.rq_time>=START)&(source.rq_time<END)&source.start.ne(source.end)]
    assert set(scored.request_id)==set(truth.request_id) and len(scored)==len(truth)
    scored['is_event']=scored.request_id.isin(event_ids)
    scored['zone']=scored.start.str.split(';').str[0].astype(int).map(node_zone)
    event=scored[scored.is_event];background=scored[~scored.is_event]
    legs=pd.read_csv(run/'2-0_op-stats.csv');assert legs.loc[legs.driven_distance>0,'occupancy'].max()<=1
    moves_path=run/'4-0_greedy_moves.csv';moves=pd.read_csv(moves_path) if moves_path.exists() else pd.DataFrame(columns=['sim_time','vehicle_id'])
    finish=max(END,float(legs.end_time.max()))
    periods={name:period_activity(legs,moves,a,b) for name,a,b in [('warmup',0,START),('scoring',START,END),('event_and_recovery',EVENT_START,IMPACT_END),('drain',END,finish)] if b>a}
    out=dict(key=key,label=label,event_aware=aware,scenario=cfg['scenario_name'],overall=cohort_metrics(scored),background=cohort_metrics(background),event=cohort_metrics(event),background_18_20=cohort_metrics(background[(background.rq_time>=EVENT_START)&(background.rq_time<IMPACT_END)]),activity=periods,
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
    fc=pd.read_csv(run/'xgboost_forecast.csv');fc['hour']=(pd.to_datetime(fc.hour_start)-pd.Timestamp('2018-11-12')).dt.total_seconds()/3600
    fc=fc[fc.hour.ge(8)&fc.hour.lt(24)].copy();assert len(fc)==1008 and not fc.duplicated(['hour','zone_id']).any()
    fc['prediction']=fc.pickups_per_hour*fc.output_scale
    assert fc.output_scale.eq(.1).all()
    if aware:assert fc.event_attendance.eq(4000).sum()==1 and fc.event_attendance.isin([0,4000]).all()
    else:assert fc.event_attendance.eq(0).all()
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
    ref,rc,ru,rs,rf=load_case(REFERENCE,'No event (preserved reference)','reference',base,set(),node_zone,zones)
    records=[ref];frames=[rs];forecasts=[rf];configs=[rc]
    bg_ids=set(base.loc[base.rq_time.ge(START)&base.rq_time.lt(END),'request_id'])
    reference_served=set(rs.loc[rs.dropoff_time.notna(),'request_id'])
    before_reference=ru[ru.dropoff_time.lt(EVENT_START)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
    cases=[dict(c,event_aware=False) for c in manifest['scenarios']]+[dict(c,event_aware=True) for c in manifest['scenarios']]
    for case in cases:
        aware=case['event_aware']; key=case['key']+('_aware' if aware else '')
        source_path=DEMAND/case['request_file'];assert hashlib.sha256(source_path.read_bytes()).hexdigest()==case['request_sha256']
        source=pd.read_csv(source_path);pd.testing.assert_frame_equal(source.iloc[:len(base)].reset_index(drop=True),base)
        riders=pd.read_csv(STUDY/case['added_requests_file']);event_ids=set(riders.request_id);assert len(event_ids)==ADDED_COUNT
        scenario=case.get('scenario_name',f"monday_sample10_fleet400_event_{case['key']}_xgboost_seed0")
        if aware:scenario=scenario.replace('_xgboost_', '_xgboost_aware_')
        run=STUDY/'results'/scenario
        result,cfg,users,scored,fc=load_case(run,case['zone_name']+(' · aware' if aware else ' · unaware'),key,source,event_ids,node_zone,zones,aware)
        assert result['overall']['demand']==19043+ADDED_COUNT and result['event']['demand']==ADDED_COUNT and result['background']['demand']==19043
        assert set(scored.loc[~scored.is_event,'request_id'])==bg_ids
        before=users[users.dropoff_time.lt(EVENT_START)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
        if aware:
            # Earliest learned uplift is at 17:00; a 60-minute horizon can first see it after 16:00.
            early=users[users.dropoff_time.lt(EVENT_START-7200)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
            early_ref=ru[ru.dropoff_time.lt(EVENT_START-7200)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index()
            pd.testing.assert_frame_equal(early,early_ref,check_exact=False,atol=.03,rtol=0)
        else:pd.testing.assert_frame_equal(before,before_reference,check_exact=False,atol=.03,rtol=0)
        current=set(scored.loc[~scored.is_event&scored.dropoff_time.notna(),'request_id'])
        result['background_lost_reference_served']=len(reference_served-current)
        result['background_gained_reference_unserved']=len(current-reference_served)
        result['background_net_served_change']=len(current)-len(reference_served)
        result['event_location']=case
        records.append(result);frames.append(scored);forecasts.append(fc);configs.append(cfg)
    for c in configs[1:]:
        assert all(rc.get(k)==c.get(k) for k in set(rc)|set(c) if k not in {'scenario_name','rq_file','study_name','op_forecast_events_path','op_forecast_event_scale'})
    model_dir=(STUDY.parents[3]/'Demand_Predictor/saved_models')
    uplift=json.loads((model_dir/'event_uplift.json').read_text())
    forecast_checks=[];forecast_exports=[]
    baseline=rf.sort_values(['hour','zone_id']).reset_index(drop=True)
    for r,fc in zip(records,forecasts):
        f=fc.sort_values(['hour','zone_id']).reset_index(drop=True)
        expected=np.zeros(len(f))
        if r['event_aware']:
            zone=r['event_location']['zone_id']
            for offset,values in uplift['extra_trips_per_hour'].items():
                expected[(f.zone_id==zone)&(f.hour==EVENT_START//3600+int(offset))]=.1*np.interp(np.log(4000),np.log(uplift['band_centres']),values)
        np.testing.assert_allclose(f.prediction.to_numpy()-baseline.prediction.to_numpy(),expected,rtol=1e-8,atol=1e-7)
        forecast_exports.extend(dict(scenario=r['key'],hour=float(row.hour),zone_id=int(row.zone_id),prediction=float(row.prediction),event_attendance=float(row.event_attendance)) for row in f.itertuples())
        if r['key']!='reference':
            z=r['event_location']['zone_id'];actual=frames[records.index(r)]
            for hour in range(8,24):
                forecast_checks.append(dict(scenario=r['key'],location=r['event_location']['zone_name'],event_aware=r['event_aware'],hour=hour,actual_requests=int((actual.zone.eq(z)&actual.rq_time.ge(hour*3600)&actual.rq_time.lt((hour+1)*3600)).sum()),forecast_requests=float(f.loc[f.zone_id.eq(z)&f.hour.eq(hour),'prediction'].iloc[0]),unaware_forecast_requests=float(baseline.loc[baseline.zone_id.eq(z)&baseline.hour.eq(hour),'prediction'].iloc[0]),event_uplift_requests=float(expected[(f.zone_id==z)&(f.hour==hour)].sum())))
    pd.DataFrame(forecast_exports).to_csv(OUT/'forecast_zone_hourly.csv',index=False)
    pd.DataFrame(forecast_checks).to_csv(OUT/'forecast_event_comparison.csv',index=False)
    payload=dict(forecast_event_comparison=forecast_checks,event_start_seconds=EVENT_START,event_end_seconds=EVENT_END,impact_end_seconds=IMPACT_END,config=manifest['config'],manifest=manifest,runs=records,notes=['No-event reference has 19,043 scored requests; event cases each have 19,443. Compare event and matched background cohorts separately.','Unaware cases match reference completed trips before 18:00; aware cases match before 16:00, ahead of anticipatory repositioning.','Aware forecasts equal the unchanged normal forecast plus the saved event uplift at attendance 4000, scaled by 0.10. Historical destination mixes vary by event origin.'])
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
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.18,subplot_titles=[c['zone_name']+': actual pickups versus unaware / aware forecast' for c in manifest['scenarios']])
    for j,(case,frame) in enumerate(zip(manifest['scenarios'],frames[1:]),1):
        minutes=np.arange(max(0,EVENT_START//60-30),min(1440,max(EVENT_START//60+90,int(np.ceil(EVENT_END/60))+30)));z=case['zone_id'];actual=[int((frame.zone.eq(z)&frame.rq_time.ge(m*60)&frame.rq_time.lt((m+1)*60)).sum()) for m in minutes]
        prior=[int((rs.zone.eq(z)&rs.rq_time.ge(m*60)&rs.rq_time.lt((m+1)*60)).sum()) for m in minutes]
        forecast=rf[rf.zone_id.eq(z)].set_index('hour').prediction
        fig.add_trace(go.Bar(x=(minutes+.5)/60,y=actual,name='Actual with event',marker_color=COLORS[j],showlegend=j==1),row=j,col=1)
        fig.add_trace(go.Scatter(x=(minutes+.5)/60,y=prior,name='Background actual',line=dict(color='#9aa9ba',dash='dot'),showlegend=j==1),row=j,col=1)
        fig.add_trace(go.Scatter(x=(minutes+.5)/60,y=[float(forecast.loc[m//60])/60 for m in minutes],name='Unaware XGBoost rate',line_color='#246bce',showlegend=j==1),row=j,col=1)
        aware_fc=forecasts[j+2]; aware_rate=aware_fc[aware_fc.zone_id.eq(z)].set_index('hour').prediction
        fig.add_trace(go.Scatter(x=(minutes+.5)/60,y=[float(aware_rate.loc[m//60])/60 for m in minutes],name='Aware XGBoost rate',line=dict(color='#377d57',dash='dash'),showlegend=j==1),row=j,col=1)
        fig.add_vrect(x0=EVENT_START/3600,x1=EVENT_END/3600,fillcolor='#888888',opacity=.1,line_width=0,row=j,col=1)
    fig.update_yaxes(title_text='Requests / minute');fig.update_xaxes(title_text='Request time',tickvals=np.linspace(minutes[0],minutes[-1]+1,5)/60,ticktext=[f'{int(t)//60:02d}:{int(t)%60:02d}' for t in np.linspace(minutes[0],minutes[-1]+1,5)]);add('Demand shock versus unaware and built-in aware forecasts',fig,700)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['zone_name'] for c in manifest['scenarios']])
    for j,case in enumerate(manifest['scenarios'],1):
        rows=[v for v in forecast_checks if v['scenario']==case['key']+'_aware' and EVENT_START//3600-1<=v['hour']<=EVENT_START//3600+4]
        hours=[v['hour'] for v in rows]
        for field,label,color in [('actual_requests','Actual requests','#b6c3d4'),('unaware_forecast_requests','Unaware forecast','#246bce'),('forecast_requests','Built-in aware forecast','#377d57')]:fig.add_trace(go.Bar(x=hours,y=[v[field] for v in rows],name=label,marker_color=color,showlegend=j==1,hovertemplate='Hour %{x}<br>Requests %{y:.3f}<extra>'+label+'</extra>'),row=1,col=j)
    fig.update_layout(barmode='group');fig.update_xaxes(title_text='Request hour',dtick=1);fig.update_yaxes(title_text='Requests per hour');add('Hourly venue demand and event-aware forecast',fig,500)
    order=sorted(range(63),key=lambda z:-ref['zones'][z]['background']['demand']);names=[zones[z]['zone_name'] for z in order]
    fig=make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.08,subplot_titles=['Midtown case versus no-event reference','Flatiron case versus no-event reference'])
    for j,r in enumerate(records[1:3],1):
        fig.add_trace(go.Scatter(y=names,x=[ref['zones'][z]['background']['served_percent'] for z in order],mode='markers',name='No event',marker_color=COLORS[0],showlegend=j==1),row=1,col=j)
        fig.add_trace(go.Scatter(y=names,x=[r['zones'][z]['background']['served_percent'] for z in order],mode='markers',name=r['label'],marker_color=COLORS[j]),row=1,col=j)
        aware=records[j+2]
        fig.add_trace(go.Scatter(y=names,x=[aware['zones'][z]['background']['served_percent'] for z in order],mode='markers',name=aware['label'],marker=dict(color=COLORS[j+2],symbol='diamond')),row=1,col=j)
    fig.update_yaxes(autorange='reversed',tickmode='array',tickvals=names,tickfont=dict(size=14));fig.update_xaxes(range=[0,105],title_text='Background customers served (%)');fig_style(fig,1800);fig.update_layout(margin=dict(l=290,r=30,t=60,b=80));charts.append(('Background service across all 63 pickup zones',render_chart(fig)))
    fig=make_subplots(rows=2,cols=2,subplot_titles=['Warm-up','Scoring','Event and recovery window','Final drain'],vertical_spacing=.25)
    for j,period in enumerate(['warmup','scoring','event_and_recovery','drain']):
        for status,color in {'carrying':'#246bce','empty_driving':'#e09b37','boarding':'#46a18b','repositioning':'#8b50ad','idle':'#d6dfe9','other':'#888888'}.items():fig.add_trace(go.Bar(x=[r['label'] for r in records],y=[r['activity'].get(period,{}).get('time_percent',{}).get(status,0) for r in records],name=status.replace('_',' ').title(),marker_color=color,showlegend=j==0),row=j//2+1,col=j%2+1)
    fig.update_layout(barmode='stack');fig.update_yaxes(range=[0,100],title_text='Fleet time (%)');add('Fleet use around the shock',fig,800)
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Event destination mix: estimated direct travel duration','Mean pickup wait: event versus background customers'])
    for i,r in enumerate(records[1:],1):
        if not r['event_aware']:fig.add_trace(go.Histogram(x=r['event_direct_minutes'],xbins=dict(start=0,end=float(np.ceil(max(v for case in records[1:] for v in case['event_direct_minutes'])/5)*5+5),size=5),opacity=.65,name=r['label'],marker_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Bar(x=['Event','Background'],y=[r['event']['wait_mean_seconds']/60 if r['event']['wait_mean_seconds'] is not None else None,r['background']['wait_mean_seconds']/60],name=r['label'],marker_color=COLORS[i],showlegend=False),row=1,col=2)
    fig.update_xaxes(title_text='Direct trip minutes',row=1,col=1);fig.update_yaxes(title_text='Requests',row=1,col=1);fig.update_yaxes(title_text='Wait (minutes)',row=1,col=2);add('Destination mix and passenger experience',fig,500)
    fig=make_subplots(rows=1,cols=3,subplot_titles=['Scoring vehicle km','Scoring empty distance (%)','Real simulation minutes'])
    for j,values in enumerate([[r['activity']['scoring']['vehicle_km'] for r in records],[r['activity']['scoring']['empty_distance_percent'] for r in records],[r['runtime_seconds']['simulation']/60 for r in records]],1):fig.add_trace(go.Bar(x=[r['label'] for r in records],y=values,marker_color=COLORS,text=[f'{v:.1f}' for v in values],textposition='outside',showlegend=False),row=1,col=j)
    add('Driving cost and computation',fig,500)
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
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Event location stress tests</title><style>'+css+'</style><script>'+get_plotlyjs()+'</script></head><body><main><div class="eyebrow">AMS-560 / FLEET EVALUATION</div><h1>Event location stress tests</h1><p>Midtown Center versus Flatiron · Monday 2018-11-12 · 400 taxis · 10% sample</p><div class="intro"><strong>Same burst, two locations, unaware versus built-in event-aware XGBoost.</strong><p>Each event adds exactly 400 pickup requests at its zone representative node, with matched random request times from 18:00 to 18:20. This scales 4,000 full-size customers to 10%. Destinations follow the historical trip distribution for each origin zone. Unaware forecasts receive no event information. Aware runs receive location, start time and full-scale attendance 4,000 from the beginning of the simulation. The saved built-in hourly uplift is used unchanged at event scale 0.10; it does not use the 20-minute duration or know the 400 generated requests. Saved median XGBoost scale 0.10, greedy decisions every 15 minutes with a 60-minute horizon, one passenger seat, 480-second maximum wait. Warm-up 00:00–08:00; scoring 08:00–24:00.</p><p class="note">Conditional-Poisson timing: exactly 400 requests with uniform random arrival times, averaging 20/minute. The fixed total does not fluctuate as an unconditional Poisson count would. The old dashboards and nine completed baselines are preserved separately.</p><nav><a href="#awareness">Effect of event information</a><a href="#events">Event customers</a><a href="#background">Background spillover</a><a href="#chart2">Burst timing</a><a href="#chart3">Forecast surprise</a><a href="#methods">Methods and downloads</a></nav></div>'
    start_label=f'{EVENT_START//3600:02d}:{EVENT_START%3600//60:02d}';end_label=f'{EVENT_END//3600:02d}:{EVENT_END%3600//60:02d}'
    page=page.replace('exactly 400 pickup requests',f'exactly {ADDED_COUNT} pickup requests').replace('from 18:00 to 18:20',f'from {start_label} to {end_label}').replace('exactly 400 requests',f'exactly {ADDED_COUNT} requests').replace('averaging 20/minute',f'averaging {ADDED_COUNT/((EVENT_END-EVENT_START)/60):g}/minute')
    page+='<div class="cards">'+''.join(f'<div class="card" style="border-color:{COLORS[i]}">{r["label"]}<strong>{r["event"]["served"]} / {ADDED_COUNT} event customers</strong>{r["event"]["served_percent"]:.2f}% served · {r["background"]["served_percent"]:.2f}% background served</div>' for i,r in enumerate(records[1:],1))+'</div>'
    page+='<section id="events"><h2>Event customers only</h2>'+table('event',False)+'</section><section id="background"><h2>Matched background customers</h2>'+table('background')+'<h3>Changes in which background customers get served</h3><table><thead><tr><th>Case</th><th>Reference-served customers lost</th><th>Reference-unserved customers gained</th><th>Net served change</th></tr></thead><tbody>'+spill+'</tbody></table></section><section><h2>Overall scored requests</h2>'+table('overall')+'<p class="note">No-event reference: 19,043 requests. Each event case: 19,443. Event and matched-background cohorts are separated above to avoid hiding burst failures in overall percentages. Wait metrics include completed customers only.</p></section>'
    paired_rows=[]
    forecast_rows=[]
    for i,aware in enumerate(records[3:],1):
        unaware=records[i]
        paired_rows.append(f"<tr><td>{aware['event_location']['zone_name']}</td><td>{unaware['event']['served']}</td><td>{aware['event']['served']}</td><td>{aware['event']['served']-unaware['event']['served']:+d}</td><td>{aware['event']['served_percent']-unaware['event']['served_percent']:+.2f} pp</td><td>{aware['background']['served']-unaware['background']['served']:+d}</td></tr>")
        f=next(v for v in forecast_checks if v['scenario']==aware['key'] and v['hour']==EVENT_START//3600)
        forecast_rows.append(f"<tr><td>{f['location']}</td><td>{f['actual_requests']}</td><td>{f['unaware_forecast_requests']:.3f}</td><td>{f['forecast_requests']:.3f}</td><td>+{f['event_uplift_requests']:.3f}</td></tr>")
    page+='<section id="awareness"><h2>What changes with built-in event information?</h2><table><thead><tr><th>Location</th><th>Event served: unaware</th><th>Event served: aware</th><th>Additional event customers served</th><th>Event service change</th><th>Background served change</th></tr></thead><tbody>'+''.join(paired_rows)+'</tbody></table><p class="note">Paired comparisons reuse the exact same request file, initial state and seed. Only the scheduled event input and its explicit 0.10 scale differ. Changes are one-run outcomes, without an uncertainty estimate.</p><h3>Venue forecast during the event hour</h3><table><thead><tr><th>Location</th><th>Actual total requests</th><th>Unaware forecast</th><th>Aware forecast</th><th>Learned event uplift</th></tr></thead><tbody>'+''.join(forecast_rows)+'</tbody></table><p class="note">Counts cover the entire event clock hour. The actual column includes background demand plus the 400 injected requests. The built-in model predicts a learned event response rather than assuming every attendee requests a taxi. It spreads forecasts uniformly within each hour. Daily service equals total served divided by total demand, not the unweighted average of hourly percentages.</p></section>'
    page+=sections
    page+='''<section id="methods"><h2>Methods and limits</h2><ul><li>Background rows and within-step order are preserved exactly. Event rows are appended; background requests precede event requests in shared 30-second steps. Unaware completed background trips before 18:00 match the reference within 0.03 seconds. Aware runs match before 16:00; advance repositioning may change trips before the burst.</li><li>Event arrival times and destination random quantiles are paired across cases. Destination pools are empirical base-file trips starting in each event zone. Differences therefore reflect event origin plus its historical destination mix, rather than a pure origin-only experiment. Direct-duration histograms expose this difference.</li><li>Pickup positions are venue representative nodes. Event destinations may be within the same zone, but the identical origin node is excluded. Every case contains exactly 400 valid added requests.</li><li>Scored cohorts use request times [08:00,24:00); eventual completions during final drain are included. Rejection is unmet demand, not voluntary abandonment. The reference is reused, not rerun.</li><li>Normal XGBoost forecasts are unchanged. Aware cases add the saved learned event uplift using attendance 4,000 at the respective location, scaled to 0.10. No exact future requests are disclosed. The model uses hourly event timing, not duration; its event-hour increase is approximately 0.901 sampled requests for the whole hour. Venue minute forecasts divide hourly predictions by 60, matching the adapter integration.</li><li>Fleet idle time is reconstructed from gaps in active legs; it does not establish dispatch eligibility. Distances crossing period boundaries are allocated in proportion to elapsed leg time. Empty distance includes repositioning, also exported separately.</li><li>One day, one seed and one pair of events do not establish uncertainty or generalization. Saved model training dates are unverified. Predictions beyond midnight and the known forecast/controller reserve-target interaction remain limitations.</li><li>Configurable inputs are saved in events/event_config.json. Regeneration uses a distinct output folder/tag and never silently overwrites prior data.</li></ul><h2>Downloads</h2><p><a href="forecast_event_comparison.csv">Venue forecast comparison CSV</a> · <a href="forecast_zone_hourly.csv">All-zone hourly forecast CSV</a> · <a href="../preserved_unannounced_2026-12-08/dashboard/index.html">Archived unaware dashboard</a> · <a href="summary.csv">Cohort summary CSV</a> · <a href="hourly.csv">Hourly CSV</a> · <a href="zones.csv">Zone CSV</a> · <a href="activity.csv">Activity CSV</a> · <a href="event_arrivals.csv">Event arrival CSV</a> · <a href="metrics.json">Complete JSON</a></p></section></main></body></html>'''
    page=page.replace('19,443',f'{19043+ADDED_COUNT:,}').replace('400 new event customers',f'{ADDED_COUNT} new event customers').replace('exactly 400 valid added requests',f'exactly {ADDED_COUNT} valid added requests')
    (OUT/'index.html').write_text(page)
    for r in records[3:]:
        summary={k:v for k,v in r.items() if k not in ['hourly','zones','event_wait_points','event_by_minute','event_direct_minutes','forecast_hourly']}
        (STUDY/'results'/r['scenario']/'event_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({r['key']:{k:r[k] for k in ['overall','background','event']} for r in records},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=STUDY/'events/demand_manifest.json')
    args=parser.parse_args();main(args.manifest)
