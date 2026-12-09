"""Analyze the matched 10% / 400-taxi baseline and Gaussian greedy runs."""
from pathlib import Path
import csv
import html
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs

from build_dashboard import cohort_metrics, activity, render_chart, fig_style
from hourly_diagnostics import idle_zone_hours

STUDY=Path(__file__).resolve().parent
DATA=STUDY.parents[2]/'FleetPy/data'
OUT=STUDY/'dashboard_repositioning'
START,END,FLEET=28800,86400,400
POLICIES=['baseline','greedy_gaussian','greedy_xgboost','greedy_xgboost_x2']
LABELS=['No repositioning','Greedy + Gaussian','Greedy + XGBoost','Greedy + XGBoost ×2']
COLORS=['#246bce','#21876b','#8b50ad','#d56825']
FORECAST_KINDS=['gaussian','xgboost','xgboost_x2']
FORECAST_LABELS={'gaussian':'Gaussian','xgboost':'XGBoost','xgboost_x2':'XGBoost ×2'}
SAMPLE='2018-11-12_sample_10_1.csv'


def period_activity(legs,moves,a,b):
    result=activity(legs,FLEET,a,b)
    duration=(legs.end_time-legs.start_time).to_numpy()
    overlap=np.maximum(0,np.minimum(legs.end_time,b)-np.maximum(legs.start_time,a))
    fraction=np.divide(overlap,duration,out=np.zeros(len(legs)),where=duration>0)
    repo=legs.status.eq('reposition')
    seconds=float(overlap[repo].sum())
    result['time_seconds']['other']-=seconds
    result['time_seconds']['repositioning']=seconds
    result['time_percent']={k:100*v/(FLEET*(b-a)) for k,v in result['time_seconds'].items()}
    result['reposition_km']=float((legs.loc[repo,'driven_distance']*fraction[repo]).sum()/1000)
    result['reposition_dispatches']=int(((moves.sim_time>=a)&(moves.sim_time<b)).sum()) if len(moves) else 0
    return result


def summarize(policy,source,node_zone,zones):
    run=STUDY/'results'/f'monday_sample10_fleet400_{policy}_seed0'
    c=json.loads((run/'00_config.json').read_text())['scenario_parameters']
    log=(run/'00_simulation.log').read_text()
    assert f"Scenario {c['scenario_name']} finished:" in log
    assert c['op_fleet_composition']=={'single_user_vehtype':FLEET} and c['start_time']==0 and c['end_time']==END
    if policy=='baseline':assert not c.get('op_repo_method') and not c.get('op_fc_type')
    else:
        assert c['op_repo_method']=='GreedyZoneRepositioning'
        assert c['op_repo_horizons']==[0,3600] and c['op_repo_timestep']==900
        assert c['op_repo_lock'] is False and c['op_weight_on_fc']==1 and c['op_forecast_seed']==0
        if policy=='greedy_gaussian':
            assert c['op_fc_type']=='GaussianNoiseForecast' and c['op_forecast_scale']==1
            assert c['op_forecast_noise_mean']==0 and c['op_forecast_noise_std']==.2 and c['op_forecast_noise_mode']=='relative'
        else:
            assert c['op_fc_type']=='XGBoostDemandForecast' and c['op_forecast_scale']==(.2 if policy=='greedy_xgboost_x2' else .1)
            assert c['op_forecast_quantile']=='median' and c['op_forecast_start_date']=='2018-11-12'
            assert c['op_forecast_dest_smoothing']==1 and not c.get('op_forecast_events_path')
    all_users=pd.read_csv(run/'1_user-stats.csv')
    users=all_users[(all_users.rq_time>=START)&(all_users.rq_time<END)].copy()
    assert len(users)==len(source) and set(users.request_id)==set(source.request_id)
    users['zone']=users.start.str.split(';').str[0].astype(int).map(node_zone)
    types=pd.read_csv(run/'2_vehicle_types.csv')
    assert len(types)==400 and types.vehicle_type.eq('single_user_vehtype').all()
    initial=pd.read_csv(STUDY/'initialization/fleet400_uniform_zones_seed0/zone_allocations.csv')
    assert len(initial)==63 and initial.vehicles.sum()==400 and initial.vehicles.max()-initial.vehicles.min()==1
    legs=pd.read_csv(run/'2-0_op-stats.csv')
    assert legs.loc[legs.driven_distance>0,'occupancy'].max()<=1
    move_path=run/'4-0_greedy_moves.csv'
    moves=pd.read_csv(move_path) if move_path.exists() else pd.DataFrame(columns=['sim_time','vehicle_id'])
    result=cohort_metrics(users)
    assert result['served']+result['rejected']+result['other_unfinished']==result['demand']
    result.update(policy=policy,label=LABELS[POLICIES.index(policy)],fleet=FLEET,scenario=c['scenario_name'])
    result['hourly']=[dict(hour=h,**cohort_metrics(users[(users.rq_time>=h*3600)&(users.rq_time<(h+1)*3600)])) for h in range(8,24)]
    result['zones']=[dict(zone_id=z,zone_name=zones[z]['zone_name'],tlc_location_id=int(zones[z]['taxi_zone']),**cohort_metrics(users[users.zone==z])) for z in sorted(zones)]
    finish=max(END,float(legs.end_time.max()))
    result['activity']={name:period_activity(legs,moves,a,b) for name,a,b in [('warmup',0,START),('scoring',START,END),('drain',END,finish)] if b>a}
    result['hourly_activity']=[dict(hour=h,**period_activity(legs,moves,h*3600,(h+1)*3600)) for h in range(8,24)]
    result['trips_per_vehicle_hour']=result['served']/(FLEET*16)
    result['runtime_seconds']={k:int(h)*3600+int(m)*60+int(s) for k,h,m,s in re.findall(r'(initialization|simulation|evaluation)\s*:\s*(\d+):(\d+):(\d+)',log)}
    result['wait_samples_seconds']=(users.loc[users.dropoff_time.notna(),'pickup_time']-users.loc[users.dropoff_time.notna(),'rq_time']).tolist()
    result['idle_by_zone_hour']=idle_zone_hours(STUDY,FLEET,node_zone,zones,run_path=run)
    for h in result['hourly_activity']:
        assert abs(sum(x['idle_vehicle_hours'] for x in result['idle_by_zone_hour'] if x['hour']==h['hour'])*3600-h['time_seconds']['idle'])<2
    rejected=users.loc[users.offers.fillna('').str.contains('rejection_reason',regex=False),'offers']
    result['rejection_reasons']={str(k):int(v) for k,v in rejected.str.extract(r'rejection_reason:([^;|]+)',expand=False).value_counts().to_dict().items()}
    result['moved_vehicles_whole_day']=int(moves.vehicle_id.nunique()) if len(moves) else 0
    result['reposition_dispatches_whole_day']=len(moves)
    if policy=='baseline':assert not legs.status.eq('reposition').any() and len(moves)==0
    return result,c


def forecast_metrics(source,kind='gaussian'):
    if kind=='gaussian':
        log=pd.read_csv(STUDY/'results/monday_sample10_fleet400_greedy_gaussian_seed0/gaussian_forecast.csv')
        f=log[(log.as_of==log.t0)&(log.t1-log.t0==3600)&(log.t0%3600==0)&(log.t0>=START)&(log.t0<END)].copy()
        f['hour']=(f.t0//3600).astype(int)
        interpretation='Oracle-based actual future loaded demand plus relative Gaussian noise per OD cell, clipped nonnegative; scale 1, mean 0, std 0.2, seed 0.'
        rule='Use only the 60-minute forecast issued exactly at each hour start; do not sum overlapping intervening predictions.'
    else:
        log=pd.read_csv(STUDY/'results'/f'monday_sample10_fleet400_greedy_{kind}_seed0'/'xgboost_forecast.csv')
        seconds=(pd.to_datetime(log.hour_start)-pd.Timestamp('2018-11-12')).dt.total_seconds()
        log['t0']=seconds;log['t1']=seconds+3600
        f=log[(log.t0>=START)&(log.t0<END)].copy()
        assert f.output_scale.eq(.2 if kind=='xgboost_x2' else .1).all() and f['quantile'].eq('median').all()
        assert (f.as_of<=f.t0).all(), 'Forecast was unavailable at hour start'
        f['hour']=(f.t0//3600).astype(int)
        f['departures']=f.pickups_per_hour*f.output_scale
        zdir=DATA/'zones/Manhattan_Taxi_Zones_repositioning/Manhattan_2019_corrected/node_zone_info.csv'
        mapping=pd.read_csv(zdir).set_index('node_index').zone_id
        truth=source.assign(hour=source.rq_time//3600,zone_id=source.start.map(mapping)).groupby(['hour','zone_id']).size()
        f['actual_departures']=[int(truth.get((int(h),int(z)),0)) for h,z in zip(f.hour,f.zone_id)]
        f=f[['as_of','t0','t1','zone_id','hour','actual_departures','departures','quantile','output_scale']].copy()
        interpretation=f'Saved median XGBoost pickup model, calendar features, output scale {0.2 if kind=="xgboost_x2" else 0.1}; demand remains a 10% sample; no event table. Training dates absent; held-out status unverified.'
        rule='Use each cached calendar-hour forecast once, multiplied by output_scale. It may first be cached before the hour starts; never sum overlapping horizon queries.'
    assert len(f)==63*16 and not f.duplicated(['t0','zone_id']).any()
    hourly=f.groupby('hour')[['actual_departures','departures']].sum().reset_index()
    actual=source.groupby(source.rq_time//3600).size()
    assert set(hourly.hour)==set(range(8,24))
    for row in hourly.itertuples():assert row.actual_departures==actual.get(row.hour,0)
    f['absolute_error']=(f.departures-f.actual_departures).abs()
    hourly['error']=hourly.departures-hourly.actual_departures
    total=float(hourly.actual_departures.sum())
    return dict(model=kind,hourly=hourly.to_dict('records'),zone_hourly=f.to_dict('records'),
                hourly_shape_correlation=float(np.corrcoef(hourly.actual_departures,hourly.departures)[0,1]),
                total_forecast=float(hourly.departures.sum()),total_actual=total,signed_bias_percent=100*float(hourly.error.sum())/total,
                total_hourly_mae=float(hourly.error.abs().mean()),total_hourly_wape_percent=100*float(hourly.error.abs().sum())/total,
                zone_hourly_mae=float(f.absolute_error.mean()),zone_hourly_wape_percent=100*float(f.absolute_error.sum())/total,
                issue_rule=rule,interpretation=interpretation)


def main():
    OUT.mkdir(exist_ok=True)
    zdir=DATA/'zones/Manhattan_Taxi_Zones_repositioning'
    zones={int(r['zone_id']):r for r in csv.DictReader((zdir/'general_information.csv').open())}
    node_zone={int(r['node_index']):int(r['zone_id']) for r in csv.DictReader((zdir/'Manhattan_2019_corrected/node_zone_info.csv').open())}
    source=pd.read_csv(DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'/SAMPLE)
    raw=source[(source.rq_time>=START)&(source.rq_time<END)]
    source=raw[raw.start!=raw.end]
    runs=[];configs=[]
    for policy in POLICIES:
        r,c=summarize(policy,source,node_zone,zones);runs.append(r);configs.append(c)
    allowed={'scenario_name','op_repo_method','op_repo_timestep','op_repo_horizons','op_repo_lock','op_fc_type','op_temporal_resolution','op_weight_on_fc','op_forecast_scale','op_forecast_seed','op_forecast_noise_mean','op_forecast_noise_std','op_forecast_noise_mode','op_forecast_model_path','op_forecast_quantile','op_forecast_start_date','op_forecast_dest_smoothing'}
    for c in configs[1:]:
        assert all(configs[0].get(k)==c.get(k) for k in set(configs[0])|set(c) if k not in allowed)
    forecasts={kind:forecast_metrics(source,kind) for kind in FORECAST_KINDS}
    original=pd.DataFrame(forecasts['xgboost']['zone_hourly']).sort_values(['t0','zone_id'])
    doubled=pd.DataFrame(forecasts['xgboost_x2']['zone_hourly']).sort_values(['t0','zone_id'])
    assert np.allclose(doubled.departures.to_numpy(),2*original.departures.to_numpy(),rtol=1e-10,atol=1e-8), 'Forecast multiplier mismatch'
    forecast=forecasts['gaussian']
    payload=dict(date='2018-11-12',sample=SAMPLE,demand_fraction=.1,fleet=400,source_requests_scored=len(raw),excluded_same_node=len(raw)-len(source),scoring='08:00–24:00',warmup='00:00–08:00',runs=runs,forecast=forecast,forecasts=forecasts)
    (OUT/'metrics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    for key in ['hourly','zones','idle_by_zone_hour']:
        pd.DataFrame([dict(policy=r['policy'],**x) for r in runs for x in r[key]]).to_csv(OUT/f'{key}.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if isinstance(v,(int,float,str)) or v is None} for r in runs]).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame([dict(model=kind,**row) for kind,f in forecasts.items() for row in f['hourly']]).to_csv(OUT/'forecast_hourly.csv',index=False)
    pd.DataFrame([dict(model=kind,**row) for kind,f in forecasts.items() for row in f['zone_hourly']]).to_csv(OUT/'forecast_zone_hourly.csv',index=False)
    activity_rows=[]
    for r in runs:
        for period,a in r['activity'].items():activity_rows.append(dict(policy=r['policy'],period=period,vehicle_km=a['vehicle_km'],empty_km=a['empty_km'],empty_distance_percent=a['empty_distance_percent'],reposition_km=a['reposition_km'],reposition_dispatches=a['reposition_dispatches'],**{k+'_percent':v for k,v in a['time_percent'].items()}))
    pd.DataFrame(activity_rows).to_csv(OUT/'activity.csv',index=False)
    charts=[]
    def add(title,fig,height=450):charts.append((title,render_chart(fig_style(fig,height))))
    hours=list(range(8,24))
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.15,subplot_titles=['Request demand and completed customers','Service rate by request hour'])
    fig.add_trace(go.Bar(x=hours,y=[x['demand'] for x in runs[0]['hourly']],name='Demand',marker_color='#d6dfe9'),row=1,col=1)
    for i,r in enumerate(runs):
        fig.add_trace(go.Bar(x=hours,y=[x['served'] for x in r['hourly']],name=r['label'],marker_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Scatter(x=hours,y=[x['served_percent'] for x in r['hourly']],mode='lines+markers',name=r['label'],line_color=COLORS[i],showlegend=False),row=2,col=1)
    fig.update_yaxes(title_text='Requests',row=1,col=1);fig.update_yaxes(title_text='Served (%)',range=[0,100],row=2,col=1)
    fig.update_xaxes(tickvals=hours,ticktext=[f'{h:02d}:00' for h in hours]);add('Hourly demand and service',fig,650)
    fh=pd.DataFrame(forecast['hourly']);fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.17,subplot_titles=['Actual and forecast pickups · unique calendar-hour predictions','Forecast minus actual · request counts'])
    fig.add_trace(go.Bar(x=fh.hour,y=fh.actual_departures,name='Actual demand',marker_color='#d6dfe9'),row=1,col=1)
    for kind,color in [('gaussian','#21876b'),('xgboost','#8b50ad'),('xgboost_x2','#d56825')]:
        fmodel=pd.DataFrame(forecasts[kind]['hourly'])
        fig.add_trace(go.Scatter(x=fmodel.hour,y=fmodel.departures,name=FORECAST_LABELS[kind]+' forecast',mode='lines+markers',line_color=color),row=1,col=1)
        fig.add_trace(go.Bar(x=fmodel.hour,y=fmodel.error,name=FORECAST_LABELS[kind]+' error',marker_color=color,showlegend=False),row=2,col=1)
    fig.update_xaxes(tickvals=hours,ticktext=[f'{h:02d}:00' for h in hours]);fig.update_yaxes(title_text='Requests',row=1,col=1);add('Actual versus forecast demand by hour',fig,650)
    order=sorted(range(63),key=lambda z:-runs[0]['zones'][z]['demand']);names=[f"{zones[z]['zone_name']} [{zones[z]['taxi_zone']}]" for z in order]
    fig=make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.06,subplot_titles=['Pickup demand and completed customers','Service rate by pickup zone'])
    fig.add_trace(go.Bar(y=names,x=[runs[0]['zones'][z]['demand'] for z in order],orientation='h',name='Demand',marker_color='#d6dfe9'),row=1,col=1)
    for i,r in enumerate(runs):
        for col,key in [(1,'served'),(2,'served_percent')]:fig.add_trace(go.Scatter(y=names,x=[r['zones'][z][key] for z in order],mode='markers',name=r['label'],marker=dict(color=COLORS[i],size=6),showlegend=col==1),row=1,col=col)
    fig.update_yaxes(autorange='reversed',tickvals=names,tickmode='array',tickfont=dict(size=14));fig_style(fig,1800);fig.update_layout(margin=dict(l=310,r=30,t=50,b=80));charts.append(('Service across all 63 zones',render_chart(fig)))
    fig=make_subplots(rows=1,cols=3,subplot_titles=['Warm-up','Scoring','Final drain'])
    colors={'carrying':'#246bce','empty_driving':'#e09b37','boarding':'#46a18b','repositioning':'#8b50ad','idle':'#d6dfe9','other':'#888888'}
    for j,period in enumerate(['warmup','scoring','drain'],1):
        for status,color in colors.items():fig.add_trace(go.Bar(x=LABELS,y=[r['activity'].get(period,{}).get('time_percent',{}).get(status,0) for r in runs],name=status.replace('_',' ').title(),marker_color=color,showlegend=j==1),row=1,col=j)
        fig.update_yaxes(range=[0,100],row=1,col=j)
    fig.update_layout(barmode='stack');add('Fleet time, including repositioning',fig,500)
    fig=make_subplots(rows=1,cols=3,subplot_titles=['Empty distance (%) · includes repositioning','Scored-period repositioning distance (km)','Completed requests per vehicle-hour'])
    for j,values in enumerate([[r['activity']['scoring']['empty_distance_percent'] for r in runs],[r['activity']['scoring']['reposition_km'] for r in runs],[r['trips_per_vehicle_hour'] for r in runs]],1):fig.add_trace(go.Bar(x=LABELS,y=values,marker_color=COLORS,text=[f'{v:.2f}' for v in values],textposition='outside',showlegend=False),row=1,col=j)
    add('Distance efficiency and productivity',fig,500)
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Pickup-wait cumulative distribution · served customers','Mean onboard time and direct route time · served cohort'])
    for i,r in enumerate(runs):
        w=np.sort(r['wait_samples_seconds'])/60
        fig.add_trace(go.Scatter(x=w,y=np.arange(1,len(w)+1)/len(w)*100,name=r['label'],line_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Bar(x=['Direct route','Onboard'],y=[r['direct_mean_seconds_served']/60,r['ride_mean_seconds']/60],marker_color=COLORS[i],name=r['label'],showlegend=False),row=1,col=2)
    fig.update_xaxes(title_text='Minutes',row=1,col=1);fig.update_yaxes(title_text='Percent',row=1,col=1);fig.update_yaxes(title_text='Minutes',row=1,col=2);add('Passenger experience',fig,500)
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Service rate and idle fleet time','Real runtime by phase'])
    for i,r in enumerate(runs):
        fig.add_trace(go.Scatter(x=hours,y=[x['served_percent'] for x in r['hourly']],name=r['label']+' served',line_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Scatter(x=hours,y=[x['time_percent']['idle'] for x in r['hourly_activity']],name=r['label']+' idle',line=dict(color=COLORS[i],dash='dash')),row=1,col=1)
    for phase,color in zip(['initialization','simulation','evaluation'],['#d6dfe9','#246bce','#21876b']):fig.add_trace(go.Bar(x=LABELS,y=[r['runtime_seconds'].get(phase,0)/60 for r in runs],name=phase.title(),marker_color=color),row=1,col=2)
    fig.update_layout(barmode='stack');fig.update_yaxes(title_text='Percent',range=[0,100],row=1,col=1);fig.update_yaxes(title_text='Real minutes',row=1,col=2);add('Hourly decline and computational cost',fig,500)
    idle_frames=[pd.DataFrame(r['idle_by_zone_hour']).pivot(index='zone_id',columns='hour',values='idle_fleet_time_percent') for r in runs]
    top_idle=(sum(frame.sum(axis=1) for frame in idle_frames)).nlargest(20).index
    idle_names=[zones[z]['zone_name'] for z in top_idle]
    fig=make_subplots(rows=(len(runs)+1)//2,cols=2,shared_yaxes=True,shared_xaxes=True,horizontal_spacing=.07,vertical_spacing=.12,subplot_titles=LABELS)
    for i,frame in enumerate(idle_frames):fig.add_trace(go.Heatmap(x=hours,y=idle_names,z=frame.loc[top_idle].to_numpy(),coloraxis='coloraxis',hovertemplate='%{y}<br>Hour %{x}:00<br>%{z:.2f}% of fleet-hour idle here<extra></extra>'),row=i//2+1,col=i%2+1)
    fig.update_layout(coloraxis=dict(colorscale='Blues',cmin=0,colorbar=dict(title='Idle fleet %')))
    fig.update_yaxes(autorange='reversed',tickmode='array',tickvals=idle_names)
    fig.update_xaxes(tickvals=list(range(8,24,2)),ticktext=[f'{h:02d}:00' for h in range(8,24,2)])
    fig_style(fig,1300);fig.update_layout(margin=dict(l=280,r=100,t=60,b=80));charts.append(('Where idle vehicle time accumulates · same zones and color scale',render_chart(fig)))
    sections=''.join(f'<section id="chart{i}"><h2>{html.escape(title)}</h2>{chart}</section>' for i,(title,chart) in enumerate(charts))
    rows=[('Eligible demand','demand','count'),('Completed customers','served','count'),('Served','served_percent','pct'),('Rejected','rejected','count'),('Rejected','rejection_percent','pct'),('Unfinished after drain','other_unfinished','count'),('Mean wait','wait_mean_seconds','min'),('Median wait','wait_median_seconds','min'),('95th-percentile wait','wait_p95_seconds','min'),('Served customers waiting over 5 minutes','wait_over_300_percent','pct'),('Mean onboard time','ride_mean_seconds','min'),('Mean onboard/direct time ratio','mean_onboard_direct_ratio','num'),('Accepted but unfinished at midnight','unfinished_at_midnight','count'),('Completed during drain','completions_after_midnight','count'),('Trips per vehicle-hour','trips_per_vehicle_hour','num'),('Repositioning dispatches · whole simulation','reposition_dispatches_whole_day','count'),('Vehicles receiving repositioning dispatches · whole simulation','moved_vehicles_whole_day','count')]
    def fmt(v,kind):
        if v is None:return '—'
        if kind=='count':return f'{int(v):,}'
        return f'{v/60:.2f} min' if kind=='min' else f'{v:.2f}'+('%' if kind=='pct' else '')
    table=''.join('<tr><th>'+label+'</th>'+''.join('<td>'+fmt(r[key],kind)+'</td>' for r in runs)+'</tr>' for label,key,kind in rows)
    reasons=''.join(f"<tr><td>{r['label']}</td><td>{html.escape(reason)}</td><td>{count:,}</td></tr>" for r in runs for reason,count in r['rejection_reasons'].items())
    css='''*{box-sizing:border-box}body{margin:0;background:#edf2f7;color:#182c42;font:16px/1.55 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:36px 24px}h1{font-size:36px;margin:8px 0}h2{font-size:23px}section,.intro{background:white;border:1px solid #dce4ee;border-radius:14px;padding:24px;margin:22px 0;overflow-x:auto}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}.card{padding:20px;background:white;border-left:5px solid #246bce;border-radius:10px}.card strong{font-size:30px;display:block}table{border-collapse:collapse;min-width:650px;width:100%}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce4ee}thead{background:#edf2f7}tbody th{font-weight:500}.note{color:#4e6177;font-size:14px}a{color:#1557a8}nav{display:flex;flex-wrap:wrap;gap:16px}.eyebrow{font-size:14px;font-weight:700;color:#246bce;letter-spacing:.08em}@media(max-width:700px){main{padding:16px}section,.intro{padding:14px}h1{font-size:28px}}'''
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Baseline versus repositioning · Monday</title><style>'+css+'</style><script>'+get_plotlyjs()+'</script></head><body><main><div class="eyebrow">AMS-560 / FLEET EVALUATION</div><h1>Baseline versus repositioning</h1><p>Monday, November 12, 2018 · Existing 10% sample · 400 single-seat taxis</p><div class="intro"><strong>Matched demand, fleet and service constraints.</strong><p>Warm-up: 00:00–08:00. Scoring: 08:00–24:00. Maximum pickup wait: 480 seconds. Monday mean traffic. Identical zone-balanced initial state and simulation seed 0. Greedy repositioning runs every 15 minutes with a 60-minute forecast/movement horizon; commitments remain unlocked. Policies operate during warm-up as well as scoring.</p><p><strong>Oracle-based forecast benchmark:</strong> actual future loaded demand plus relative Gaussian noise per directed OD cell, clipped at zero. Noise mean 0, standard deviation 0.2, forecast seed 0, output scale 1. The baseline has no forecast or repositioning. The added XGBoost treatment uses the saved median model, scale 0.10, date 2018-11-12, destination smoothing 1, and no event table; its destinations are learned from requests observed so far. XGBoost ×2 uses output scale 0.20 = sampling scale 0.10 × calibration multiplier 2; the request file, 400-taxi fleet and all other settings are unchanged.</p><nav><a href="#summary">Results</a><a href="#chart0">Hourly service</a><a href="#chart1">Actual versus forecast</a><a href="#chart2">Zones</a><a href="#chart3">Fleet use</a><a href="#chart7">Idle locations</a><a href="#methods">Definitions and downloads</a></nav></div>'
    page+='<div class="cards">'+''.join(f'<div class="card" style="border-color:{COLORS[i]}">{r["label"]}<strong>{r["served_percent"]:.2f}% served</strong>{r["served"]:,} / {r["demand"]:,} requests</div>' for i,r in enumerate(runs))+f'<div class="card">XGBoost ×2 gain versus baseline<strong>{runs[-1]["served_percent"]-runs[0]["served_percent"]:+.2f} pp</strong>{runs[-1]["served"]-runs[0]["served"]:+,} completed customers</div></div>'
    page+='<section id="summary"><h2>Request-cohort results</h2><table><thead><tr><th>Metric</th><th>No repositioning</th><th>Greedy + Gaussian</th><th>Greedy + XGBoost</th><th>Greedy + XGBoost ×2</th></tr></thead><tbody>'+table+'</tbody></table><p class="note">Wait and ride statistics describe completed customers only. All scored requests include their eventual completion after cutoff. Rejection is unmet demand, not measured voluntary abandonment.</p></section>'
    quality_rows=''.join(f"<tr><td>{FORECAST_LABELS[kind]}</td><td>{f['total_hourly_mae']:.2f}</td><td>{f['total_hourly_wape_percent']:.2f}%</td><td>{f['zone_hourly_mae']:.2f}</td><td>{f['zone_hourly_wape_percent']:.2f}%</td><td>{f['hourly_shape_correlation']:.3f}</td><td>{f['signed_bias_percent']:+.2f}%</td></tr>" for kind,f in forecasts.items())
    page+='<section><h2>Forecast quality</h2><table><thead><tr><th>Model</th><th>Hourly-total MAE</th><th>Hourly-total WAPE</th><th>Zone-hour MAE</th><th>Zone-hour WAPE</th><th>Hourly shape r</th><th>Signed bias</th></tr></thead><tbody>'+quality_rows+'</tbody></table><p class="note">Use each calendar-hour prediction once: Gaussian uses the forecast issued on the hour; XGBoost logs its cached hourly prediction before or at the hour start, which is scaled by 0.10 in the original run and 0.20 in the doubled run. WAPE = sum of absolute forecast errors / total actual demand × 100. Shape r is Pearson correlation; positive uniform scaling preserves it. Signed bias measures net over/underprediction. Do not sum overlapping horizons. Actual demand includes rejected customers. Gaussian is oracle-based; XGBoost training dates are absent from checkpoint metadata, so this is not a verified held-out comparison. The models also differ in destination forecasts (Gaussian noisy future OD versus XGBoost observed historical OD shares), although this greedy controller targets pickup shortages.</p></section>'
    page+=sections+'<section><h2>Rejection reasons</h2><table><thead><tr><th>Policy</th><th>Recorded reason</th><th>Requests</th></tr></thead><tbody>'+reasons+'</tbody></table></section>'
    page+='''<section id="methods"><h2>Definitions and limits</h2><ul><li>All runs use the same scored request IDs. Only repositioning and associated forecasting settings differ. Scaling fleet and demand preserves their ratio, not exact service outcomes versus previous sampling levels.</li><li>Completions are attributed to request arrival hour and include final drain. Vehicle activity is split into warm-up, scoring and drain. Idle time is reconstructed from gaps in active legs; it does not prove dispatch eligibility.</li><li>Leg durations are clipped exactly to each period. Distance on legs crossing boundaries is allocated proportionally by elapsed leg time. Empty distance includes pickup travel and repositioning; repositioning distance is also shown separately.</li><li>Dispatch counts are instructions issued, not necessarily completed moves. Unlocked repositioning may be interrupted by passenger bookings. No simultaneous passenger travel is permitted; stationary boarding turnover may briefly record two request IDs.</li><li>Trips per vehicle-hour uses completed scored-cohort requests divided by 400 × 16 hours. Onboard/direct comparisons describe different served cohorts; boarding conventions affect the ratio.</li><li>The Gaussian model accesses actual future loaded demand and is an oracle-based error experiment, not a deployable predictor. It has 20% relative noise per OD cell, not necessarily 20% error in aggregate hourly totals. Forecast scale stays 1 because the oracle already sees the 10% sampled stream.</li><li>Near the midnight cutoff, XGBoost can forecast hours beyond the loaded request day, while the Gaussian oracle has no loaded future demand beyond midnight. Late repositioning decisions may therefore reflect this boundary difference; the hourly error chart itself scores only 08:00–24:00.</li><li>This is one day and one seed. XGBoost training dates were not recorded, so held-out status of this day is unverified. A policy improvement or regression is not a statistical uncertainty estimate. The broad no-vehicle rejection label cannot isolate every cause.</li></ul><h2>Download data</h2><p><a href="summary.csv">Summary CSV</a> · <a href="hourly.csv">Hourly CSV</a> · <a href="zones.csv">Zones CSV</a> · <a href="activity.csv">Activity CSV</a> · <a href="forecast_hourly.csv">Hourly forecasts CSV</a> · <a href="forecast_zone_hourly.csv">Zone/hour forecasts CSV</a> · <a href="idle_by_zone_hour.csv">Idle locations CSV</a> · <a href="metrics.json">Complete JSON</a></p></section></main></body></html>'''
    (OUT/'index.html').write_text(page)
    for r in runs:
        compact={k:v for k,v in r.items() if k not in ['hourly','zones','hourly_activity','idle_by_zone_hour','wait_samples_seconds']}
        (STUDY/'results'/r['scenario']/'comparison_summary.json').write_text(json.dumps(compact,indent=2,allow_nan=False)+'\n')
    print(json.dumps({r['policy']:{k:r[k] for k in ['demand','served','served_percent','rejected','wait_mean_seconds','wait_p95_seconds','runtime_seconds','reposition_dispatches_whole_day']} for r in runs},indent=2))


if __name__=='__main__':main()
