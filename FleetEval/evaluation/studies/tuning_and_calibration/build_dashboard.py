"""Build the local calibration dashboard and tidy metric exports from saved runs.

Does not launch or alter simulations. Run with the fleetpy Python environment.
"""
from pathlib import Path
import csv
import html
import json
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from hourly_diagnostics import idle_zone_hours

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parents[2] / 'FleetPy/data'
OUT = STUDY / 'dashboard'
START, END = 28800, 86400
COLORS = ['#246bce', '#d56825', '#21876b', '#8b50ad']
FLEETS = [20, 200, 500, 1000]
SAMPLE_FILE = '2018-11-12_sample_25_calibration_seed1.csv'


def safe_mean(series):
    return float(series.mean()) if len(series) else None


def cohort_metrics(users):
    done = users[users.dropoff_time.notna()]
    rejected = users.offers.fillna('').str.contains('rejection_reason', regex=False) & users.operator_id.isna()
    wait = done.pickup_time - done.rq_time
    ride = done.dropoff_time - done.pickup_time
    direct = done.direct_route_travel_time
    ratio = ride[direct > 0] / direct[direct > 0]
    return dict(demand=len(users), served=len(done), served_percent=100*len(done)/len(users) if len(users) else None,
                rejected=int(rejected.sum()), rejection_percent=100*rejected.sum()/len(users) if len(users) else None,
                other_unfinished=int((users.dropoff_time.isna() & ~rejected).sum()),
                wait_mean_seconds=safe_mean(wait), wait_median_seconds=float(wait.median()) if len(wait) else None,
                wait_p95_seconds=float(wait.quantile(.95)) if len(wait) else None,
                wait_over_300_percent=100*float((wait > 300).mean()) if len(wait) else None,
                wait_max_seconds=float(wait.max()) if len(wait) else None,
                ride_mean_seconds=safe_mean(ride), direct_mean_seconds_served=safe_mean(direct),
                mean_onboard_minus_direct_seconds=safe_mean(ride-direct),
                mean_onboard_direct_ratio=safe_mean(ratio), direct_zero_count=int((direct<=0).sum()),
                unfinished_at_midnight=int((users.dropoff_time.isna() | (users.dropoff_time >= END)).sum()-rejected.sum()),
                completions_after_midnight=int((done.dropoff_time>=END).sum()))


def activity(legs, fleet, begin, finish):
    duration = (legs.end_time-legs.start_time).to_numpy()
    clipped = np.maximum(0, np.minimum(legs.end_time, finish)-np.maximum(legs.start_time, begin))
    fraction = np.divide(clipped, duration, out=np.zeros(len(legs)), where=duration>0)
    occupied = legs.status.eq('route') & legs.occupancy.gt(0)
    empty = legs.status.eq('route') & legs.occupancy.eq(0)
    board = legs.status.eq('boarding')
    seconds = dict(carrying=float(clipped[occupied].sum()), empty_driving=float(clipped[empty].sum()), boarding=float(clipped[board].sum()), other=float(clipped[~(occupied|empty|board)].sum()))
    total = fleet*(finish-begin)
    seconds['idle'] = max(0.0, float(total-clipped.sum()))
    assert clipped.sum() <= total+1, (clipped.sum(),total)
    km = float((legs.driven_distance*fraction).sum()/1000)
    empty_km = float((legs.loc[legs.occupancy.eq(0),'driven_distance']*fraction[legs.occupancy.eq(0)]).sum()/1000)
    return dict(start_seconds=begin,end_seconds=finish,fleet_hours=total/3600,
                time_seconds=seconds,time_percent={k:100*v/total for k,v in seconds.items()},
                vehicle_km=km,empty_km=empty_km,empty_distance_percent=100*empty_km/km if km else 0,
                distance_boundary_method='Distance on a leg crossing a period boundary is allocated in proportion to elapsed leg time.')


def summarize(fleet, node_zone, zones, expected_ids):
    run = STUDY / 'results' / f'monday_sample25_unpooled_fleet{fleet}_seed0'
    config = json.loads((run/'00_config.json').read_text())['scenario_parameters']
    assert f"Scenario {config['scenario_name']} finished:" in (run/'00_simulation.log').read_text(), 'Simulation is not complete'
    assert config['start_time']==0 and config['end_time']==END
    assert config['op_fleet_composition']=={'single_user_vehtype':fleet}
    assert not config.get('op_repo_method') and not config.get('op_fc_type')
    all_users = pd.read_csv(run/'1_user-stats.csv')
    users = all_users[(all_users.rq_time>=START)&(all_users.rq_time<END)].copy()
    assert set(users.request_id)==expected_ids and len(users)==len(expected_ids)
    users['pickup_zone']=users.start.str.split(';').str[0].astype(int).map(node_zone)
    assert users.pickup_zone.notna().all()
    legs = pd.read_csv(run/'2-0_op-stats.csv')
    assert legs.loc[legs.driven_distance>0,'occupancy'].max()<=1
    assert not legs.status.eq('reposition').any()
    turnover=legs[legs.occupancy>1]
    assert turnover.status.eq('boarding').all() and turnover.driven_distance.eq(0).all()
    initial=pd.read_csv(STUDY/f'initialization/fleet{fleet}_uniform_zones_seed0/zone_allocations.csv')
    assert len(initial)==63 and initial.vehicles.sum()==fleet and initial.vehicles.max()-initial.vehicles.min()==1
    result=cohort_metrics(users)
    assert result['served']+result['rejected']+result['other_unfinished']==result['demand']
    hours=[]
    for h in range(8,24):hours.append(dict(hour=h,**cohort_metrics(users[(users.rq_time>=h*3600)&(users.rq_time<(h+1)*3600)])))
    zone_results=[]
    for z in sorted(zones):
        zone_results.append(dict(zone_id=z,tlc_location_id=int(zones[z]['taxi_zone']),zone_name=zones[z]['zone_name'],**cohort_metrics(users[users.pickup_zone==z])))
    finish=max(END,float(legs.end_time.max()))
    periods={name:activity(legs,fleet,a,b) for name,a,b in [('warmup',0,START),('scoring',START,END),('drain',END,finish)] if b>a}
    result['trips_per_vehicle_hour']=result['served']/periods['scoring']['fleet_hours']
    result['trips_per_vehicle_hour_basis']='Completed requests arriving during scoring / fleet × 16 scoring hours; includes their eventual completions during drain.'
    offers=users.loc[users.offers.fillna('').str.contains('rejection_reason',regex=False),'offers']
    reasons=offers.str.extract(r'rejection_reason:([^;|]+)',expand=False).fillna('unspecified').value_counts().to_dict()
    log=(run/'00_simulation.log').read_text()
    timing={k:int(h)*3600+int(m)*60+int(s) for k,h,m,s in re.findall(r'(initialization|simulation|evaluation)\s*:\s*(\d+):(\d+):(\d+)',log)}
    result.update(fleet=fleet,scenario=config['scenario_name'],activity=periods,rejection_reasons={str(k):int(v) for k,v in reasons.items()},runtime_seconds=timing,
                  hourly=hours,zones=zone_results,wait_samples_seconds=(users.loc[users.dropoff_time.notna(),'pickup_time']-users.loc[users.dropoff_time.notna(),'rq_time']).tolist())
    # Per-hour physical vehicle activity complements request-cohort productivity.
    result['hourly_activity']=[dict(hour=h,**activity(legs,fleet,h*3600,(h+1)*3600)) for h in range(8,24)]
    completed_day=all_users[all_users.dropoff_time.notna()]
    day_pickups=completed_day.start.str.split(';').str[0].astype(int).map(node_zone).value_counts()
    day_destinations=completed_day.end.str.split(';').str[0].astype(int).map(node_zone).value_counts()
    result['whole_day_served_zone_flows']=[dict(fleet=fleet,zone_id=z,zone_name=zones[z]['zone_name'],initial_vehicles=int(initial.loc[initial.zone_id.eq(z),'vehicles'].iloc[0]),served_pickups=int(day_pickups.get(z,0)),served_destinations=int(day_destinations.get(z,0)),served_net_inflow=int(day_destinations.get(z,0)-day_pickups.get(z,0))) for z in sorted(zones)]
    result['idle_by_zone_hour']=idle_zone_hours(STUDY,fleet,node_zone,zones)
    for hourly in result['hourly_activity']:
        reconstructed=sum(x['idle_vehicle_hours'] for x in result['idle_by_zone_hour'] if x['hour']==hourly['hour'])
        assert abs(reconstructed*3600-hourly['time_seconds']['idle'])<2, 'Idle reconstruction does not reconcile'
    return result, config


def fig_style(fig, height=420):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=60,r=30,t=50,b=65),font=dict(family='Arial',size=14),legend=dict(orientation='h',y=-.2),colorway=COLORS)
    return fig


def render_chart(fig):
    return pio.to_html(fig,include_plotlyjs=False,full_html=False,config={'displaylogo':False,'responsive':True})


def main():
    OUT.mkdir(exist_ok=True)
    zone_dir=DATA/'zones/Manhattan_Taxi_Zones_repositioning'
    zones={int(r['zone_id']):r for r in csv.DictReader((zone_dir/'general_information.csv').open())}
    node_zone={int(r['node_index']):int(r['zone_id']) for r in csv.DictReader((zone_dir/'Manhattan_2019_corrected/node_zone_info.csv').open())}
    source=pd.read_csv(DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'/SAMPLE_FILE)
    source=source[(source.rq_time>=START)&(source.rq_time<END)&(source.start!=source.end)]
    runs=[];configs=[]
    for fleet in FLEETS:
        r,c=summarize(fleet,node_zone,zones,set(source.request_id));runs.append(r);configs.append(c)
    allowed={'scenario_name','op_fleet_composition','initial_state_scenario','keep_old','log_level'}
    for config in configs[1:]:
        assert all(configs[0].get(k)==config.get(k) for k in set(configs[0])|set(config) if k not in allowed), 'Unexpected configuration differences'
    marginal_comparisons=[dict(from_fleet=a['fleet'],to_fleet=b['fleet'],additional_served=b['served']-a['served'],service_rate_gain_pp=b['served_percent']-a['served_percent'],additional_served_per_added_vehicle=(b['served']-a['served'])/(b['fleet']-a['fleet'])) for a,b in zip(runs,runs[1:])]
    marginal=marginal_comparisons[-1]['additional_served_per_added_vehicle']
    payload=dict(scoring='08:00–24:00',warmup='00:00–08:00',date='2018-11-12',demand_fraction=0.25,sample_file=SAMPLE_FILE,runs=runs,additional_served_per_added_vehicle=marginal,marginal_comparisons=marginal_comparisons)
    (OUT/'metrics.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    for key in ['hourly','zones']:
        data=[dict(fleet=r['fleet'],**x) for r in runs for x in r[key]]
        pd.DataFrame(data).to_csv(OUT/f'{key}_metrics.csv',index=False)
    flat=[{k:v for k,v in r.items() if isinstance(v,(int,float,str)) or v is None} for r in runs]
    pd.DataFrame(flat).to_csv(OUT/'summary_metrics.csv',index=False)
    activity_rows=[]
    for r in runs:
        for name,a in r['activity'].items():
            activity_rows.append(dict(fleet=r['fleet'],period=name,fleet_hours=a['fleet_hours'],vehicle_km=a['vehicle_km'],empty_km=a['empty_km'],empty_distance_percent=a['empty_distance_percent'],**{k+'_percent':v for k,v in a['time_percent'].items()}))
    pd.DataFrame(activity_rows).to_csv(OUT/'activity_metrics.csv',index=False)
    pd.DataFrame([x for r in runs for x in r['idle_by_zone_hour']]).to_csv(OUT/'idle_zone_hourly.csv',index=False)
    pd.DataFrame([x for r in runs for x in r['whole_day_served_zone_flows']]).to_csv(OUT/'served_zone_flows.csv',index=False)
    chart_sections=[]
    # Hourly demand/served counts and cohort service rates.
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.15,subplot_titles=['Demand and completed requests by request hour','Service rate by request hour'])
    fig.add_trace(go.Bar(x=list(range(8,24)),y=[x['demand'] for x in runs[0]['hourly']],name='Demand',marker_color='#d6dfe9'),row=1,col=1)
    for i,r in enumerate(runs):
        fig.add_trace(go.Bar(x=list(range(8,24)),y=[x['served'] for x in r['hourly']],name=f"{r['fleet']} taxis",marker_color=COLORS[i],legendgroup=str(i)),row=1,col=1)
        fig.add_trace(go.Scatter(x=list(range(8,24)),y=[x['served_percent'] for x in r['hourly']],name=f"{r['fleet']} taxis",line_color=COLORS[i],showlegend=False,legendgroup=str(i),mode='lines+markers'),row=2,col=1)
    fig.update_yaxes(title_text='Requests',row=1,col=1);fig.update_yaxes(title_text='Served (%)',rangemode='tozero',row=2,col=1)
    fig.update_xaxes(tickmode='array',tickvals=list(range(8,24)),ticktext=[f'{h:02d}:00' for h in range(8,24)])
    chart_sections.append(('Hourly demand and service',render_chart(fig_style(fig,650))))
    # Same pickup-zone order and denominators for both runs.
    order=sorted(range(63),key=lambda z:-runs[0]['zones'][z]['demand'])
    names=[f"{zones[z]['zone_name']} [{zones[z]['taxi_zone']}]" for z in order]
    fig=make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.05,subplot_titles=['Demand and completed requests','Service rate (%)'])
    fig.add_trace(go.Bar(y=names,x=[runs[0]['zones'][z]['demand'] for z in order],orientation='h',name='Demand',marker_color='#d6dfe9'),row=1,col=1)
    for i,r in enumerate(runs):
        fig.add_trace(go.Scatter(y=names,x=[r['zones'][z]['served'] for z in order],name=f"{r['fleet']} taxis",mode='markers',marker=dict(color=COLORS[i],size=6),legendgroup=str(i)),row=1,col=1)
        fig.add_trace(go.Scatter(y=names,x=[r['zones'][z]['served_percent'] for z in order],name=f"{r['fleet']} taxis",mode='markers',marker=dict(color=COLORS[i],size=6),showlegend=False,legendgroup=str(i)),row=1,col=2)
    fig.update_yaxes(autorange='reversed',tickmode='array',tickvals=names,tickfont=dict(size=14));fig.update_xaxes(rangemode='tozero');fig_style(fig,1800);fig.update_layout(margin=dict(l=310,r=30,t=50,b=80))
    chart_sections.append(('Service across all 63 pickup zones',render_chart(fig)))
    # Time fractions: idle is reconstructed from unrecorded gaps in active legs.
    fig=make_subplots(rows=1,cols=3,subplot_titles=['Warm-up · 00:00–08:00','Scoring · 08:00–24:00','Final drain'])
    palette={'carrying':'#246bce','empty_driving':'#e09b37','boarding':'#46a18b','idle':'#d6dfe9','other':'#9772ba'}
    for j,period in enumerate(['warmup','scoring','drain'],1):
        for status,color in palette.items():
            fig.add_trace(go.Bar(x=[f"{r['fleet']} taxis" for r in runs],y=[r['activity'].get(period,{}).get('time_percent',{}).get(status,0) for r in runs],name=status.replace('_',' ').title(),marker_color=color,showlegend=j==1,legendgroup=status),row=1,col=j)
        fig.update_yaxes(range=[0,100],title_text='Fleet time (%)' if j==1 else '',row=1,col=j)
    fig.update_layout(barmode='stack');chart_sections.append(('Fleet time and utilization',render_chart(fig_style(fig))))
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Empty distance during scoring (%)','Completed requests per vehicle-hour'])
    for j,key in [(1,'empty'),(2,'productivity')]:
        values=[r['activity']['scoring']['empty_distance_percent'] if key=='empty' else r['trips_per_vehicle_hour'] for r in runs]
        fig.add_trace(go.Bar(x=[f"{r['fleet']} taxis" for r in runs],y=values,marker_color=COLORS,text=[f'{x:.2f}' for x in values],textposition='outside',showlegend=False),row=1,col=j)
    chart_sections.append(('Distance efficiency and fleet productivity',render_chart(fig_style(fig))))
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Pickup-wait cumulative distribution · completed requests','Onboard time versus direct route · served cohort'])
    for i,r in enumerate(runs):
        w=np.sort(r['wait_samples_seconds'])/60
        fig.add_trace(go.Scatter(x=w,y=np.arange(1,len(w)+1)/len(w)*100,name=f"{r['fleet']} taxis",line_color=COLORS[i]),row=1,col=1)
        fig.add_trace(go.Bar(x=['Direct network time','Recorded onboard time'],y=[r['direct_mean_seconds_served']/60,r['ride_mean_seconds']/60],name=f"{r['fleet']} taxis",marker_color=COLORS[i],showlegend=False),row=1,col=2)
    fig.add_vline(x=5,line_dash='dot',line_color='#666',row=1,col=1)
    fig.update_xaxes(title_text='Pickup wait (minutes)',row=1,col=1);fig.update_yaxes(title_text='Completed customers (%)',row=1,col=1);fig.update_yaxes(title_text='Mean minutes',row=1,col=2)
    chart_sections.append(('Passenger experience',render_chart(fig_style(fig,470))))
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Fleet size versus service rate · measured points','Real runtime by phase'])
    fig.add_trace(go.Scatter(x=[r['fleet'] for r in runs],y=[r['served_percent'] for r in runs],mode='markers+lines',name='Measured runs',showlegend=False),row=1,col=1)
    fig.update_xaxes(title_text='Taxis',row=1,col=1);fig.update_yaxes(title_text='Served (%)',rangemode='tozero',row=1,col=1)
    for key,color in zip(['initialization','simulation','evaluation'],['#d6dfe9',COLORS[0],COLORS[1]]):
        fig.add_trace(go.Bar(x=[f"{r['fleet']} taxis" for r in runs],y=[r['runtime_seconds'].get(key,0)/60 for r in runs],name=key.title(),marker_color=color),row=1,col=2)
    fig.update_layout(barmode='stack');fig.update_yaxes(title_text='Real minutes',row=1,col=2)
    chart_sections.append(('Capacity benefit and computational cost',render_chart(fig_style(fig))))
    # Investigate declining hourly service without conflating idle time and eligibility.
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.17,subplot_titles=['Service rate and idle fleet time · solid versus dashed','Hourly idle time by pickup-demand zone · latest fleet, top 20 idle zones'])
    for i,r in enumerate(runs[-2:],len(runs)-2):
        hours=list(range(8,24))
        fig.add_trace(go.Scatter(x=hours,y=[x['served_percent'] for x in r['hourly']],name=f"{r['fleet']} service (%)",line=dict(color=COLORS[i]),mode='lines+markers'),row=1,col=1)
        fig.add_trace(go.Scatter(x=hours,y=[x['time_percent']['idle'] for x in r['hourly_activity']],name=f"{r['fleet']} idle (%)",line=dict(color=COLORS[i],dash='dash')),row=1,col=1)
    idle=pd.DataFrame(runs[-1]['idle_by_zone_hour']).pivot(index='zone_id',columns='hour',values='idle_fleet_time_percent')
    top_idle=idle.sum(axis=1).nlargest(20).index
    fig.add_trace(go.Heatmap(x=list(range(8,24)),y=[zones[z]['zone_name'] for z in top_idle],z=idle.loc[top_idle].to_numpy(),colorscale='Blues',colorbar=dict(title='Idle fleet %',len=.35,y=.2),hovertemplate='%{y}<br>Hour %{x}:00<br>%{z:.2f}% of fleet-hour idle here<extra></extra>'),row=2,col=1)
    fig.update_yaxes(title_text='Percent',range=[0,100],row=1,col=1)
    fig.update_yaxes(autorange='reversed',tickmode='array',tickvals=[zones[z]['zone_name'] for z in top_idle],row=2,col=1)
    fig.update_xaxes(tickmode='array',tickvals=list(range(8,24)),ticktext=[f'{h:02d}:00' for h in range(8,24)])
    fig_style(fig,1000);fig.update_layout(margin=dict(l=280,r=100,t=50,b=110))
    chart_sections.append(('Hourly service decline and idle vehicle locations',render_chart(fig)))
    latest=runs[-1]
    final_idle=pd.DataFrame(latest['idle_by_zone_hour']).query('hour == 23').set_index('zone_id')
    day_flows=pd.DataFrame(latest['whole_day_served_zone_flows']).set_index('zone_id')
    top_zones=final_idle.idle_vehicle_hours.nlargest(5).index
    flow_rows=''.join(f"<tr><td>{html.escape(zones[z]['zone_name'])}</td><td>{int(day_flows.loc[z,'initial_vehicles'])}</td><td>{int(day_flows.loc[z,'served_pickups'])}</td><td>{int(day_flows.loc[z,'served_destinations'])}</td><td>{int(day_flows.loc[z,'served_net_inflow']):+d}</td><td>{final_idle.loc[z,'idle_vehicle_hours']:.1f}</td></tr>" for z in top_zones)
    flow_table='<h3>Latest fleet: zones with most idle time at 23:00–24:00</h3><table><thead><tr><th>Zone</th><th>Initial taxis</th><th>Served pickups</th><th>Served destinations</th><th>Net served inflow</th><th>23:00 idle vehicle-hours</th></tr></thead><tbody>'+flow_rows+'</tbody></table><p class="note">Flows cover completed trips requested across the whole day, including warm-up and final-drain completions. They exclude empty pickup movements, so net passenger inflow is evidence about directional demand, not an exact vehicle-stock accounting equation.</p>'
    title,chart=chart_sections[-1];chart_sections[-1]=(title,chart+flow_table)
    # Summary table explicitly lists cohort and timing caveats below.
    metric_rows=[('Eligible demand','demand','count'),('Completed customers','served','count'),('Served','served_percent','percent'),('Rejected','rejected','count'),('Rejected','rejection_percent','percent'),('Other unfinished after drain','other_unfinished','count'),('Mean wait','wait_mean_seconds','minutes'),('Median wait','wait_median_seconds','minutes'),('95th-percentile wait','wait_p95_seconds','minutes'),('Served customers waiting >5 minutes','wait_over_300_percent','percent'),('Mean onboard time','ride_mean_seconds','minutes'),('Mean onboard / direct ratio','mean_onboard_direct_ratio','ratio'),('Unfinished accepted trips at midnight','unfinished_at_midnight','count'),('Completed during final drain','completions_after_midnight','count'),('Trips / vehicle-hour','trips_per_vehicle_hour','ratio')]
    def fmt(value,kind):
        if value is None:return '—'
        if kind=='count':return f'{int(value):,}'
        if kind=='minutes':return f'{value/60:.2f} min'
        return f'{value:.2f}'+('%' if kind=='percent' else '')
    table=''.join('<tr><th>'+label+'</th>'+''.join('<td>'+fmt(r[key],kind)+'</td>' for r in runs)+'</tr>' for label,key,kind in metric_rows)
    rejection=''.join(f"<tr><td>{r['fleet']}</td><td>{html.escape(reason)}</td><td>{count:,}</td></tr>" for r in runs for reason,count in r['rejection_reasons'].items())
    sections=''.join(f'<section id="chart{i}"><h2>{title}</h2>{chart}</section>' for i,(title,chart) in enumerate(chart_sections))
    # Embed Plotly and all data so the dashboard works offline via a local file.
    from plotly.offline import get_plotlyjs
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fleet calibration · Monday</title><style>
    *{box-sizing:border-box}body{margin:0;background:#edf2f7;color:#182c42;font:16px/1.55 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:36px 24px}h1{font-size:36px;margin:8px 0}h2{font-size:23px}p{max-width:1100px}.eyebrow{font-weight:700;color:#246bce;letter-spacing:.08em;font-size:14px}section,.intro{background:white;border:1px solid #dce4ee;border-radius:14px;padding:24px;margin:22px 0;overflow-x:auto}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}.card{padding:20px;background:#fff;border-left:5px solid #246bce;border-radius:10px}.card strong{font-size:30px;display:block}table{border-collapse:collapse;min-width:650px;width:100%}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce4ee}thead{background:#edf2f7}tbody th{font-weight:500}.note{color:#4e6177;font-size:14px}a{color:#1557a8}nav{display:flex;flex-wrap:wrap;gap:16px}summary{cursor:pointer;font-weight:600}button{font:inherit;padding:8px 12px;background:#246bce;color:white;border:0;border-radius:6px;cursor:pointer}@media(max-width:700px){main{padding:16px}section,.intro{padding:14px}h1{font-size:28px}}@media print{section{break-inside:avoid}nav,button{display:none}}</style><script>'''+get_plotlyjs()+'''</script></head><body><main><div class="eyebrow">AMS-560 / FLEET EVALUATION</div><h1>Monday fleet calibration</h1><p>20, 200, 500 and 1,000 taxis · 25% demand sample · November 12, 2018</p><div class="intro"><strong>Same demand and service policy, four fleet sizes.</strong><p>Simulation: midnight–midnight. Warm-up: midnight–08:00. Scoring: 08:00–24:00. Demand and fleets are scaled to 25%: 20, 200, 500 and 1,000 taxis correspond to full-demand ratios of 80, 800, 2,000 and 4,000. One passenger seat, maximum pickup wait 480 seconds, no pooling, forecast or repositioning. Monday’s constant mean traffic factor; zone-balanced initialization at representative nodes. The 20-taxi run starts in 20 seeded zones; the larger fleets cover all 63.</p><nav><a href="#summary">Results</a><a href="#chart0">By hour</a><a href="#chart1">By zone</a><a href="#chart2">Fleet use</a><a href="#chart4">Waits</a><a href="#chart6">Hourly diagnosis</a><a href="#methods">Definitions</a><button onclick="window.print()">Print dashboard</button></nav></div>'''
    page+='<div class="cards">'+''.join(f'<div class="card" style="border-color:{COLORS[i]}">{r["fleet"]} taxis<strong>{r["served_percent"]:.2f}% served</strong>{r["served"]:,} / {r["demand"]:,} requests</div>' for i,r in enumerate(runs))+f'<div class="card">Marginal benefit · 500 to 1,000 taxis<strong>{marginal:.2f}</strong>additional customers per added taxi over the 16-hour request cohort</div></div>'
    page+='<section id="summary"><h2>Request-cohort results</h2><table><thead><tr><th>Metric</th><th>20 taxis</th><th>200 taxis</th><th>500 taxis</th><th>1,000 taxis</th></tr></thead><tbody>'+table+'</tbody></table><p class="note">Wait and onboard statistics include completed customers only. Completions include final drain; rejection is unmet demand, not measured voluntary abandonment.</p></section>'
    page+=sections+'<section><h2>Rejection reasons</h2><table><thead><tr><th>Taxis</th><th>Recorded reason</th><th>Requests</th></tr></thead><tbody>'+rejection+'</tbody></table><p class="note">A broad no-vehicle reason does not distinguish fleet scarcity, geographic mismatch, wait constraints, or insertion infeasibility.</p></section>'
    page+='''<section id="methods"><h2>Definitions and limits</h2><ul><li>All request results select requests arriving in [08:00,24:00), with eventual completion after midnight included. Identical request IDs and fixed assumptions are checked across runs.</li><li>Hourly and zonal service rates use all eligible requests in each group as denominator. Zones are pickup origins, sorted by demand. Hover charts for exact values; click legends to toggle a series.</li><li>Idle time is fleet capacity-time minus recorded active legs. Carrying/empty driving use route-leg occupancy; boarding is separate. Stationary pickup/drop-off turnover may briefly record two request IDs, but moving occupancy must be at most one.</li><li>Time breakdowns clip leg intervals exactly. Distance on legs crossing a period boundary is allocated proportionally by elapsed time, an approximation. Warm-up, scoring, and drain are reported separately. Drain lasts to the last recorded leg end; its percentages use the entire fleet over that interval.</li><li>Trips per vehicle-hour = completed scored-cohort requests / (fleet size × 16 hours). This cohort productivity includes eventual drain completions and is not an event-time drop-off throughput measure.</li><li>Onboard time versus direct time compares the served cohort in each run; the served trips differ. Boarding timing conventions and execution rounding can affect the difference. Zero-direct-time requests are excluded from ratios.</li><li>BasicRequest has no separately calibrated patience model. Rejected customers leave immediately and do not retry. Unfinished accepted requests at midnight are distinct from rejection; final-drain completions are retained.</li><li>The 480-second wait is configured; small execution rounding differences may occur. The five-minute wait target is diagnostic, not a different acceptance constraint.</li><li>All runs use the identical 25% random demand sample (sampling seed 1). Fleet and demand scaling preserves ratios, not necessarily service rates. The aborted full-demand 800-taxi run is excluded. These are one-seed runs on one day. A line joining measured fleet-size points is descriptive and does not locate a service-capacity threshold or establish uncertainty.</li><li>The hourly-diagnosis heatmap reconstructs idle gaps at the last recorded node. Each cell is idle vehicle-hours in a zone divided by fleet size; summing zones gives that hour’s fleet idle percentage. Idle locations do not establish whether a taxi was dispatch-eligible or could meet a particular pickup constraint.</li><li>Runtime is measured by FleetPy per phase; it excludes dashboard processing and failed earlier setup attempts.</li></ul><h2>Download metrics</h2><p><a href="summary_metrics.csv">Summary CSV</a> · <a href="hourly_metrics.csv">Hourly CSV</a> · <a href="zones_metrics.csv">Zone CSV</a> · <a href="activity_metrics.csv">Activity CSV</a> · <a href="metrics.json">Complete JSON</a> · <a href="idle_zone_hourly.csv">Idle zone/hour CSV</a> · <a href="served_zone_flows.csv">Served zone flows CSV</a></p></section></main></body></html>'''
    (OUT/'index.html').write_text(page)
    print(json.dumps(dict(runs=[{k:v for k,v in r.items() if k in ['fleet','served','served_percent','wait_mean_seconds','wait_p95_seconds','rejected','trips_per_vehicle_hour','runtime_seconds']} for r in runs],marginal=marginal),indent=2))


if __name__=='__main__':
    main()
