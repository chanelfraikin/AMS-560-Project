"""Append independently audited responsive-versus-greedy results to the frozen dashboard."""
from pathlib import Path
import csv,json,re,sys,hashlib,html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

STUDY=Path(__file__).resolve().parent
ROOT=STUDY.parents[3]
sys.path.insert(0,str(STUDY.parent/'tuning_and_calibration'))
sys.path.insert(0,str(ROOT/'FleetEval/FleetPy'))
from build_dashboard import cohort_metrics,render_chart,fig_style
from build_repositioning_dashboard import period_activity
from src.fleetctrl.forecast.gaussian_noise_model import GaussianNoiseModel

OUT=STUDY/'dashboard';ARCHIVE=STUDY/'preserved_pre_magnitude_fair'
DATA=ROOT/'FleetEval/FleetPy/data'
START,END,EVENT_START,EVENT_END=28800,86400,64800,66000


def load_case(case,manifest,node_zone,zones,baseline):
    key=case['key'];run=STUDY/'results'/f'monday_sample10_fleet400_event_{key}_magnitude_fair_gaussian_seed0'
    cfg=json.loads((run/'00_config.json').read_text())['scenario_parameters']
    assert f"Scenario {cfg['scenario_name']} finished:" in (run/'00_simulation.log').read_text()
    base_run=STUDY/'results'/baseline['scenario'];bcfg=json.loads((base_run/'00_config.json').read_text())['scenario_parameters']
    assert all(cfg.get(k)==bcfg.get(k) for k in cfg.keys()|bcfg.keys() if k not in ['scenario_name','op_repo_method'] and not k.startswith(('op_responsive_','op_fair_')))
    assert cfg['op_fair_max_donor_drop']==.05 and cfg['op_fair_min_gain_ratio']==2
    assert cfg['op_repo_method']=='MagnitudeFairZoneRepositioning' and cfg['op_responsive_bin_seconds']==900 and cfg['op_responsive_reserve_fraction']==.5
    source_path=DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'/case['request_file']
    assert hashlib.sha256(source_path.read_bytes()).hexdigest()==case['request_sha256']
    source=pd.read_csv(source_path);source=source[source.rq_time.ge(0)&source.rq_time.lt(END)&source.start.ne(source.end)].copy()
    source['rq_time']=source.rq_time//30*30
    raw=pd.read_csv(run/'1_user-stats.csv');scored=raw[raw.rq_time.ge(START)&raw.rq_time.lt(END)].copy()
    truth=source[source.rq_time.ge(START)&source.rq_time.lt(END)]
    assert len(scored)==len(truth)==19443 and set(scored.request_id)==set(truth.request_id)
    event_ids=set(pd.read_csv(STUDY/case['added_requests_file']).request_id)
    event=scored[scored.request_id.isin(event_ids)];background=scored[~scored.request_id.isin(event_ids)]
    assert len(event)==400 and len(background)==19043
    moves=pd.read_csv(run/'4-0_magnitude_fair_moves.csv');decisions=pd.read_csv(run/'4-0_magnitude_fair_decisions.csv');diag=pd.read_csv(run/'4-0_magnitude_fair_zones.csv')
    assert not moves.duplicated(['sim_time','vehicle_id']).any()
    assert (moves.sim_time+moves.travel_time<=moves.arrival_deadline+1e-6).all()
    for d in decisions.itertuples():
        q=diag[diag.sim_time.eq(d.sim_time)];m=moves[moves.sim_time.eq(d.sim_time)]
        assert len(q)==63 and q.target.sum()==d.target_total<=d.available_supply<=400
        assert len(m)==d.assigned_moves<=d.planned_moves
        for z in q.itertuples():
            n=int(m.origin_zone.eq(z.zone_id).sum())
            assert n<=z.idle and n<=z.initial_surplus+z.fair_extra_out
            assert z.supply_short-n>=z.reserve or n==0
            assert z.projected_service_rate>=z.service_floor-1e-7
            assert z.service_floor>=z.reference_service_rate-.05-1e-7 or z.forecast_hour_requests==0
        delta=q.projected_served-q.reference_served
        assert delta.clip(lower=0).sum()+1e-7>=2*(-delta.clip(upper=0)).sum()
    fc=pd.read_csv(run/'gaussian_forecast.csv')
    reference_fc=pd.read_csv(base_run/'gaussian_forecast.csv');pd.testing.assert_frame_equal(fc,reference_fc)
    assert not fc.duplicated(['as_of','t0','t1','zone_id']).any()
    assert (fc.t1-fc.t0).eq(900).all() and fc.output_scale.eq(1).all() and fc.noise_std.eq(.2).all() and fc.noise_mean.eq(0).all() and fc.noise_mode.eq('relative').all() and fc.noise_seed.eq(0).all()
    ids=tuple(sorted(zones));index={z:i for i,z in enumerate(ids)}
    model=GaussianNoiseModel(mean=0,std=.2,seed=0,mode='relative')
    t=source.rq_time.to_numpy();o=source.start.map(node_zone).to_numpy();dest=source.end.map(node_zone).to_numpy()
    for (now,t0,t1),rows in fc.groupby(['as_of','t0','t1']):
        actual=np.zeros((63,63));mask=(t>=t0)&(t<t1)
        np.add.at(actual,([index[z] for z in o[mask]],[index[z] for z in dest[mask]]),1)
        pred=model.predict(actual,key=(float(now),float(t0),float(t1),ids))
        rows=rows.set_index('zone_id').loc[list(ids)]
        np.testing.assert_allclose(rows.actual_departures,actual.sum(axis=1),atol=1e-8)
        np.testing.assert_allclose(rows.actual_destinations,actual.sum(axis=0),atol=1e-8)
        np.testing.assert_allclose(rows.departures,pred.sum(axis=1),atol=1e-8)
        np.testing.assert_allclose(rows.destinations,pred.sum(axis=0),atol=1e-8)
    for now,g in fc.groupby('as_of'):
        assert sorted(g.t0.unique())==[now+i*900 for i in range(4)]
        assert abs(g.departures.sum()-decisions.set_index('sim_time').loc[now,'forecast_requests'])<1e-7
    legs=pd.read_csv(run/'2-0_op-stats.csv');assert legs.loc[legs.driven_distance.gt(0),'occupancy'].max()<=1
    cohorts=dict(overall=cohort_metrics(scored),background=cohort_metrics(background),event=cohort_metrics(event),background_18_20=cohort_metrics(background[background.rq_time.ge(EVENT_START)&background.rq_time.lt(72000)]))
    for c in cohorts.values():assert c['demand']==c['served']+c['rejected']+c['other_unfinished']
    finish=max(END,float(legs.end_time.max()))
    activity={name:period_activity(legs,moves,a,b) for name,a,b in [('warmup',0,START),('scoring',START,END),('impact',EVENT_START,72000),('drain',END,finish)] if b>a}
    hour=[dict(hour=h,overall=cohort_metrics(scored[scored.rq_time.ge(h*3600)&scored.rq_time.lt((h+1)*3600)]),background=cohort_metrics(background[background.rq_time.ge(h*3600)&background.rq_time.lt((h+1)*3600)])) for h in range(8,24)]
    arrivals=[dict(minute=m,requests=int((event.rq_time.ge(m*60)&event.rq_time.lt((m+1)*60)).sum()),served=int((event.rq_time.ge(m*60)&event.rq_time.lt((m+1)*60)&event.dropoff_time.notna()).sum())) for m in range(1080,1100)]
    zone=case['zone_id'];node=case['origin_node'] if 'origin_node' in case else int(pd.read_csv(STUDY/case['added_requests_file']).start.iloc[0])
    # Trips arriving at the representative node: movement arrivals, not proof of remaining idle there.
    end_node=legs.end_pos.str.split(';').str[0].astype(int)
    preposition=dict(instructions=int((moves.sim_time.ge(61200)&moves.sim_time.le(EVENT_START)&moves.destination_zone.eq(zone)).sum()),arrived_vehicles=int(legs.loc[legs.status.eq('reposition')&legs.end_time.ge(61200)&legs.end_time.lt(EVENT_START)&end_node.eq(node),'vehicle_id'].nunique()))
    base_moves=pd.read_csv(base_run/'4-0_responsive_moves.csv')
    preposition['reference_instructions']=int((base_moves.sim_time.ge(61200)&base_moves.sim_time.le(EVENT_START)&base_moves.destination_zone.eq(zone)).sum())
    base_fc=pd.read_csv(base_run/'gaussian_forecast.csv');base_fc=base_fc[base_fc.zone_id.eq(zone)].groupby('as_of')[['actual_departures','departures']].sum()
    forecast=[]
    for now,g in fc[fc.zone_id.eq(zone)&fc.as_of.ge(61200)&fc.as_of.le(70200)].groupby('as_of'):
        assert abs(g.actual_departures.sum()-base_fc.loc[now,'actual_departures'])<1e-8
        forecast.append(dict(as_of=int(now),actual_requests=float(g.actual_departures.sum()),fair_forecast=float(g.departures.sum()),reference_forecast=float(base_fc.loc[now,'departures'])))
    log=(run/'00_simulation.log').read_text();runtime={k:int(h)*3600+int(m)*60+int(s) for k,h,m,s in re.findall(r'(initialization|simulation|evaluation)\s*:\s*(\d+):(\d+):(\d+)',log)}
    return dict(key=key,label=case['zone_name'],scenario=cfg['scenario_name'],**cohorts,hourly=hour,activity=activity,event_by_minute=arrivals,preposition=preposition,forecast=forecast,runtime_seconds=runtime,planning_guard=dict(max_projected_drop_pp=float(100*(diag.reference_service_rate-diag.projected_service_rate).max()),extra_planned_transfers=int(diag.fair_extra_out.sum())),parameters={k:v for k,v in cfg.items() if k.startswith(('op_responsive_','op_fair_'))},decision_count=len(decisions),dispatch_count=len(moves))


def rolling_fairness(case,node_zone,zones):
    frames=[]
    for policy in ['baseline','fair']:
        q=pd.read_csv(STUDY/'results'/case[policy]['scenario']/'1_user-stats.csv')
        q=q[q.rq_time.ge(START)&q.rq_time.lt(END)].copy()
        q['zone']=q.start.str.split(';').str[0].astype(int).map(node_zone);q['served']=q.dropoff_time.notna()
        frames.append(q)
    rows=[];summary=[]
    venue=36 if case['location']=='Midtown Center' else 16
    for t in range(START,END-3600+1,900):
        counts=[]
        for q in frames:
            g=q[q.rq_time.ge(t)&q.rq_time.lt(t+3600)].groupby('zone').agg(demand=('request_id','size'),served=('served','sum'))
            counts.append(g)
        assert counts[0].demand.equals(counts[1].demand)
        active=counts[0].index
        rates=[100*g.served/g.demand for g in counts]
        record=dict(window_start=t,window_end=t+3600,active_zones=len(active))
        for k,policy in enumerate(['baseline','fair']):
            g=counts[k];rate=rates[k];w=g.demand.to_numpy();mean=100*g.served.sum()/g.demand.sum()
            record.update({policy+'_weighted_sd_pp':float(np.sqrt(np.average((rate.to_numpy()-mean)**2,weights=w))),policy+'_minimum_rate':float(rate.min()),policy+'_p10_rate':float(rate.quantile(.1)),policy+'_p90_rate':float(rate.quantile(.9)),policy+'_total_rate':float(mean),policy+'_venue_rate':float(rate.loc[venue]) if venue in active else None})
            other=g.drop(venue,errors='ignore');record[policy+'_other_rate']=float(100*other.served.sum()/other.demand.sum()) if other.demand.sum() else None
        for z in active:
            rows.append(dict(location=case['location'],window_start=t,window_end=t+3600,zone_id=int(z),zone_name=zones[int(z)]['zone_name'],demand=int(counts[0].loc[z,'demand']),reference_served=int(counts[0].loc[z,'served']),fair_served=int(counts[1].loc[z,'served']),reference_rate=float(rates[0].loc[z]),fair_rate=float(rates[1].loc[z]),drop_pp=float(rates[0].loc[z]-rates[1].loc[z])))
        summary.append(record)
    df=pd.DataFrame(rows);violations=df[df.drop_pp.gt(5+1e-7)]
    return rows,summary,dict(zone_window_pairs=len(df),drops_over_5pp=len(violations),drops_over_5pp_demand_at_least_20=int(violations.demand.ge(20).sum()),maximum_drop_pp=float(df.drop_pp.max()),critical_hour=next(r for r in summary if r['window_start']==64800))


def main():
    manifest=json.loads((STUDY/'events/demand_manifest.json').read_text());baseline_data=json.loads((ARCHIVE/'dashboard/responsive_metrics.json').read_text())
    zd=DATA/'zones/Manhattan_Taxi_Zones_repositioning';zones={int(r['zone_id']):r for r in csv.DictReader((zd/'general_information.csv').open())};node_zone={int(r['node_index']):int(r['zone_id']) for r in csv.DictReader((zd/'Manhattan_2019_corrected/node_zone_info.csv').open())}
    cases=[]
    for case in manifest['scenarios']:
        base=next(r['responsive'] for r in baseline_data['cases'] if r['location']==case['zone_name'])
        new=load_case(case,manifest,node_zone,zones,base)
        needed=['key','label','scenario','overall','background','background_18_20','event','hourly','activity','event_by_minute','runtime_seconds']
        cases.append(dict(location=case['zone_name'],baseline={k:base[k] for k in needed},fair=new))
    early=[]
    for c in cases:
        raw=pd.read_csv(STUDY/'results'/c['fair']['scenario']/'1_user-stats.csv')
        early.append(raw[raw.dropoff_time.lt(61200)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index())
    pd.testing.assert_frame_equal(early[0],early[1],check_exact=False,atol=.03,rtol=0)
    all_zone_rows=[]
    for case in cases:
        rows,rolling,guard=rolling_fairness(case,node_zone,zones)
        all_zone_rows.extend(rows);case['rolling_fairness']=rolling;case['observed_guardrail']=guard
    zone_frame=pd.DataFrame(all_zone_rows)
    zone_frame.to_csv(OUT/'magnitude_fair_rolling_zones.csv',index=False)
    zone_frame[zone_frame.drop_pp.gt(5+1e-7)].to_csv(OUT/'magnitude_fair_actual_drop_violations.csv',index=False)
    OUT.mkdir(exist_ok=True)
    metrics=dict(date='2026-12-09',description='Magnitude-weighted rolling-hour fairness versus responsive; identical forecast queries and noise',cases=cases)
    (OUT/'magnitude_fair_metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    pd.DataFrame([dict(location=c['location'],policy=p,cohort=k,**c[p][k]) for c in cases for p in ['baseline','fair'] for k in ['overall','background','event']]).to_csv(OUT/'magnitude_fair_summary.csv',index=False)
    pd.DataFrame([dict(location=c['location'],policy=p,hour=v['hour'],cohort=k,**v[k]) for c in cases for p in ['baseline','fair'] for v in c[p]['hourly'] for k in ['overall','background']]).to_csv(OUT/'magnitude_fair_hourly.csv',index=False)
    pd.DataFrame([dict(location=c['location'],**v) for c in cases for v in c['fair']['forecast']]).to_csv(OUT/'magnitude_fair_forecast_venue.csv',index=False)
    charts=[]
    def add(title,fig,height=500):
        styled=fig_style(fig,height)
        if height>=1000:styled.update_layout(margin=dict(l=250,r=30,t=80,b=100))
        charts.append((title,render_chart(styled)))
    colors={'baseline':'#377d57','fair':'#d76c25'}
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Event customers served','Matched background customers served'])
    for p,label in [('baseline','Responsive'),('fair','Magnitude fair')]:
        for j,cohort in enumerate(['event','background'],1):fig.add_trace(go.Bar(x=[c['location'] for c in cases],y=[c[p][cohort]['served_percent'] for c in cases],name=label,marker_color=colors[p],text=[f"{c[p][cohort]['served']:,} ({c[p][cohort]['served_percent']:.2f}%)" for c in cases],textposition='outside',showlegend=j==1),row=1,col=j)
    fig.update_yaxes(title_text='Served (%)',range=[0,110]);add('Event gains and background trade-offs',fig)
    fig=make_subplots(rows=2,cols=2,shared_xaxes=True,subplot_titles=['Midtown overall','Flatiron overall','Midtown background','Flatiron background'],vertical_spacing=.18)
    for j,c in enumerate(cases,1):
        for p,label in [('baseline','Responsive'),('fair','Magnitude fair')]:
            for row,cohort in [(1,'overall'),(2,'background')]:fig.add_trace(go.Scatter(x=list(range(8,24)),y=[v[cohort]['served_percent'] for v in c[p]['hourly']],mode='lines+markers',name=label,line_color=colors[p],showlegend=j==1 and row==1),row=row,col=j)
    fig.update_yaxes(title_text='Served (%)',range=[0,105]);fig.update_xaxes(title_text='Request hour',dtick=2);add('Hourly service under each policy',fig,750)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['location'] for c in cases])
    for j,c in enumerate(cases,1):
        for p,label in [('baseline','Responsive'),('fair','Magnitude fair')]:fig.add_trace(go.Scatter(x=[v['minute']/60 for v in c[p]['event_by_minute']],y=[v['served'] for v in c[p]['event_by_minute']],mode='lines+markers',name=label,line_color=colors[p],showlegend=j==1),row=1,col=j)
    fig.update_xaxes(title_text='Event request hour');fig.update_yaxes(title_text='Event customers served per request-minute bin');add('Service during the 20-minute burst',fig)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['location'] for c in cases])
    for j,c in enumerate(cases,1):
        rows=c['fair']['forecast']
        for key,label,color in [('actual_requests','Actual next 60 min','#9aa9ba'),('reference_forecast','Responsive reference bins','#377d57'),('fair_forecast','Fair (identical forecast bins)','#d76c25')]:fig.add_trace(go.Scatter(x=[r['as_of']/3600 for r in rows],y=[r[key] for r in rows],mode='lines+markers',name=label,line_color=color,showlegend=j==1),row=1,col=j)
    fig.update_xaxes(title_text='Forecast decision hour',dtick=.5);fig.update_yaxes(title_text='Requests in next 60 minutes');add('Identical forecast input to both policies',fig,550)
    def f(v,kind):return '—' if v is None else f'{int(v):,}' if kind=='count' else f'{v/60:.2f} min' if kind=='min' else f'{v:.2f}%'
    fig=make_subplots(rows=1,cols=2,shared_yaxes=False,subplot_titles=[c['location']+' · 18:00–19:00 requests' for c in cases],horizontal_spacing=.30)
    for j,c in enumerate(cases,1):
        q=zone_frame[zone_frame.location.eq(c['location'])&zone_frame.window_start.eq(64800)].sort_values(['reference_rate','zone_id'])
        for field,label,color in [('reference_rate','Responsive','#377d57'),('fair_rate','Fair','#d76c25')]:fig.add_trace(go.Scatter(x=q[field].tolist(),y=q.zone_name.tolist(),mode='markers',name=label,marker=dict(color=color,size=7),customdata=q[['demand','reference_served','fair_served']].values.tolist(),hovertemplate='%{y}<br>Served %{x:.2f}%<br>Demand %{customdata[0]}<br>Reference served %{customdata[1]}<br>Fair served %{customdata[2]}<extra>%{fullData.name}</extra>',showlegend=j==1),row=1,col=j)
        fig.update_yaxes(autorange='reversed',row=1,col=j)
    fig.update_xaxes(title_text='Actual zone service (%)',range=[0,105]);add('Did the event-hour zone service rates become more uniform?',fig,1700)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=[c['location'] for c in cases],vertical_spacing=.18)
    for j,c in enumerate(cases,1):
        rows=c['rolling_fairness']
        for policy,label,color in [('baseline','Responsive','#377d57'),('fair','Fair','#d76c25')]:
            for group,dash in [('venue','solid'),('other','dot')]:fig.add_trace(go.Scatter(x=[r['window_start']/3600 for r in rows],y=[r[policy+'_'+group+'_rate'] for r in rows],name=label+' · '+('event zone' if group=='venue' else 'all other zones pooled'),line=dict(color=color,dash=dash),mode='lines+markers',showlegend=j==1),row=j,col=1)
    fig.update_xaxes(title_text='Request-window start hour · next 60 minutes',dtick=1);fig.update_yaxes(title_text='Actual service (%)',range=[0,105]);add('Rolling-hour service: event zone versus other zones',fig,800)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['location'] for c in cases])
    for j,c in enumerate(cases,1):
        rows=c['rolling_fairness']
        for policy,label,color in [('baseline','Responsive','#377d57'),('fair','Fair','#d76c25')]:fig.add_trace(go.Scatter(x=[r['window_start']/3600 for r in rows],y=[r[policy+'_weighted_sd_pp'] for r in rows],name=label,line_color=color,showlegend=j==1),row=1,col=j)
    fig.update_xaxes(title_text='Request-window start hour',dtick=2);fig.update_yaxes(title_text='Demand-weighted zone SD (pp) · lower is more uniform',rangemode='tozero');add('Spatial service disparity across rolling hours',fig,550)
    rows=[]
    for label,cohort,key,kind in [('Event customers served','event','served','count'),('Event service','event','served_percent','pct'),('Event rejected','event','rejected','count'),('Mean served-event wait','event','wait_mean_seconds','min'),('P95 served-event wait','event','wait_p95_seconds','min'),('Background served','background','served','count'),('Background service','background','served_percent','pct'),('Background service 18:00–20:00','background_18_20','served_percent','pct'),('Overall served','overall','served','count'),('Overall service','overall','served_percent','pct')]:rows.append('<tr><th>'+label+'</th>'+''.join('<td>'+f(c[p][cohort][key],kind)+'</td>' for c in cases for p in ['baseline','fair'])+'</tr>')
    table='<table><thead><tr><th>Metric</th>'+''.join('<th>'+html.escape(c['location'])+' · '+label+'</th>' for c in cases for label in ['Responsive','Magnitude fair'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    prep='<table><thead><tr><th>Location</th><th>Instructions into venue zone, 17:00–18:00 inclusive: responsive / fair</th><th>Distinct vehicles arriving by repositioning at venue node, 17:00–18:00 exclusive</th><th>Scoring vehicle km: responsive / fair</th></tr></thead><tbody>'+''.join(f"<tr><td>{html.escape(c['location'])}</td><td>{c['fair']['preposition']['reference_instructions']} / {c['fair']['preposition']['instructions']}</td><td>{c['fair']['preposition']['arrived_vehicles']}</td><td>{c['baseline']['activity']['scoring']['vehicle_km']:,.0f} / {c['fair']['activity']['scoring']['vehicle_km']:,.0f}</td></tr>" for c in cases)+'</tbody></table>'
    section='<section id="magnitude_fair"><h2>Magnitude-weighted service fairness versus responsive</h2><p>Same 400 taxis, event files, traffic, maximum wait, Gaussian parameters, 60-minute lookahead and 15-minute decisions. The fair policy begins with the responsive plan, then prioritizes remaining capacity by forecast request volume × squared unserved fraction. This combines surge magnitude with low projected rolling-hour coverage, rather than letting a tiny forecast pocket dominate a large surge. Donors retain at least shadow-reference coverage minus five percentage points, and predicted request gains must be at least twice donor losses. Peak deadlines and near-term reserves remain. Coverage uses known planned availability and a 15-minute service-cycle approximation; no event labels are hard-coded.</p>'+table+prep+'<p class="note">Forecasts are Gaussian oracle benchmarks using actual future loaded demand. Queries and seeded noise are identical in this comparison. The 5-point bound protects projected coverage against a shadow responsive plan on the same state, not future realized service. Actual rolling-hour losses are measured below. Changes in background service and distance must be weighed against event gains. Waits include served customers only. Instructions and movement arrivals do not prove vehicles remained idle at the venue until the event. One day and seed do not establish uncertainty.</p>'
    fairness_rows=[]
    for c in cases:
        g=c['observed_guardrail'];critical=g['critical_hour']
        fairness_rows.append(f"<tr><td>{html.escape(c['location'])}</td><td>{critical['baseline_venue_rate']:.2f}% → {critical['fair_venue_rate']:.2f}%</td><td>{critical['baseline_other_rate']:.2f}% → {critical['fair_other_rate']:.2f}%</td><td>{critical['baseline_weighted_sd_pp']:.2f} → {critical['fair_weighted_sd_pp']:.2f} pp</td><td>{g['drops_over_5pp']} / {g['zone_window_pairs']}</td><td>{g['drops_over_5pp_demand_at_least_20']}</td><td>{g['maximum_drop_pp']:.2f} pp</td></tr>")
    section+='<h3>Measured fairness and guardrail audit</h3><table><thead><tr><th>Location</th><th>18–19 event-zone service</th><th>18–19 other zones pooled</th><th>18–19 weighted zone SD</th><th>Observed drops above 5 pp / active zone-window pairs</th><th>Of those, windows with at least 20 requests</th><th>Largest observed drop</th></tr></thead><tbody>'+''.join(fairness_rows)+'</tbody></table><p class="note">All positive-demand zones are included. Zero-demand zones have no defined actual service rate and are excluded. The 20-request column is an additional view, not an exemption from the guardrail. Small samples cause large percentage jumps when one request changes outcome. Rolling windows overlap and are not independent observations. A lower weighted SD means more uniform rates but does not by itself imply higher total service. These observed losses compare two complete simulated trajectories; the planner floor compares a same-state shadow projection, so realized violations must be reported rather than treated as impossible.</p>'
    section+=''.join('<div><h3>'+html.escape(title)+'</h3>'+chart+'</div>' for title,chart in charts)
    section+='<p><a href="magnitude_fair_rolling_zones.csv">All rolling zone rates</a> · <a href="magnitude_fair_actual_drop_violations.csv">Observed five-point exceedances</a> · <a href="magnitude_fair_summary.csv">Fair cohort CSV</a> · <a href="magnitude_fair_hourly.csv">Hourly service CSV</a> · <a href="magnitude_fair_forecast_venue.csv">Venue forecasts CSV</a> · <a href="magnitude_fair_metrics.json">Complete comparison JSON</a></p></section>'
    base=(ARCHIVE/'dashboard/index.html').read_text();index=base.index('<section id="responsive">');page=base[:index]+section+base[index:];page=page.replace('<nav>','<nav><a href="#magnitude_fair">Magnitude-weighted fairness</a>',1);(OUT/'index.html').write_text(page)
    for c in cases:
        new=c['fair'];summary={k:v for k,v in new.items() if k not in ['hourly','event_by_minute','forecast']};(STUDY/'results'/new['scenario']/'magnitude_fair_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps([dict(location=c['location'],reference_event=c['baseline']['event']['served'],fair_event=c['fair']['event']['served'],baseline_background=c['baseline']['background']['served'],fair_background=c['fair']['background']['served'],preposition=c['fair']['preposition']) for c in cases],indent=2))

if __name__=='__main__':main()
