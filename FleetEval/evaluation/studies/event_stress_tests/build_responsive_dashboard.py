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

OUT=STUDY/'dashboard';ARCHIVE=STUDY/'preserved_pre_responsive'
DATA=ROOT/'FleetEval/FleetPy/data'
START,END,EVENT_START,EVENT_END=28800,86400,64800,66000


def load_case(case,manifest,node_zone,zones,baseline):
    key=case['key'];run=STUDY/'results'/f'monday_sample10_fleet400_event_{key}_responsive_gaussian_seed0'
    cfg=json.loads((run/'00_config.json').read_text())['scenario_parameters']
    assert f"Scenario {cfg['scenario_name']} finished:" in (run/'00_simulation.log').read_text()
    base_run=STUDY/'results'/baseline['scenario'];bcfg=json.loads((base_run/'00_config.json').read_text())['scenario_parameters']
    assert all(cfg.get(k)==bcfg.get(k) for k in cfg.keys()|bcfg.keys() if k not in ['scenario_name','op_repo_method'] and not k.startswith('op_responsive_'))
    assert cfg['op_repo_method']=='ResponsiveZoneRepositioning' and cfg['op_responsive_bin_seconds']==900 and cfg['op_responsive_reserve_fraction']==.5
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
    moves=pd.read_csv(run/'4-0_responsive_moves.csv');decisions=pd.read_csv(run/'4-0_responsive_decisions.csv');diag=pd.read_csv(run/'4-0_responsive_zones.csv')
    assert not moves.duplicated(['sim_time','vehicle_id']).any()
    assert (moves.sim_time+moves.travel_time<=moves.arrival_deadline+1e-6).all()
    for d in decisions.itertuples():
        q=diag[diag.sim_time.eq(d.sim_time)];m=moves[moves.sim_time.eq(d.sim_time)]
        assert len(q)==63 and q.target.sum()==d.target_total<=d.available_supply<=400
        assert len(m)==d.assigned_moves<=d.planned_moves
        for z in q.itertuples():
            n=int(m.origin_zone.eq(z.zone_id).sum())
            assert n<=z.idle and n<=z.initial_surplus
            assert z.supply_short-n>=z.reserve or n==0
            assert z.supply_horizon-n>=z.target or n==0
            incoming=int(m.destination_zone.eq(z.zone_id).sum())
            assert incoming<=z.initial_shortage
    fc=pd.read_csv(run/'gaussian_forecast.csv')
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
    base_moves=pd.read_csv(base_run/'4-0_greedy_moves.csv')
    preposition['greedy_instructions']=int((base_moves.sim_time.ge(61200)&base_moves.sim_time.le(EVENT_START)&base_moves.destination_zone.eq(zone)).sum())
    base_fc=pd.read_csv(base_run/'gaussian_forecast.csv');base_fc=base_fc[base_fc.zone_id.eq(zone)].set_index('as_of')
    forecast=[]
    for now,g in fc[fc.zone_id.eq(zone)&fc.as_of.ge(61200)&fc.as_of.le(70200)].groupby('as_of'):
        assert abs(g.actual_departures.sum()-base_fc.loc[now,'actual_departures'])<1e-8
        forecast.append(dict(as_of=int(now),actual_requests=float(g.actual_departures.sum()),responsive_forecast=float(g.departures.sum()),greedy_forecast=float(base_fc.loc[now,'departures'])))
    log=(run/'00_simulation.log').read_text();runtime={k:int(h)*3600+int(m)*60+int(s) for k,h,m,s in re.findall(r'(initialization|simulation|evaluation)\s*:\s*(\d+):(\d+):(\d+)',log)}
    return dict(key=key,label=case['zone_name'],scenario=cfg['scenario_name'],**cohorts,hourly=hour,activity=activity,event_by_minute=arrivals,preposition=preposition,forecast=forecast,runtime_seconds=runtime,parameters={k:v for k,v in cfg.items() if k.startswith('op_responsive_')},decision_count=len(decisions),dispatch_count=len(moves))


def main():
    manifest=json.loads((STUDY/'events/demand_manifest.json').read_text());baseline_data=json.loads((ARCHIVE/'dashboard/metrics.json').read_text())
    zd=DATA/'zones/Manhattan_Taxi_Zones_repositioning';zones={int(r['zone_id']):r for r in csv.DictReader((zd/'general_information.csv').open())};node_zone={int(r['node_index']):int(r['zone_id']) for r in csv.DictReader((zd/'Manhattan_2019_corrected/node_zone_info.csv').open())}
    cases=[]
    for case in manifest['scenarios']:
        base=next(r for r in baseline_data['runs'] if r['key']==case['key']+'_gaussian')
        new=load_case(case,manifest,node_zone,zones,base)
        needed=['key','label','scenario','overall','background','background_18_20','event','hourly','activity','event_by_minute','runtime_seconds']
        cases.append(dict(location=case['zone_name'],baseline={k:base[k] for k in needed},responsive=new))
    early=[]
    for c in cases:
        raw=pd.read_csv(STUDY/'results'/c['responsive']['scenario']/'1_user-stats.csv')
        early.append(raw[raw.dropoff_time.lt(61200)].set_index('request_id')[['pickup_time','dropoff_time']].sort_index())
    pd.testing.assert_frame_equal(early[0],early[1],check_exact=False,atol=.03,rtol=0)
    OUT.mkdir(exist_ok=True)
    metrics=dict(date='2026-12-09',description='Responsive versus 60-minute greedy; same Gaussian settings, different bin-query noise realizations',cases=cases)
    (OUT/'responsive_metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    pd.DataFrame([dict(location=c['location'],policy=p,cohort=k,**c[p][k]) for c in cases for p in ['baseline','responsive'] for k in ['overall','background','event']]).to_csv(OUT/'responsive_summary.csv',index=False)
    pd.DataFrame([dict(location=c['location'],policy=p,hour=v['hour'],cohort=k,**v[k]) for c in cases for p in ['baseline','responsive'] for v in c[p]['hourly'] for k in ['overall','background']]).to_csv(OUT/'responsive_hourly.csv',index=False)
    pd.DataFrame([dict(location=c['location'],**v) for c in cases for v in c['responsive']['forecast']]).to_csv(OUT/'responsive_forecast_venue.csv',index=False)
    charts=[]
    def add(title,fig,height=500):charts.append((title,render_chart(fig_style(fig,height))))
    colors={'baseline':'#377d57','responsive':'#d76c25'}
    fig=make_subplots(rows=1,cols=2,subplot_titles=['Event customers served','Matched background customers served'])
    for p,label in [('baseline','Greedy'),('responsive','Responsive')]:
        for j,cohort in enumerate(['event','background'],1):fig.add_trace(go.Bar(x=[c['location'] for c in cases],y=[c[p][cohort]['served_percent'] for c in cases],name=label,marker_color=colors[p],text=[f"{c[p][cohort]['served']:,} ({c[p][cohort]['served_percent']:.2f}%)" for c in cases],textposition='outside',showlegend=j==1),row=1,col=j)
    fig.update_yaxes(title_text='Served (%)',range=[0,110]);add('Event gains and background trade-offs',fig)
    fig=make_subplots(rows=2,cols=2,shared_xaxes=True,subplot_titles=['Midtown overall','Flatiron overall','Midtown background','Flatiron background'],vertical_spacing=.18)
    for j,c in enumerate(cases,1):
        for p,label in [('baseline','Greedy'),('responsive','Responsive')]:
            for row,cohort in [(1,'overall'),(2,'background')]:fig.add_trace(go.Scatter(x=list(range(8,24)),y=[v[cohort]['served_percent'] for v in c[p]['hourly']],mode='lines+markers',name=label,line_color=colors[p],showlegend=j==1 and row==1),row=row,col=j)
    fig.update_yaxes(title_text='Served (%)',range=[0,105]);fig.update_xaxes(title_text='Request hour',dtick=2);add('Hourly service under each policy',fig,750)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['location'] for c in cases])
    for j,c in enumerate(cases,1):
        for p,label in [('baseline','Greedy'),('responsive','Responsive')]:fig.add_trace(go.Scatter(x=[v['minute']/60 for v in c[p]['event_by_minute']],y=[v['served'] for v in c[p]['event_by_minute']],mode='lines+markers',name=label,line_color=colors[p],showlegend=j==1),row=1,col=j)
    fig.update_xaxes(title_text='Event request hour');fig.update_yaxes(title_text='Event customers served per request-minute bin');add('Service during the 20-minute burst',fig)
    fig=make_subplots(rows=1,cols=2,subplot_titles=[c['location'] for c in cases])
    for j,c in enumerate(cases,1):
        rows=c['responsive']['forecast']
        for key,label,color in [('actual_requests','Actual next 60 min','#9aa9ba'),('greedy_forecast','Greedy hourly query','#377d57'),('responsive_forecast','Responsive sum of four disjoint bins','#d76c25')]:fig.add_trace(go.Scatter(x=[r['as_of']/3600 for r in rows],y=[r[key] for r in rows],mode='lines+markers',name=label,line_color=color,showlegend=j==1),row=1,col=j)
    fig.update_xaxes(title_text='Forecast decision hour',dtick=.5);fig.update_yaxes(title_text='Requests in next 60 minutes');add('Same actual demand, different Gaussian query intervals',fig,550)
    def f(v,kind):return '—' if v is None else f'{int(v):,}' if kind=='count' else f'{v/60:.2f} min' if kind=='min' else f'{v:.2f}%'
    rows=[]
    for label,cohort,key,kind in [('Event customers served','event','served','count'),('Event service','event','served_percent','pct'),('Event rejected','event','rejected','count'),('Mean served-event wait','event','wait_mean_seconds','min'),('P95 served-event wait','event','wait_p95_seconds','min'),('Background served','background','served','count'),('Background service','background','served_percent','pct'),('Background service 18:00–20:00','background_18_20','served_percent','pct'),('Overall served','overall','served','count'),('Overall service','overall','served_percent','pct')]:rows.append('<tr><th>'+label+'</th>'+''.join('<td>'+f(c[p][cohort][key],kind)+'</td>' for c in cases for p in ['baseline','responsive'])+'</tr>')
    table='<table><thead><tr><th>Metric</th>'+''.join('<th>'+html.escape(c['location'])+' · '+label+'</th>' for c in cases for label in ['Greedy','Responsive'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    prep='<table><thead><tr><th>Location</th><th>Instructions into venue zone, 17:00–18:00 inclusive: greedy / responsive</th><th>Distinct vehicles arriving by repositioning at venue node, 17:00–18:00 exclusive</th><th>Scoring vehicle km: greedy / responsive</th></tr></thead><tbody>'+''.join(f"<tr><td>{html.escape(c['location'])}</td><td>{c['responsive']['preposition']['greedy_instructions']} / {c['responsive']['preposition']['instructions']}</td><td>{c['responsive']['preposition']['arrived_vehicles']}</td><td>{c['baseline']['activity']['scoring']['vehicle_km']:,.0f} / {c['responsive']['activity']['scoring']['vehicle_km']:,.0f}</td></tr>" for c in cases)+'</tbody></table>'
    section='<section id="responsive"><h2>Responsive repositioning versus greedy</h2><p>Same 400 taxis, event files, traffic, maximum wait, Gaussian parameters, 60-minute lookahead and 15-minute decisions. A separate solver-free policy uses 15-minute bins, a 15-minute service-cycle approximation, a 50% near-term reserve and fleet-budgeted peak targets. It serves the largest reachable shortage first, allows partial fulfillment and uses peak-bin arrival deadlines. No event venue or schedule is hard-coded.</p>'+table+prep+'<p class="note">Both forecasts are Gaussian oracle benchmarks using actual future loaded demand. Bin queries change seeded noise realizations relative to the single-hour greedy query. This is a policy-and-query comparison, not an identical-noise ablation. Changes in background service and distance must be weighed against event gains. Waits include served customers only. Instructions and movement arrivals do not prove vehicles remained idle at the venue until the event. One day and seed do not establish uncertainty.</p>'
    section+=''.join('<div><h3>'+html.escape(title)+'</h3>'+chart+'</div>' for title,chart in charts)
    section+='<p><a href="responsive_summary.csv">Responsive cohort CSV</a> · <a href="responsive_hourly.csv">Hourly service CSV</a> · <a href="responsive_forecast_venue.csv">Venue forecasts CSV</a> · <a href="responsive_metrics.json">Complete comparison JSON</a></p></section>'
    base=(ARCHIVE/'dashboard/index.html').read_text();index=base.index('<div class="cards">');page=base[:index]+section+base[index:];page=page.replace('<nav>','<nav><a href="#responsive">Responsive policy comparison</a>',1);(OUT/'index.html').write_text(page)
    for c in cases:
        new=c['responsive'];summary={k:v for k,v in new.items() if k not in ['hourly','event_by_minute','forecast']};(STUDY/'results'/new['scenario']/'responsive_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps([dict(location=c['location'],baseline_event=c['baseline']['event']['served'],responsive_event=c['responsive']['event']['served'],baseline_background=c['baseline']['background']['served'],responsive_background=c['responsive']['background']['served'],preposition=c['responsive']['preposition']) for c in cases],indent=2))

if __name__=='__main__':main()
