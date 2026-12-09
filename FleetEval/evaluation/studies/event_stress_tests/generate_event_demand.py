"""Generate paired, fixed-count Poisson-conditioned event pickup scenarios.

Edit events/event_config.json for time, duration, count and destination settings.
Existing inputs/outputs are never silently overwritten.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

STUDY=Path(__file__).resolve().parent
DATA=STUDY.parents[2]/'FleetPy/data'
DEMAND=DATA/'demand/Manhattan_2018/matched/Manhattan_2019_corrected'


def generate(config_path=STUDY/'events/event_config.json',event_directory=None,tag=''):
    event_dir=Path(event_directory).resolve() if event_directory is not None else STUDY/'events'
    event_dir.relative_to(STUDY)
    event_dir.mkdir(parents=True,exist_ok=True)
    assert not tag or all(c.isalnum() or c in '_-' for c in tag)
    cfg=json.loads(Path(config_path).read_text())
    assert cfg['arrival_model']=='homogeneous_poisson_conditioned_on_fixed_count'
    assert cfg['origin_placement']=='zone_representative_node'
    assert cfg['forecast_event_awareness']=='unannounced'
    n=int(cfg['sampled_requests']);duration=float(cfg['duration_minutes'])*60
    assert n>0 and duration>0 and n==cfg['sampled_requests']
    assert np.isclose(n,cfg['full_scale_people']*cfg['sample_fraction'])
    hh,mm=map(int,cfg['start_time'].split(':'));start=hh*3600+mm*60
    assert 0<=start<start+duration<=86400
    source=DEMAND/cfg['base_request_file'];base=pd.read_csv(source)
    original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    nodes=pd.read_csv(DATA/'zones/Manhattan_Taxi_Zones_repositioning/Manhattan_2019_corrected/node_zone_info.csv')
    mapping=nodes.set_index('node_index').zone_id
    reps=pd.read_csv(STUDY.parents[1]/'reports/manhattan_tlc_zone_tt/centroids_and_tlc_ids.csv')
    rng=np.random.default_rng(cfg['seed'])
    offsets=np.sort(rng.uniform(0,duration,n))
    times=start+np.floor(offsets).astype(int)
    destination_draws=rng.uniform(0,1,n)
    template=pd.DataFrame(dict(event_index=np.arange(n),rq_time=times,continuous_offset_seconds=offsets,destination_draw=destination_draws))
    template_path=event_dir/'paired_arrival_template.csv'
    assert not template_path.exists();template.to_csv(template_path,index=False)
    base_zones=base.start.map(mapping)
    records=[]
    for loc in cfg['locations']:
        rep=reps[reps.taxi_zone.eq(loc['tlc_location_id'])].iloc[0]
        assert rep.zone_name==loc['zone_name']
        zone=int(rep.zone_id);origin=int(rep.node_index)
        pool=base.loc[base_zones.eq(zone)&base.end.ne(origin),'end'].to_numpy(dtype=int)
        assert len(pool)>0
        destinations=pool[np.floor(destination_draws*len(pool)).astype(int)]
        riders=pd.DataFrame(dict(request_id=np.arange(int(base.request_id.max())+1,int(base.request_id.max())+n+1),rq_time=times,start=origin,end=destinations))
        combined=pd.concat([base,riders],ignore_index=True)
        pd.testing.assert_frame_equal(combined.iloc[:len(base)].reset_index(drop=True),base)
        assert len(riders)==n and riders.request_id.is_unique and (riders.start!=riders.end).all()
        assert combined.request_id.is_unique and len(combined)==len(base)+n
        suffix=f"_{tag}" if tag else ""
        file=DEMAND/f"{Path(cfg['base_request_file']).stem}_event_{loc['key']}_{hh:02d}{mm:02d}_{cfg['duration_minutes']:g}min_seed{cfg['seed']}{suffix}.csv"
        assert not file.exists();combined.to_csv(file,index=False)
        riders_path=event_dir/f"{loc['key']}_added_requests.csv";riders.to_csv(riders_path,index=False)
        retained=combined[~combined.request_id.isin(riders.request_id)].sort_values('request_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(retained,base.sort_values('request_id').reset_index(drop=True))
        records.append(dict(scenario_name=f"monday_sample10_fleet400_event_{loc['key']}_xgboost_seed{cfg['seed']}{suffix}",key=loc['key'],zone_name=loc['zone_name'],tlc_location_id=int(rep.taxi_zone),zone_id=zone,origin_node=origin,added_requests=n,combined_requests=len(combined),destination_pool_trips=len(pool),unique_event_destinations=int(riders.end.nunique()),request_file=file.name,request_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),added_requests_file=str(riders_path.relative_to(STUDY)),base_pickups_during_event=int((base_zones.eq(zone)&base.rq_time.ge(start)&base.rq_time.lt(start+duration)).sum())))
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original_hash
    a=pd.read_csv(STUDY/records[0]['added_requests_file']);b=pd.read_csv(STUDY/records[1]['added_requests_file'])
    assert a.request_id.equals(b.request_id) and a.rq_time.equals(b.rq_time)
    manifest=dict(config=cfg,variant_tag=tag,base_sha256=original_hash,base_requests=len(base),window_start_seconds=start,window_end_exclusive_seconds=start+duration,mean_requests_per_minute=n/cfg['duration_minutes'],notes=['Arrival times are uniform conditional on an exactly fixed count; this is not an unconditional Poisson count experiment.','Times and random destination quantiles are paired across locations; empirical destination pools differ by zone.','Destinations use all base-file trips starting in that zone; no served-trip selection.','Pickup positions are a single representative node per venue, not dispersed across the zone.','Request timestamps are integer seconds; FleetPy rounds to its 30-second simulation grid.'],scenarios=records)
    (event_dir/'demand_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(records,indent=2))
    return manifest


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=STUDY/'events/event_config.json')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--tag',default='')
    args=parser.parse_args()
    generate(args.config,args.output_dir,args.tag)
