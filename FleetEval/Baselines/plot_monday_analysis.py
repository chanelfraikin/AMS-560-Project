"""Reproduce Monday 10:00–22:00 demand and network plots; no simulation required."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'FleetPy/data'
OUT = BASE / 'Baselines/plots'
OUT.mkdir(parents=True, exist_ok=True)

def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=160, bbox_inches='tight')
    plt.close(fig)

def write_rows(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main():
    zone_dir = DATA / 'zones/Manhattan_Taxi_Zones_repositioning'
    info = {int(r['zone_id']): r for r in read_rows(zone_dir / 'general_information.csv')}
    node_zone = {int(r['node_index']): int(r['zone_id']) for r in read_rows(zone_dir / 'Manhattan_2019_corrected/node_zone_info.csv')}
    trips = [r for r in read_rows(DATA / 'demand/Manhattan_2018/matched/Manhattan_2019_corrected/2018-11-12.csv') if 36000 <= int(r['rq_time']) < 79200]
    pickup = np.zeros((63, 12), dtype=int)
    destination = np.zeros_like(pickup)
    for r in trips:
        h = int(r['rq_time']) // 3600 - 10
        pickup[node_zone[int(r['start'])], h] += 1
        destination[node_zone[int(r['end'])], h] += 1
    order = sorted(info, key=lambda z: (-int(pickup[z].sum()), z))
    top = order[:30]
    labels = lambda ids: [f"{info[z]['zone_name']} [{info[z]['taxi_zone']}]" for z in ids]
    # Destination timestamps are unavailable: both panels use request departure hour.
    vmax = max(pickup.max(), destination.max())
    for ids, suffix in [(order, 'all63'), (top, 'top30')]:
        fig, axes = plt.subplots(1, 2, figsize=(20, 19 if len(ids) == 63 else 11), sharey=True)
        for ax, matrix, title in zip(axes, [pickup, destination], ['Pickup origins', 'Drop-off destinations']):
            im = ax.imshow(matrix[ids], cmap='YlOrRd', vmin=0, vmax=vmax, aspect='auto', interpolation='nearest')
            ax.set_title(title, fontsize=16, pad=14)
            ax.set_xticks(range(12), [str(h) for h in range(10,22)])
            ax.set_xlabel('Request departure hour (10 = 10–11 AM)')
            ax.set_yticks(range(len(ids)), labels(ids), fontsize=9)
            ax.tick_params(axis='y', length=0)
        fig.suptitle('Monday demand: pickup and destination distribution', fontsize=21, y=.995)
        fig.text(.02, .95, 'Full demand · 10:00–22:00 · Same zone order and color scale · Destinations grouped by request time, not arrival time', fontsize=11)
        fig.subplots_adjust(left=.23, right=.9, wspace=.08, top=.88, bottom=.04)
        cax = fig.add_axes([.92,.25,.014,.45])
        fig.colorbar(im,cax=cax,label='Requests per zone per departure hour')
        save(fig, f'monday_pickup_dropoff_comparison_{suffix}')
    write_rows('monday_pickup_dropoff_hourly.csv', [dict(zone_id=z, tlc_location_id=info[z]['taxi_zone'], zone_name=info[z]['zone_name'], departure_hour=h+10, pickups=int(pickup[z,h]), destinations=int(destination[z,h])) for z in order for h in range(12)])
    report = BASE / 'evaluation/reports/manhattan_tlc_zone_tt'
    def load_matrix(name):
        rows = read_rows(report / name)
        return np.array([[float(r[str(j)]) for j in range(63)] for r in rows])
    time = load_matrix('travel_time_seconds_fleetpy_zone.csv')[np.ix_(top,top)] / 60
    distance = load_matrix('distance_meters_fleetpy_zone.csv')[np.ix_(top,top)] / 1000
    assert np.isfinite(time).all() and np.isfinite(distance).all()
    fig, axes = plt.subplots(1,2,figsize=(24,13))
    for ax, mat, title, unit in zip(axes,[time,distance],['Travel time','Road distance'],['Minutes','Kilometers']):
        im=ax.imshow(mat,cmap='viridis',vmin=0,aspect='equal',interpolation='nearest')
        ax.set_xticks(range(30),labels(top),rotation=90,fontsize=8)
        ax.set_yticks(range(30),labels(top),fontsize=8)
        ax.set_xlabel('Destination zone');ax.set_ylabel('Origin zone');ax.set_title(title,fontsize=16)
        fig.colorbar(im,ax=ax,fraction=.035,pad=.025,label=unit)
    fig.suptitle('Top 30 Monday pickup zones: directed travel time and distance',fontsize=22,y=.995)
    fig.text(.02,.96,'Representative-node routes · Monday mean traffic factor 2.53281 · Pickup-volume order · Zero diagonal represents the same node',fontsize=11)
    fig.tight_layout(rect=[0,0,1,.94],w_pad=4)
    save(fig,'monday_top30_zone_travel_time_distance')
    write_rows('monday_top30_zone_travel_time_distance.csv', [dict(origin_zone=info[z]['zone_name'],origin_tlc_id=info[z]['taxi_zone'],destination_zone=info[w]['zone_name'],destination_tlc_id=info[w]['taxi_zone'],minutes=float(time[i,j]),kilometers=float(distance[i,j])) for i,z in enumerate(top) for j,w in enumerate(top)])
    # Estimate each request using its actual network nodes, rather than zone centroids.
    network=DATA/'networks/Manhattan_2019_corrected'
    factor=float(read_rows(network/'2018-11-12_mean_tt_factor_hourly.csv')[0]['travel_time_factor'])
    tt=np.load(network/'ff/tables/nn_fastest_tt.npy',mmap_mode='r')
    durations=np.array([float(tt[int(r['start']),int(r['end'])])*factor/60 for r in trips])
    assert np.isfinite(durations).all() and (durations>=0).all()
    edges=[0,5,10,15,20,30,45,np.inf]
    bucket_labels=['0–<5 min','5–<10 min','10–<15 min','15–<20 min','20–<30 min','30–<45 min','45+ min']
    bins=np.searchsorted(edges[1:],durations,side='right')
    hist=np.zeros((48,7),dtype=int)
    for r,k in zip(trips,bins):hist[(int(r['rq_time'])-36000)//900,k]+=1
    assert hist.sum()==len(trips)==150017
    fig,ax=plt.subplots(figsize=(16,7));bottom=np.zeros(48)
    colors=['#d9f0a3','#addd8e','#78c679','#41ab5d','#238443','#225ea8','#54278f']
    for k,label in enumerate(bucket_labels):
        ax.bar(10+np.arange(48)/4,hist[:,k],width=.25,align='edge',bottom=bottom,label=label,color=colors[k],edgecolor='white',linewidth=.3)
        bottom+=hist[:,k]
    ax.set_xlim(10,22);ax.set_xticks(range(10,23),[f'{h:02d}:00' for h in range(10,23)])
    ax.set_xticks(10+np.arange(49)/4,minor=True)
    ax.set_xlabel('Request departure time · 15-minute bins');ax.set_ylabel('Number of requests')
    ax.set_title('Monday full demand: request volume by estimated direct trip duration',loc='left',fontsize=18,pad=35)
    ax.text(0,1.025,'10:00–22:00 · Actual pickup → destination nodes · Monday mean traffic · Excludes waiting, boarding and pooling detours',transform=ax.transAxes,fontsize=10)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(title='Estimated direct travel time',ncol=4,loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False)
    fig.tight_layout();save(fig,'monday_15min_stacked_trip_duration')
    write_rows('monday_15min_stacked_trip_duration.csv',[dict(interval_start=f'{(600+i*15)//60:02d}:{(600+i*15)%60:02d}',duration_bucket=bucket_labels[k],requests=int(hist[i,k])) for i in range(48) for k in range(7)])
    metadata=dict(requests=len(trips),factor=factor,duration_buckets=dict(zip(bucket_labels,hist.sum(axis=0).tolist())),median_minutes=float(np.median(durations)),mean_minutes=float(np.mean(durations)),top30_pickups=int(pickup[top].sum()),notes=['Destinations are grouped by request time; observed arrival times are absent.','Zone matrices use directed representative-node routes, not averages across zone pairs.','Zero zone-matrix diagonal is not a zero-time intrazonal trip assumption.'])
    (OUT/'monday_analysis_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    main()
