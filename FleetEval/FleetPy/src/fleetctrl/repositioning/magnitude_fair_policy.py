"""Improve magnitude-weighted rolling-hour service fairness with bounded donor losses.

The current responsive plan is the reference, evaluated on the same current
fleet state and forecast. Extra transfers may relax its vehicle targets but
must preserve donor service floors and improve predicted customer throughput.
Coverage is an approximation using known vehicle availability and a fixed
service cycle; it is not a guarantee about realized service rates.
"""
import math
import numpy as np
from src.fleetctrl.repositioning.responsive_policy import decide as responsive_decide
from src.fleetctrl.repositioning.greedy_policy import ZoneMove


def coverage(demand, profile, bin_seconds, service_seconds):
    capacity=np.maximum(0,profile)*bin_seconds/service_seconds
    served=np.minimum(demand,capacity).sum(axis=0);total=demand.sum(axis=0)
    rate=np.divide(served,total,out=np.ones_like(total),where=total>0)
    return served,rate


def decide(zones,travel_times,idle,supply_short,supply_horizon,bins,availability,
           bin_seconds=900,service_seconds=900,reserve_fraction=.5,
           max_travel_time=3600,wait_allowance=480,deadband=1,
           max_donor_drop=.05,min_gain_ratio=2.0):
    if not 0<=max_donor_drop<=1 or min_gain_ratio<1:raise ValueError('Invalid fairness guardrail')
    demand=np.asarray(bins,float);profile=np.asarray(availability,float).copy();tt=np.asarray(travel_times,float)
    if profile.shape!=demand.shape or not np.isfinite(profile).all() or (profile<0).any():raise ValueError('Invalid known availability profile')
    moves,diag=responsive_decide(zones,tt,idle,supply_short,supply_horizon,demand,bin_seconds,service_seconds,reserve_fraction,max_travel_time,wait_allowance,deadband)
    index={z:i for i,z in enumerate(zones)};remaining=idle.copy();base_out=dict.fromkeys(zones,0);extra_out=dict.fromkeys(zones,0);extra_in=dict.fromkeys(zones,0)
    flows={};starts=np.arange(len(demand))*bin_seconds;ends=starts+bin_seconds
    def arrival_fraction(travel):return np.clip((ends-np.maximum(starts,travel))/bin_seconds,0,1)
    for m in moves:
        i,j=index[m.origin_zone],index[m.destination_zone]
        profile[:,i]-=m.count;profile[:,j]+=m.count*arrival_fraction(tt[i,j])
        remaining[m.origin_zone]-=m.count;base_out[m.origin_zone]+=m.count
        flows[(m.origin_zone,m.destination_zone)]=m.count
    if (profile< -1e-7).any():raise ValueError('Reference plan uses unavailable idle vehicles')
    total=demand.sum(axis=0);served,rates=coverage(demand,profile,bin_seconds,service_seconds)
    reference=rates.copy();reference_served=served.copy();floors=np.maximum(0,reference-max_donor_drop)
    floors[total==0]=0
    peak=demand.argmax(axis=0);reserve=np.ceil(reserve_fraction*demand[0]*service_seconds/bin_seconds)
    while True:
        choice=None
        # Magnitude-weighted service gap: demand times squared unserved fraction.
        # This prevents tiny zero-coverage pockets dominating a large surge.
        for j in sorted(range(len(zones)),key=lambda j:(-total[j]*(1-rates[j])**2,rates[j],zones[j])):
            if total[j]<=0 or rates[j]>=1-1e-9:continue
            candidates=[]
            for i,o in enumerate(zones):
                if i==j or remaining[o]<=0:continue
                if supply_short[o]-base_out[o]-extra_out[o]-1<reserve[i]-1e-9:continue
                travel=tt[i,j];deadline=min(max_travel_time,int(peak[j])*bin_seconds+wait_allowance)
                if not math.isfinite(travel) or travel<0 or travel>deadline:continue
                new_origin=profile[:,i]-1
                if (new_origin< -1e-7).any():continue
                origin_served=float(np.minimum(demand[:,i],np.maximum(0,new_origin)*bin_seconds/service_seconds).sum())
                origin_rate=origin_served/total[i] if total[i]>0 else 1.0
                if origin_rate< floors[i]-1e-9 or origin_rate<=rates[j]+1e-9:continue
                new_dest=profile[:,j]+arrival_fraction(travel)
                dest_served=float(np.minimum(demand[:,j],new_dest*bin_seconds/service_seconds).sum())
                gain=dest_served-served[j];loss=max(0,served[i]-origin_served)
                if gain<=1e-8 or gain+1e-9<min_gain_ratio*loss:continue
                candidates.append((-(gain-loss),travel,o,i,origin_served,origin_rate,dest_served,new_dest))
            if candidates:
                choice=(j,min(candidates,key=lambda c:c[:3]));break
        if choice is None:break
        j,c=choice;_,travel,o,i,origin_served,origin_rate,dest_served,new_dest=c;d=zones[j]
        profile[:,i]-=1;profile[:,j]=new_dest;served[i]=origin_served;served[j]=dest_served;rates[i]=origin_rate;rates[j]=dest_served/total[j]
        remaining[o]-=1;extra_out[o]+=1;extra_in[d]+=1;flows[(o,d)]=flows.get((o,d),0)+1
    assert (rates>=floors-1e-7).all() and served.sum()>=reference_served.sum()-1e-7
    for i,row in enumerate(diag):
        row.update(reference_service_rate=float(reference[i]),projected_service_rate=float(rates[i]),service_floor=float(floors[i]),forecast_hour_requests=float(total[i]),reference_served=float(reference_served[i]),projected_served=float(served[i]),fair_extra_out=int(extra_out[zones[i]]),fair_extra_in=int(extra_in[zones[i]]))
    return [ZoneMove(o,d,n) for (o,d),n in flows.items()],diag
