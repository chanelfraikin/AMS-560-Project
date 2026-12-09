"""PavoneFCV2 with unchanged balancing constraints and SciPy/HiGHS backend.

Infeasible/non-optimal decisions issue no moves, as in the original implementation.
No slack penalties, target rescaling changes or event-specific rules are added.
"""
import csv
from pathlib import Path
import numpy as np
from src.fleetctrl.repositioning.PavoneHailingFC import PavoneHailingV2RepositioningFC
from src.fleetctrl.repositioning.pavone_highs_solver import solve_transport

INPUT_PARAMETERS_PavoneFCV2HiGHS={
 'doc':__doc__,'inherit':'PavoneHailingV2RepositioningFC',
 'input_parameters_mandatory':[],'input_parameters_optional':[],
 'mandatory_modules':[],'optional_modules':[]}

class PavoneFCV2HiGHS(PavoneHailingV2RepositioningFC):
    def __init__(self,fleetctrl,operator_attributes,dir_names,solver='HiGHS'):
        super().__init__(fleetctrl,operator_attributes,dir_names,solver='HiGHS')
        self._last_demand={};self._last_supply={}
        self._diagnostic=None

    def _write(self,name,record):
        path=Path(self.output_dir)/name;exists=path.exists()
        with path.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(record))
            if not exists:w.writeheader()
            w.writerow(record)

    def _get_demand_forecasts(self,t0,t1,aggregation_level=None):
        values=super()._get_demand_forecasts(t0,t1,aggregation_level)
        self._last_demand=values
        return values

    def _get_current_veh_plan_arrivals_and_repo_idle_vehicles(self,t0,t1,node_level=False):
        values=super()._get_current_veh_plan_arrivals_and_repo_idle_vehicles(t0,t1,node_level)
        self._last_supply=values
        return values

    def _optimization_highs(self,sim_time,zones,excess,targets,idle,zone_dict):
        costs=np.zeros((len(zones),len(zones)))
        for i,o in enumerate(zones):
            for j,d in enumerate(zones):
                if o!=d:costs[i,j]=self._get_od_zone_travel_info(sim_time,o,d)[0]
        flow,info=solve_transport(zones,costs,excess,targets,idle,self.optimisation_timeout)
        self._diagnostic=info
        for z in zones:self._write(f'4-{self.fleetctrl.op_id}_pavone_zones.csv',dict(sim_time=sim_time,zone_id=z,idle=idle.get(z,0),excess=excess[z],target=targets[z]))
        moves=[(o,d) for i,o in enumerate(zones) for j,d in enumerate(zones) for _ in range(int(flow[i,j]))]
        self._planned=len(moves)
        return flow,moves

    def determine_and_create_repositioning_plans(self,sim_time,lock=None):
        self._diagnostic=None;self._planned=0
        changed=super().determine_and_create_repositioning_plans(sim_time,lock)
        info=self._diagnostic or dict(status='no_idle',objective=None,message='No idle vehicles')
        self._write(f'4-{self.fleetctrl.op_id}_pavone_decisions.csv',dict(sim_time=sim_time,horizon_end=sim_time+self.list_horizons[1],forecast_requests=sum(self._last_demand.values()),available_supply=sum(v[0] for v in self._last_supply.values()),idle=sum(len(v[2]) for v in self._last_supply.values())+len(changed),planned_moves=self._planned,assigned_moves=len(changed),solver_status=info['status'],objective=info['objective']))
        return changed

    def _od_to_veh_plan_assignment(self,sim_time,origin_zone_id,destination_zone_id,list_veh_to_consider,destination_node=None,lock=True):
        changed=super()._od_to_veh_plan_assignment(sim_time,origin_zone_id,destination_zone_id,list_veh_to_consider,destination_node,lock)
        for vehicle in changed:
            node=self.fleetctrl.veh_plans[vehicle.vid].list_plan_stops[-1].get_pos()[0]
            tt,distance=self.routing_engine.return_travel_costs_1to1(vehicle.pos,(node,None,None))[1:]
            self._write(f'4-{self.fleetctrl.op_id}_pavone_moves.csv',dict(sim_time=sim_time,vehicle_id=vehicle.vid,origin_zone=origin_zone_id,destination_zone=destination_zone_id,destination_node=node,travel_time=tt,distance=distance,locked=lock))
        return changed
