import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'FleetPy'))
from src.fleetctrl.repositioning.surge_commitment_policy import forecast_intervals,detect_surges,stage_targets
from src.fleetctrl.planning.VehiclePlan import RoutingTargetPlanStop
class SurgeTests(unittest.TestCase):
 def test_intervals_align_without_past_queries(self):
  q=forecast_intervals(300,5400);self.assertEqual(q[0],(300,900));self.assertEqual(q[-1][1],5700);self.assertTrue(all(q[i][1]==q[i+1][0] for i in range(len(q)-1)))
 def test_detects_spike_without_venue_or_event_input(self):
  q=forecast_intervals(0);x=np.ones((6,2))*10;x[4:,1]=[300,100];e=detect_surges([17,93],q,x)
  self.assertEqual(len(e),1);self.assertEqual(e[0]['zone_id'],93);self.assertEqual(e[0]['start'],3600)
 def test_normal_demand_not_flagged(self):
  self.assertEqual(detect_surges([0],forecast_intervals(0),np.ones((6,1))*30),[])
 def test_small_noise_spikes_not_flagged(self):
  x=np.ones((6,1));x[3]=20;self.assertEqual(detect_surges([0],forecast_intervals(0),x),[])
 def test_global_cap_across_multiple_surges(self):
  e=[dict(zone_id=z,excess=400,background_rate=.01,start=0,end=1200) for z in [2,9]];t=stage_targets(e,400);self.assertEqual(sum(t.values()),360);self.assertEqual(t[2],t[9])
 def test_zero_fleet_no_phantom_cars(self):
  self.assertEqual(stage_targets([dict(zone_id=2,excess=400,background_rate=.1,start=0,end=1200)],0)[2],0)
 def test_hold_stop_survives_copy_and_releases_on_time(self):
  p=RoutingTargetPlanStop((99,None,None),earliest_start_time=3600,duration=0,locked=True);q=p.copy();self.assertTrue(q.is_locked());self.assertEqual(q.get_earliest_start_time(),3600);self.assertEqual(q.get_departure_time(q.get_earliest_start_time()),3600)
if __name__=='__main__':unittest.main()
