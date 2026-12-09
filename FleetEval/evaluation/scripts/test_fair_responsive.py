import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'FleetPy'))
from src.fleetctrl.repositioning.responsive_policy import decide as base_decide
from src.fleetctrl.repositioning.fair_responsive_policy import decide,coverage

class FairTests(unittest.TestCase):
 def args(self):
  zones=[0,1];tt=np.array([[0,100],[100,0]],float);idle={0:20,1:0};bins=np.array([[2,0],[2,0],[2,20],[2,0]],float);profile=np.array([[20,0]]*4,float)
  return zones,tt,idle,idle.copy(),idle.copy(),bins,profile
 def test_extra_capacity_goes_to_underserved_surge(self):
  args=self.args();base,_=base_decide(*args[:6]);moves,diag=decide(*args)
  self.assertGreater(sum(m.count for m in moves),sum(m.count for m in base))
  self.assertGreater(diag[1]['projected_service_rate'],diag[1]['reference_service_rate'])
  self.assertEqual(diag[0]['projected_service_rate'],1)
 def test_floors_and_no_projected_throughput_loss(self):
  _,diag=decide(*self.args())
  self.assertTrue(all(d['projected_service_rate']+1e-7>=d['reference_service_rate']-.05 for d in diag))
  self.assertGreaterEqual(sum(d['projected_served'] for d in diag),sum(d['reference_served'] for d in diag))
 def test_zero_tolerance_and_no_relay(self):
  args=self.args();moves,diag=decide(*args,max_donor_drop=0)
  self.assertTrue(all(d['projected_service_rate']+1e-7>=d['reference_service_rate'] for d in diag))
  self.assertTrue(all(m.origin_zone==0 for m in moves));self.assertLessEqual(sum(m.count for m in moves),20)
 def test_arrival_profile_excludes_busy_time(self):
  demand=np.ones((4,1))*10;served,rate=coverage(demand,np.array([[0],[0],[1],[1]]),900,900)
  self.assertEqual(served[0],2);self.assertEqual(rate[0],.05)
 def test_zero_demand_not_unserved(self):
  served,rate=coverage(np.zeros((4,2)),np.zeros((4,2)),900,900)
  self.assertEqual(rate.tolist(),[1,1]);self.assertEqual(served.sum(),0)
 def test_no_arcs_no_fair_transfer(self):
  args=list(self.args());args[1]=np.full((2,2),np.inf);moves,diag=decide(*args)
  self.assertEqual(moves,[])
 def test_request_units_not_vehicle_counts(self):
  args=self.args();_,diag=decide(*args)
  self.assertEqual(diag[1]['forecast_hour_requests'],20)
 def test_bad_guardrail_rejected(self):
  with self.assertRaises(ValueError):decide(*self.args(),max_donor_drop=-.1)
if __name__=='__main__':unittest.main()
