import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'FleetPy'))
from test_fair_responsive import FairTests
from src.fleetctrl.repositioning.fair_responsive_policy import decide as strict
from src.fleetctrl.repositioning.magnitude_fair_policy import decide as weighted
class MagnitudeTests(unittest.TestCase):
 def test_large_surge_precedes_tiny_pocket(self):
  idle={0:20,1:0,2:0};bins=np.array([[4,4,0],[4,0,0],[4,0,20],[4,0,0]],float);profile=np.array([[20,0,0]]*4,float);args=([0,1,2],np.ones((3,3))*100,idle,idle.copy(),idle.copy(),bins,profile)
  _,a=strict(*args);_,b=weighted(*args)
  self.assertEqual(a[1]['fair_extra_in'],1);self.assertEqual(b[2]['fair_extra_in'],1)
  self.assertEqual(b[0]['projected_service_rate'],1)
 def test_guardrails_preserved(self):
  moves,d=weighted(*FairTests().args());self.assertTrue(all(r['projected_service_rate']>=r['service_floor']-1e-7 for r in d))
  change=np.array([r['projected_served']-r['reference_served'] for r in d]);self.assertGreaterEqual(change.clip(0).sum()+1e-7,2*(-change.clip(max=0)).sum())
if __name__=='__main__':unittest.main()
