import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'FleetPy'))
from src.fleetctrl.repositioning.responsive_policy import allocate_targets,decide

class ResponsiveTests(unittest.TestCase):
 def test_budget_and_integer_targets(self):
  targets,_=allocate_targets([0,1,2],[[100,200,300],[400,200,100]],40)
  self.assertEqual(targets.sum(),40);self.assertTrue((targets>=0).all())
 def test_light_demand_does_not_distribute_all_fleet(self):
  targets,_=allocate_targets([0,1],[[1,0]],100)
  self.assertEqual(targets.tolist(),[1,0])
 def test_big_shortage_precedes_shorter_arc(self):
  tt=np.array([[0,10,200],[10,0,10],[200,10,0]])
  moves,diag=decide([0,1,2],tt,{0:10,1:0,2:0},{0:10,1:0,2:0},{0:10,1:0,2:0},[[1,1,1],[1,10,30]])
  self.assertEqual(moves[0].destination_zone,2)
  self.assertLessEqual(sum(m.count for m in moves),9)
  self.assertTrue(any(x['remaining_shortage']>0 for x in diag))
 def test_local_reserve_and_idle_caps(self):
  moves,_=decide([0,1],[[0,100],[100,0]],{0:3,1:0},{0:10,1:0},{0:10,1:0},[[18,0],[0,100]],reserve_fraction=.5)
  self.assertLessEqual(sum(m.count for m in moves),1)
 def test_peak_deadline_excludes_late_move(self):
  moves,_=decide([0,1],[[0,600],[600,0]],{0:10,1:0},{0:10,1:0},{0:10,1:0},[[0,100]],reserve_fraction=0)
  self.assertEqual(moves,[])
 def test_future_peak_allows_early_move(self):
  moves,_=decide([0,1],[[0,600],[600,0]],{0:10,1:0},{0:10,1:0},{0:10,1:0},[[0,0],[0,100]],reserve_fraction=0)
  self.assertGreater(sum(m.count for m in moves),0)
 def test_zero_demand_no_moves(self):
  moves,_=decide([0,1],[[0,100],[100,0]],{0:10,1:0},{0:10,1:0},{0:10,1:0},[[0,0]])
  self.assertEqual(moves,[])
 def test_no_relay_or_extra_vehicles(self):
  moves,_=decide([0,1,2],np.ones((3,3)),{0:4,1:0,2:0},{0:4,1:0,2:0},{0:4,1:0,2:0},[[0,1,1],[0,10,100]],reserve_fraction=0)
  self.assertTrue(all(m.origin_zone==0 for m in moves));self.assertLessEqual(sum(m.count for m in moves),4)
if __name__=='__main__':unittest.main()
