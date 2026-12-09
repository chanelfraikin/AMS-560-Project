"""Check exact transport feasibility and optimality without a commercial solver."""
import sys,unittest,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'FleetPy'))
from src.fleetctrl.repositioning.pavone_highs_solver import solve_transport

class TransportTests(unittest.TestCase):
 def test_global_optimum_matches_enumeration(self):
  zones=[0,1,2];cost=np.array([[0,1,8],[1,0,2],[8,2,0]],float);excess={0:2,1:0,2:-2};target=dict.fromkeys(zones,0);idle={0:2,1:1,2:0}
  flow,info=solve_transport(zones,cost,excess,target,idle)
  feasible=[];arcs=[(i,j) for i in zones for j in zones if i!=j]
  for values in itertools.product(range(3),repeat=6):
   f=np.zeros((3,3),int)
   for (i,j),v in zip(arcs,values):f[i,j]=v
   if all(f[i].sum()<=idle[i] and excess[i]+f[:,i].sum()-f[i].sum()>=0 for i in zones):feasible.append((f*cost).sum())
  self.assertEqual(info['status'],'optimal');self.assertAlmostEqual(info['objective'],min(feasible));self.assertEqual(int(flow.sum(axis=0)[2]),2)
 def test_fractional_deficits_can_be_infeasible(self):
  f,info=solve_transport([0,1,2],np.ones((3,3)),{0:1,1:-.5,2:-.5},{0:0,1:0,2:0},{0:1,1:0,2:0})
  self.assertEqual(info['status'],'infeasible');self.assertEqual(f.sum(),0)
 def test_no_need_no_movement(self):
  f,info=solve_transport([0,1],np.ones((2,2)),{0:2,1:2},{0:1,1:1},{0:2,1:2})
  self.assertEqual(info['status'],'optimal');self.assertEqual(f.sum(),0)
 def test_idle_cap_not_future_excess(self):
  f,info=solve_transport([0,1],np.ones((2,2)),{0:5,1:-3},{0:0,1:0},{0:2,1:0})
  self.assertEqual(info['status'],'infeasible')
if __name__=='__main__':unittest.main()
