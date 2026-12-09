"""Exact integer transport formulation used by FleetPy PavoneFCV2, via HiGHS."""
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


def solve_transport(zones, costs, excess, targets, idle, time_limit=30):
    zones=tuple(zones); n=len(zones)
    arcs=[(i,j) for i in range(n) for j in range(n) if i!=j and np.isfinite(costs[i,j])]
    if not arcs:
        feasible=all(excess[z]+1e-7>=targets[z] for z in zones)
        return np.zeros((n,n),dtype=int),dict(status='optimal' if feasible else 'infeasible',objective=0.0 if feasible else None,message='No transport arcs')
    row=[];col=[];values=[]
    for k,(i,j) in enumerate(arcs):
        row.extend([i,j,n+i]);col.extend([k,k,k]);values.extend([-1,1,1])
    matrix=coo_matrix((values,(row,col)),shape=(2*n,len(arcs))).tocsc()
    lower=np.r_[[targets[z]-excess[z] for z in zones],np.zeros(n)]
    upper=np.r_[np.full(n,np.inf),[idle[z] for z in zones]]
    result=milp(np.array([costs[i,j] for i,j in arcs]),integrality=np.ones(len(arcs)),bounds=Bounds(0,np.inf),constraints=LinearConstraint(matrix,lower,upper),options={'time_limit':time_limit,'mip_rel_gap':0.0})
    status={0:'optimal',1:'limit',2:'infeasible',3:'unbounded',4:'error'}.get(result.status,'error')
    flows=np.zeros((n,n),dtype=int)
    if status=='optimal':
        x=np.rint(result.x)
        if np.max(np.abs(result.x-x))>1e-5 or (matrix@x<lower-1e-6).any() or (matrix@x>upper+1e-6).any():
            raise RuntimeError('HiGHS returned an invalid integer transport solution')
        for (i,j),value in zip(arcs,x):flows[i,j]=int(value)
    elif status not in ['infeasible','limit']:
        raise RuntimeError(f'HiGHS {status}: {result.message}')
    return flows,dict(status=status,objective=float(result.fun) if status=='optimal' else None,message=result.message)
