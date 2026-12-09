"""Run three paired configurations sequentially; preserve existing results."""
from pathlib import Path
from run_scenarios import run_scenarios

if __name__=='__main__':
    for policy in ['greedy','reservation5','reservation15']:
        print(f'RUNNING POLICY {policy}',flush=True)
        run_scenarios(f'studies/surge_policy_comparison/scenarios/{policy}.yaml',f'studies/surge_policy_comparison/scenarios/{policy}.csv',n_parallel_sim=1,n_cpu_per_sim=1,evaluate=1,log_level='info',keep_old=True)
        print(f'COMPLETED POLICY {policy}',flush=True)
