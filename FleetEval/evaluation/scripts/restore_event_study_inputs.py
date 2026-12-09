"""Restore ignored event-demand files and study links from committed event rows.

Requires the original Manhattan network, zone, vehicle and base-demand assets;
see RUNNING_TESTS.md. Existing demand files must match recorded hashes and are
never overwritten. Run from any working directory with the FleetPy environment.
"""
from pathlib import Path
import hashlib,io,json
import pandas as pd

EVALUATION=Path(__file__).resolve().parents[1]
FLEETPY=EVALUATION.parent/'FleetPy'
DEMAND=FLEETPY/'data/demand/Manhattan_2018/matched/Manhattan_2019_corrected'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    for study_name,manifest_name in [('event_stress_tests','events/demand_manifest.json'),('surge_policy_comparison','events/manifest.json')]:
        study=EVALUATION/'studies'/study_name;manifest=json.loads((study/manifest_name).read_text())
        base_name=manifest.get('base_request_file') or manifest['config']['base_request_file']
        base_path=DEMAND/base_name
        if not base_path.exists():raise FileNotFoundError(f'Install original base demand first: {base_path}; see RUNNING_TESTS.md')
        if digest(base_path)!=manifest['base_sha256']:raise ValueError(f'Base demand hash mismatch: {base_path}')
        base=pd.read_csv(base_path)
        for case in manifest.get('cases',manifest.get('scenarios',[])):
            target=DEMAND/case['request_file'];expected=case.get('source_sha256') or case['request_sha256']
            if target.exists():
                if digest(target)!=expected:raise ValueError(f'Existing event demand differs; refusing overwrite: {target}')
                print(f'Verified {target.name}');continue
            added=study/case.get('added_requests_file',f'events/{case["key"]}_added_requests.csv')
            events=pd.read_csv(added);joined=pd.concat([base,events],ignore_index=True)
            if not joined.request_id.is_unique:raise ValueError(f'Duplicate request IDs: {added}')
            output=io.StringIO();joined.to_csv(output,index=False,lineterminator='\n');content=output.getvalue().encode('utf-8')
            if hashlib.sha256(content).hexdigest()!=expected:raise ValueError(f'Reconstructed event hash mismatch: {target}')
            with target.open('xb') as stream:stream.write(content)
            print(f'Restored {target.name}')
    for name in ['tuning_and_calibration','event_stress_tests','midtown_surge_target','surge_policy_comparison']:
        target=EVALUATION/'studies'/name;link=FLEETPY/'studies'/name
        if link.exists() or link.is_symlink():
            if link.resolve()!=target.resolve():raise ValueError(f'Existing study path points elsewhere: {link}')
        else:link.symlink_to(Path('../../evaluation/studies')/name,target_is_directory=True)
        print(f'Verified study link {name}')

if __name__=='__main__':main()
