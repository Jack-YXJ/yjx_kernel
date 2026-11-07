"""Compact read-only observation of the existing v5 job; no GPU calls."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
base = root/'runs/preflight-sum-20261108-a1'
evidence = base/'harness-result-v5.evidence'
state = json.loads((root/'runs/jobs/preflight-sum-a1-v5/state.json').read_text())
result_path = base/'harness-result-v5.json'
summary = {'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'state': state,
           'result_present': result_path.is_file(), 'workers': {}}
if result_path.is_file():
    result = json.loads(result_path.read_text())
    summary['result'] = {key: result.get(key) for key in
                         ('status','valid','reference_valid','failure','speedup','latency_ms','git_commit')}
for role in ('eager','compile','candidate_0','candidate_1'):
    folder = evidence/role
    item = {'exists': folder.is_dir(), 'outputs': len(list(folder.glob('*.pt'))),
            'case_traces': len([path for path in folder.glob('*.trace.json') if path.name != 'full.trace.json']),
            'full_trace_present': (folder/'full.trace.json').is_file(),
            'worker_result_present': (folder/'worker.json').is_file()}
    if item['worker_result_present']:
        worker = json.loads((folder/'worker.json').read_text())
        item.update(cases=len(worker['cases']), sample_count=len(worker['timing']['samples_ms']),
                    median_ms=worker['timing']['median_ms'], audits=len(worker['audit']))
    if (folder/'failure.json').is_file():
        item['failure'] = json.loads((folder/'failure.json').read_text())
    summary['workers'][role] = item
pids = [str(state['wrapper_pid']), str(state['child_pid'])]
process = subprocess.run(['ps','-p',','.join(pids),'-o','pid=,ppid=,stat=,etime=,comm='],
                         capture_output=True,text=True,timeout=10)
summary['process_snapshot'] = {'returncode': process.returncode, 'stdout': process.stdout, 'stderr': process.stderr}
print(json.dumps(summary,indent=2))
