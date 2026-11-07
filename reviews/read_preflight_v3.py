"""Read v3 artifacts with standard library only; no GPU/torch/candidate execution."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
base = 'runs/preflight-sum-20261108-a1/'
ev = base + 'harness-result-v3.evidence/'
paths = ['runs/jobs/preflight-sum-a1-v3/' + name for name in
         ('state.json', 'stdout.log', 'stderr.log')]
paths += [base + 'harness-result-v3.json', base + 'evaluation_metadata_v3.json',
          ev + 'gpu-identity.xml', ev + 'contract.json']
for worker in ('eager', 'compile', 'candidate_0', 'candidate_1'):
    paths += [ev + worker + '/' + name for name in ('worker.json', 'stdout.log', 'stderr.log', 'mountinfo.txt')]
    paths += [ev + worker + '.inputs/' + name for name in ('launch.json', 'request.json')]
files = {}
for name in paths:
    path = root / name
    if not path.is_file():
        files[name] = {'present': False}
        continue
    data = path.read_bytes()
    files[name] = {'present': True, 'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}
artifacts = {}
for worker in ('eager', 'compile', 'candidate_0', 'candidate_1'):
    directory = root / ev / worker
    artifacts[worker] = []
    if not directory.is_dir():
        continue
    for path in sorted(directory.glob('*.pt')):
        artifacts[worker].append({'name': path.name, 'size': path.stat().st_size,
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
state = json.loads(files['runs/jobs/preflight-sum-a1-v3/state.json']['text'])
result = json.loads(files[base + 'harness-result-v3.json']['text'])
pids = [state['wrapper_pid'], state['child_pid']]
pids += [worker['launcher_pid'] for worker in result.get('workers', {}).values()]
process = subprocess.run(['ps', '-p', ','.join(str(pid) for pid in pids), '-o', 'pid=,stat=,comm='],
                         capture_output=True, text=True, timeout=10)
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                  'output_artifacts': artifacts, 'process_snapshot': {'pids': pids,
                  'returncode': process.returncode, 'stdout': process.stdout, 'stderr': process.stderr}}, indent=2))
