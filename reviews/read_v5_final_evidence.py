"""Read final v5 files and hashes only; no GPU/model/profiler execution."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
base = root/'runs/preflight-sum-20261108-a1'
ev = base/'harness-result-v5.evidence'
job = root/'runs/jobs/preflight-sum-a1-v5'
state = json.loads((job/'state.json').read_text())
if state['status'] == 'running':
    raise RuntimeError('Existing v5 is still running; final evidence not yet ready')
paths = [job/name for name in ('state.json','stdout.log','stderr.log')]
paths += [base/'harness-result-v5.json',base/'evaluation_metadata_v5.json',ev/'contract.json',ev/'gpu-identity.xml']
for role in ('eager','compile','candidate_0','candidate_1'):
    paths += [ev/role/name for name in ('worker.json','failure.json','stdout.log','stderr.log','mountinfo.txt','full.trace.json')]
    paths += [ev/(role+'.inputs')/name for name in ('request.json','launch.json')]
    paths += list((ev/role).glob('r*_case*.trace.json'))
files = {}
for path in paths:
    name = str(path.relative_to(root))
    if not path.is_file():
        files[name] = {'present': False}
        continue
    data = path.read_bytes()
    files[name] = {'present': True,'size': len(data),'sha256': hashlib.sha256(data).hexdigest(),'text': data.decode('utf-8')}
artifacts = {}
for path in [ev/'candidate.py',ev/'reference.py',*ev.glob('*/*.pt')]:
    data = path.read_bytes()
    artifacts[str(path.relative_to(root))] = {'size': len(data),'sha256': hashlib.sha256(data).hexdigest()}
result = json.loads((base/'harness-result-v5.json').read_text())
pids = [state['wrapper_pid'],state['child_pid']]+[w['launcher_pid'] for w in result.get('workers',{}).values()]
process = subprocess.run(['ps','-p',','.join(map(str,pids)),'-o','pid=,ppid=,stat=,comm='],capture_output=True,text=True,timeout=10)
print(json.dumps({'observed_at_utc':datetime.now(timezone.utc).isoformat(),'files':files,'artifact_hashes':artifacts,
                  'process_snapshot':{'pids':pids,'returncode':process.returncode,'stdout':process.stdout,'stderr':process.stderr}},indent=2))
