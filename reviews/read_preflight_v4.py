"""Read existing v4 evidence only; no GPU/model/profiler execution or writes."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
base = 'runs/preflight-sum-20261108-a1/'
ev = base + 'harness-result-v4.evidence/'
paths = ['runs/jobs/preflight-sum-a1-v4/' + name for name in ('state.json', 'stdout.log', 'stderr.log')]
paths += [base + 'harness-result-v4.json', base + 'evaluation_metadata_v4.json', ev + 'contract.json', ev + 'gpu-identity.xml']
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
traces = {}
for worker in ('eager', 'compile', 'candidate_0', 'candidate_1'):
    directory = root / ev / worker
    artifacts[worker] = []
    traces[worker] = []
    if not directory.is_dir():
        continue
    for path in sorted(directory.glob('*.pt')):
        artifacts[worker].append({'name': path.name, 'size': path.stat().st_size,
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    for path in sorted(directory.glob('*.trace.json')):
        data = path.read_bytes()
        trace = json.loads(data)
        events = trace.get('traceEvents', [])
        kernels = [event for event in events if event.get('cat') == 'kernel']
        forbidden = [event.get('name', '') for event in events
                     if any(token in str(event.get('name', '')).lower()
                            for token in ('cublas', 'cudnn', 'aten::sum', 'aten::mean', 'aten::max'))]
        traces[worker].append({'name': path.name, 'sha256': hashlib.sha256(data).hexdigest(),
                               'kernel_count': len(kernels),
                               'streams': sorted({str(event.get('args', {}).get('stream')) for event in kernels}),
                               'kernel_names': sorted({str(event.get('name', '')) for event in kernels}),
                               'forbidden_events': forbidden})
state = json.loads(files['runs/jobs/preflight-sum-a1-v4/state.json']['text'])
pids = [state['wrapper_pid']]
if state.get('child_pid'):
    pids.append(state['child_pid'])
result_file = files[base + 'harness-result-v4.json']
if result_file['present']:
    result = json.loads(result_file['text'])
    pids += [worker['launcher_pid'] for worker in result.get('workers', {}).values()]
process = subprocess.run(['ps', '-p', ','.join(str(pid) for pid in pids), '-o', 'pid=,ppid=,stat=,etime=,comm='],
                         capture_output=True, text=True, timeout=10)
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                  'output_artifacts': artifacts, 'trace_inspections': traces,
                  'process_snapshot': {'pids': pids, 'returncode': process.returncode,
                                       'stdout': process.stdout, 'stderr': process.stderr}}, indent=2))
