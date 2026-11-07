"""Read named NCU/session evidence only; never execute GPU or profiling tools."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
ncu = 'runs/profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1/'
probe = 'runs/environment-probes/profiler-session-v1/'
names = [ncu + name for name in ('state.json', 'profile-result.json', 'all-kernel-metrics.json',
         'metrics-full.csv', 'export.json', 'export-stderr.log', 'ncu-version.json', 'profile-launch.json',
         'frozen-code.json', 'controller.log', 'stdout.log', 'stderr.log', 'worker/profile-boundary.json',
         'worker/mountinfo.txt', 'worker/report/profile.json', 'inputs/request.json',
         'inputs/kernelbench_task.json', 'inputs/contract.json', 'gpu-before.json', 'launch.json')]
names += [probe + 'summary.json']
for mode in ('restart', 'persistent'):
    names += [probe + mode + '/' + name for name in ('result.json', 'stderr.log', 'stdout.log', 'mountinfo.txt')]
    names += [probe + mode + '.inputs/' + name for name in ('launch.json', 'request.json')]
    names += [str(path.relative_to(root)) for path in sorted((root / probe / mode).glob('*.trace.json'))]
    names += [str(path.relative_to(root)) for path in sorted((root / probe / mode).glob('raw-*.json'))]
names += ['harness/trace.py', 'harness/tests/test_trace.py', 'scripts/profiler_session_probe.py']
files = {}
for name in dict.fromkeys(names):
    path = root / name
    if not path.is_file():
        files[name] = {'present': False}
        continue
    data = path.read_bytes()
    files[name] = {'present': True, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                   'text': data.decode('utf-8')}
hash_only = {}
for name in (ncu + 'worker/report/ncu.ncu-rep', ncu + 'kernel.py', ncu + 'reference.py',
             ncu + 'inputs/kernel.py', ncu + 'inputs/reference.py', ncu + 'inputs/ncu_profile.py',
             'harness/worker.py', 'harness/contract.py', 'harness/contract.json'):
    path = root / name
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    hash_only[name] = {'size': path.stat().st_size, 'sha256': hasher.hexdigest()}
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                  'hash_only': hash_only}, indent=2))
