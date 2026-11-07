"""Read specified v2 evidence only; no GPU calls, candidate imports, or writes."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
base = 'runs/preflight-sum-20261108-a1/'
evidence = base + 'harness-result-v2.evidence/'
paths = [
    'runs/jobs/preflight-sum-a1-v2/state.json',
    'runs/jobs/preflight-sum-a1-v2/stdout.log',
    'runs/jobs/preflight-sum-a1-v2/stderr.log',
    base + 'harness-result-v2.json', base + 'evaluation_metadata_v2.json',
    evidence + 'gpu-identity.xml', evidence + 'eager.inputs/launch.json',
    evidence + 'eager.inputs/request.json', evidence + 'eager/stderr.log',
    evidence + 'eager/stdout.log', evidence + 'eager/mountinfo.txt',
]
files = {}
for name in paths:
    path = root / name
    if not path.is_file():
        files[name] = {'present': False}
        continue
    data = path.read_bytes()
    files[name] = {'present': True, 'sha256': hashlib.sha256(data).hexdigest(),
                   'text': data.decode('utf-8')}
source_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in [root / 'harness/sandbox.py', root / 'harness/evaluate.py',
                              root / 'harness/worker.py', root / 'harness/contract.py',
                              root / 'harness/contract.json']}
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(),
                  'files': files, 'current_source_hashes': source_hashes,
                  'eager_artifacts': sorted(path.name for path in (root / evidence / 'eager').iterdir())},
                 indent=2))
