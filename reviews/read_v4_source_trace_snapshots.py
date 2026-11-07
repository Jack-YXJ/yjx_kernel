"""Read exact source/trace snapshots for offline review only."""
import hashlib
import json
from pathlib import Path
root = Path('/data/weiruiyang2024/yjx_kernel/runs/preflight-sum-20261108-a1/harness-result-v4.evidence')
names = ['candidate.py', 'reference.py', 'candidate_0/r0_case0.trace.json', 'candidate_0/r0_case1.trace.json']
files = {}
for name in names:
    data = (root / name).read_bytes()
    files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}
print(json.dumps(files, indent=2))
