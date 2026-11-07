"""Collect existing diagnostic results only; never execute the probe."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
names = ['scripts/cuda_namespace_probe.py',
         'runs/environment-probes/cuda-namespace-v1/summary.json',
         'runs/environment-probes/cuda-namespace-v2/summary.json',
         'runs/preflight-sum-20261108-a1/harness-result-v2.json',
         'runs/preflight-sum-20261108-a1/harness-result-v2.evidence/eager.inputs/launch.json',
         'runs/preflight-sum-20261108-a1/harness-result-v2.evidence/eager/stderr.log']
files = {}
for name in names:
    data = (root / name).read_bytes()
    files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'files': files}, indent=2))
