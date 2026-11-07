"""Collect existing compile probe files only; no GPU or compiler execution."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
names = ['scripts/compile_namespace_probe.py',
         'runs/environment-probes/compile-namespace-v1/summary.json']
names += ['runs/environment-probes/compile-namespace-v1/' + name + '/result.json'
          for name in ('current', 'cache_identity', 'identity_and_runtime_files')]
files = {}
for name in names:
    data = (root / name).read_bytes()
    files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}
hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
          ('harness/sandbox.py', 'harness/contract.py', 'harness/contract.json',
           'harness/worker.py', 'harness/evaluate.py')}
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(),
                  'files': files, 'remote_source_sha256': hashes}, indent=2))
