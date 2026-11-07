"""Read pinned input-generation source evidence; no torch/GPU imports or writes."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024')
names = [
    'yjx_kernel/vendor/sources.json',
    'starmind/baseline/kernelbench/evaluate.py',
    'starmind/baseline/kernelbench/task.py',
    'starmind/baseline/execution.py',
    'starmind/third_party/KernelBench/src/kernelbench/eval.py',
    'starmind/third_party/KernelBench/KernelBench/level1/47_Sum_reduction_over_a_dimension.py',
]
files = {}
for name in names:
    path = root / name
    if not path.is_file():
        files[name] = {'present': False}
        continue
    data = path.read_bytes()
    files[name] = {'present': True, 'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}
heads = {}
for name in ('starmind', 'starmind/third_party/KernelBench'):
    result = subprocess.run(['git', '-C', str(root / name), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    heads[name] = result.stdout.strip()
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'files': files, 'heads': heads}, indent=2))
