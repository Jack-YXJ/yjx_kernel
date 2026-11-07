"""Read-only remote evidence collector; no torch, candidate imports, or writes."""
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
paths = [
    'runs/jobs/preflight-sum-a1-v1/state.json',
    'runs/jobs/preflight-sum-a1-v1/stdout.log',
    'runs/jobs/preflight-sum-a1-v1/stderr.log',
    'runs/preflight-sum-20261108-a1/harness-result-v1.json',
    'runs/preflight-sum-20261108-a1/evaluation_metadata_v1.json',
]
files = {}
for name in paths:
    data = (root / name).read_bytes()
    files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}

commands = [
    ['git', '-C', str(root), 'rev-parse', 'HEAD'],
    ['nvidia-smi', '-i', '0', '--query-gpu=index,uuid,minor_number,name,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv,noheader'],
    ['nvidia-smi', '-i', '0', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv,noheader'],
    ['nvidia-smi', '-i', '0', '-q', '-x'],
]
observations = []
for command in commands:
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    entry = {'command': command, 'returncode': result.returncode, 'stderr': result.stderr}
    if command[-2:] == ['-q', '-x'] and result.returncode == 0:
        document = ET.fromstring(result.stdout)
        entry['gpus'] = [{'uuid': gpu.findtext('uuid'), 'minor_number': gpu.findtext('minor_number'),
                          'name': gpu.findtext('product_name')} for gpu in document.findall('gpu')]
    else:
        entry['stdout'] = result.stdout
    observations.append(entry)
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(),
                  'files': files, 'observations': observations}, indent=2))
