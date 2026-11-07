"""Read saved eager tensors on CPU only; no candidate imports or CUDA calls."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel')
base = root / 'runs/preflight-sum-20261108-a1/harness-result-v3.evidence'
sources = [
    (Path('/data/weiruiyang2024/tools/uv-python/cpython-3.12.14-linux-x86_64-gnu/lib/python3.12/getpass.py'), 150, 171),
    (Path('/data/weiruiyang2024/starmind/.venv/lib/python3.12/site-packages/torch/_inductor/runtime/cache_dir_utils.py'), 1, 45),
    (Path('/data/weiruiyang2024/starmind/.venv/lib/python3.12/site-packages/torch/_inductor/codecache.py'), 2554, 2565),
]
snippets = []
for path, first, last in sources:
    data = path.read_bytes()
    snippets.append({'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(),
                     'first_line': first, 'lines': data.decode('utf-8').splitlines()[first-1:last]})

import torch
torch.set_num_threads(1)
request = json.loads((base / 'eager.inputs/request.json').read_text())
rows = []
for case in request['cases']:
    path = base / 'eager' / (case['id'] + '.pt')
    output = torch.load(path, map_location='cpu', weights_only=True)
    expected_shape = [case['shape'][0], 1, case['shape'][2]]
    rows.append({'id': case['id'], 'device': str(output.device), 'dtype': str(output.dtype),
                 'shape': list(output.shape), 'shape_matches': list(output.shape) == expected_shape,
                 'finite': bool(torch.isfinite(output).all().item()),
                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
first = torch.load(base / 'eager/r0_case0.pt', map_location='cpu', weights_only=True)
post = torch.load(base / 'eager/post_timing.pt', map_location='cpu', weights_only=True)
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'saved tensors read on CPU only',
                  'cases': rows, 'post_timing': {'dtype': str(post.dtype), 'shape': list(post.shape),
                  'finite': bool(torch.isfinite(post).all().item()),
                  'bitwise_equal_first': bool(torch.equal(first, post)),
                  'allclose_at_fixed_tolerance': bool(torch.allclose(first, post, atol=1e-4, rtol=1e-4))},
                  'dependency_source_snippets': snippets}, indent=2))
