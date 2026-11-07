"""Read v4 saved output tensors on CPU; no CUDA calls or candidate execution."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import torch

torch.set_num_threads(1)
root = Path('/data/weiruiyang2024/yjx_kernel/runs/preflight-sum-20261108-a1/harness-result-v4.evidence')
rows = {}
for worker in ('eager', 'compile', 'candidate_0', 'candidate_1'):
    rows[worker] = []
    request_path = root / (worker + '.inputs') / 'request.json'
    if not request_path.is_file():
        continue
    request = json.loads(request_path.read_text())
    cases = {case['id']: case for case in request['cases']}
    cases['post_timing'] = request['timing_case']
    for path in sorted((root / worker).glob('*.pt')):
        case = cases[path.stem]
        output = torch.load(path, map_location='cpu', weights_only=True)
        expected_path = root / 'eager' / (case['id'] + '.pt')
        expected = torch.load(expected_path, map_location='cpu', weights_only=True)
        same_meta = output.dtype == expected.dtype and output.shape == expected.shape
        finite = bool(torch.isfinite(output).all().item())
        rows[worker].append({'name': path.name, 'case_id': case['id'], 'device': str(output.device),
                             'shape': list(output.shape), 'dtype': str(output.dtype), 'finite': finite,
                             'shape_matches_plan': list(output.shape) == [case['shape'][0], 1, case['shape'][2]],
                             'matches_eager_atol_rtol_1e4': same_meta and finite and bool(torch.allclose(output, expected, atol=1e-4, rtol=1e-4)),
                             'bitwise_equal_eager': same_meta and bool(torch.equal(output, expected)),
                             'max_abs_difference_from_eager': float((output-expected).abs().max().item()) if same_meta else None,
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'saved tensors CPU-only comparison',
                  'atol': 1e-4, 'rtol': 1e-4, 'outputs': rows}, indent=2))
