"""Read-only verifier probe, streamed to ssh MyProject python3 -B -.

No candidate imports, torch, GPU, model, credential reads, or filesystem writes.
Stdout is evidence only. Exact source and record allowlists are intentional.
"""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/data/weiruiyang2024/starmind').resolve()
BATCH = ROOT / 'runs/baseline1/baseline1_off_20261107'
CASES = (
    ('L1_P47', '291671d79855b904', 'gateway-521a8459137945ad9400a7c6f7accc5b',
     'kernel-c246a902a6ef5cf0baaaf2d4280e3eff',
     '5019c4b1e2dc0195e5ced3c00756fa7da6237b393136764d24960b0c2192cd47'),
    ('L1_P48', '92e66956f23a6ebd', 'gateway-55a570aff5e34ec4a3646ad0bbfd24e6',
     'kernel-6622f9d5f6bd59e28260ddc6f51d3d3b',
     '2ab9604e400ce1f4986cc1e57d02fdf2889c5907d50a430018ea0741cf2a35bb'),
    ('L1_P49', '7d0a36f1ed224164', 'gateway-d49de66fe881458b9f2ab6fedecce4da',
     'kernel-de848149a9845547ae290b5499da4200',
     '997b3c02a8103d91ec81084b1188b0cb14d85b4dc9d495547e780ca2580a10f9'),
)
ALLOWED = {BATCH / 'manifest.json'}
for task, scope, record, kernel, _ in CASES:
    task_root = BATCH / task
    measurement_root = task_root / '.atrex-supervisor-runtime' / scope / 'measurements'
    ALLOWED.update((task_root / 'workspace/kernel.py', task_root / 'reference.py',
                    task_root / 'result.json', measurement_root / 'records' / record / 'record.json',
                    measurement_root / 'kernels' / kernel / 'kernel.py'))


def read(path):
    if path not in ALLOWED:
        raise ValueError('Path not allowlisted')
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ROOT) or resolved.name in {'pass.txt', 'identity.key', 'auth.json'}:
        raise ValueError('Invalid resolved path')
    raw = resolved.read_bytes()
    return raw, {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def read_json(path):
    raw, meta = read(path)
    return json.loads(raw), meta


def snippets(source):
    lines = source.splitlines()
    ranges = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
            'forward', '_sum_reduce_dim', 'get_inputs', 'get_init_inputs'
        }:
            ranges.append((node.lineno, node.end_lineno))
    return [{'line': number, 'text': lines[number - 1]}
            for start, end in sorted(ranges) for number in range(start, end + 1)]


manifest, manifest_meta = read_json(BATCH / 'manifest.json')
head = subprocess.check_output(
    ['git', '--no-optional-locks', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
out = {'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'starmind_head': head,
       'method': 'Read-only source/JSON/hash inspection. No candidate execution or signature verification.',
       'manifest': manifest_meta,
       'config': {key: manifest['config'].get(key) for key in
                  ('warmup', 'timing_trials', 'token_budget', 'precision', 'seed', 'model', 'thinking')},
       'tasks': []}
for task, scope, record_id, kernel_id, expected in CASES:
    task_root = BATCH / task
    measurements = task_root / '.atrex-supervisor-runtime' / scope / 'measurements'
    raw, final_meta = read(task_root / 'workspace/kernel.py')
    archived_raw, archive_meta = read(measurements / 'kernels' / kernel_id / 'kernel.py')
    record, record_meta = read_json(measurements / 'records' / record_id / 'record.json')
    result, result_meta = read_json(task_root / 'result.json')
    reference_raw, reference_meta = read(task_root / 'reference.py')
    measured = record['response']['agent_result']['result']['candidate']
    links = {
        'matches_scout_source_hash': final_meta['sha256'] == expected,
        'workspace_equals_archive_bytes': raw == archived_raw,
        'record_kernel_id_matches': record['kernels']['candidate']['kernel_id'] == kernel_id,
        'record_artifact_hash_matches': record['kernels']['candidate']['kernel_artifact_digest'] == 'sha256:' + final_meta['sha256'],
        'measurement_hash_matches': measured['candidate_sha256'] == final_meta['sha256'],
        'promotion_record_matches': result['last_promotion']['gateway_record_id'] == record_id,
    }
    out['tasks'].append({
        'task_id': task, 'final_source': final_meta, 'archived_source': archive_meta,
        'record': record_meta, 'result': result_meta, 'reference': reference_meta,
        'links': links, 'source_snippets': snippets(raw.decode('utf-8')),
        'reference_source': [{'line': i, 'text': line}
                             for i, line in enumerate(reference_raw.decode('utf-8').splitlines(), 1)],
        'recorded_status': result['status'], 'recorded_outcome': result['optimization_outcome'],
        'recorded_promotion': {key: result['last_promotion'].get(key) for key in
                               ('gate', 'candidate_commit', 'promotion_commit', 'gateway_record_id')},
        'recorded_measurement': {key: measured.get(key) for key in
                                 ('correct', 'correctness_passed', 'correctness_total', 'contract')},
    })
print(json.dumps(out, ensure_ascii=True, indent=2, allow_nan=False))
