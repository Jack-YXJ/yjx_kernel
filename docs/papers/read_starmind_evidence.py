"""Read-only evidence collector. Stream to `ssh MyProject python3 -B -`.

Uses only the standard library, imports no project modules, starts no workload,
opens no credential/authentication files, and writes only JSON to stdout.
"""
import ast
import hashlib
import json
import statistics
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data/weiruiyang2024/starmind')
BATCH = ROOT / 'runs/baseline1/baseline1_off_20261107'
CONFIG_FIELDS = (
    'tasks', 'episodes', 'token_budget', 'seed', 'precision',
    'correctness_trials', 'warmup', 'timing_trials', 'discard_first',
    'profiling_enabled', 'verify_repeats', 'provider', 'model', 'thinking',
    'node', 'pi_package',
)


def checked(path):
    path = path.resolve(strict=True)
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f'Path escapes approved source: {path}')
    forbidden = {'pass.txt', 'auth.json', 'identity.key', '.obsidian', '.claudian'}
    if forbidden.intersection(path.parts) or any(
        term in path.name.lower() for term in ('api-key', 'credential', 'password')
    ):
        raise ValueError('Credential or excluded path requested')
    return path


def read_bytes(path):
    return checked(path).read_bytes()


def read_json(path):
    return json.loads(read_bytes(path))


def metadata(path):
    path = checked(path)
    return {
        'path': str(path.relative_to(ROOT)),
        'sha256': hashlib.sha256(read_bytes(path)).hexdigest(),
        'bytes': path.stat().st_size,
    }


def git_head(directory):
    result = subprocess.run(
        ['git', '--no-optional-locks', '-C', str(directory), 'rev-parse', 'HEAD'],
        check=True, text=True, capture_output=True,
    )
    return result.stdout.strip()


def source_excerpt(path, start, end):
    lines = read_bytes(path).decode('utf-8').splitlines()
    return [{'line': i + 1, 'text': lines[i]}
            for i in range(start - 1, min(end, len(lines)))]


def torch_calls(path):
    source = read_bytes(path).decode('utf-8')
    rows = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'torch'):
            continue
        op = node.func.attr
        category = ('operator_fallback' if op in {'sum', 'mean', 'max'} else
                    'allocation_or_initialization' if op in {'empty', 'zeros', 'full'}
                    else 'other_torch_call')
        rows.append({'line': node.lineno, 'operator': 'torch.' + op,
                     'classification': category,
                     'source': ast.get_source_segment(source, node)})
    return sorted(rows, key=lambda row: row['line'])


def measure_summary(value):
    names = ('correct', 'correctness_passed', 'correctness_total',
             'candidate_sha256', 'contract', 'latency_us_geomean',
             'latency_us_arith_mean', 'speedup_vs_ref_geomean',
             'reference_runtime_stats', 'reason', 'timing_stats_unit')
    return {name: value.get(name) for name in names}


def model_label(value):
    if isinstance(value, str) or value is None:
        return str(value)
    if isinstance(value, dict):
        return json.dumps({k: value.get(k) for k in ('provider', 'id', 'name')}, sort_keys=True)
    return type(value).__name__


manifest = read_json(BATCH / 'manifest.json')
output = {
    'observed_at_utc': datetime.now(timezone.utc).isoformat(),
    'root': str(ROOT), 'batch': str(BATCH.relative_to(ROOT)),
    'collection': 'Read-only JSON/source inspection; no model calls or GPU execution.',
    'limitations': [
        'No independent GPU re-evaluation.',
        'Measurement signatures were not cryptographically verified: identity.key was not opened.',
        'SHA256/source linkage checks do not prove absence of all runtime misconduct.',
        'Receipt token totals are not verified billed USD costs.',
    ],
    'versions': {name: git_head(ROOT / subdir) for name, subdir in (
        ('starmind', '.'), ('atrex', 'third_party/atrex-kernel-agent'),
        ('kernelbench', 'third_party/KernelBench'))},
    'manifest': metadata(BATCH / 'manifest.json'),
    'config': {k: manifest['config'].get(k) for k in CONFIG_FIELDS},
    'resources': manifest['resources'], 'experience': manifest.get('experience'),
    'batch_result': metadata(BATCH / 'result.json'),
    'batch_status': read_json(BATCH / 'result.json').get('status'),
    'source_drift': [], 'tasks': [], 'documents': [],
}
environment = read_bytes(BATCH / 'environment.md').decode('utf-8')
output['recorded_environment'] = json.loads(environment.split('```json\n', 1)[1].split('```', 1)[0])
output['environment_artifact'] = metadata(BATCH / 'environment.md')
for rel, expected in manifest['source_sha256'].items():
    current = metadata(ROOT / rel)
    if current['sha256'] != expected:
        output['source_drift'].append({**current, 'run_sha256': expected})

excerpt_ranges = {'L1_P47': (150, 170), 'L1_P48': (90, 104), 'L1_P49': (158, 177)}
for task_id in ('L1_P47', 'L1_P48', 'L1_P49'):
    task_root = BATCH / task_id
    result = read_json(task_root / 'result.json')
    budget = read_json(task_root / 'budget.json')
    receipts = budget['receipts']
    item = {
        'task_id': task_id, 'result_artifact': metadata(task_root / 'result.json'),
        'status': result['status'], 'stop_reason': result['stop_reason'],
        'episodes': result['episodes'], 'promotions': result['promotions'],
        'optimization_outcome': result['optimization_outcome'],
        'last_attempt': result['last_attempt'], 'last_promotion': result['last_promotion'],
        'budget': {k: budget.get(k) for k in ('limit', 'total', 'unknown', 'overshoot', 'inflight')},
        'budget_artifact': metadata(task_root / 'budget.json'),
        'receipt_count': len(receipts),
        'receipt_total_sum': sum(row['total'] for row in receipts if row['total'] is not None),
        'receipt_models': dict(Counter(model_label(row.get('model')) for row in receipts)),
        'receipt_reasons': dict(Counter(row.get('reason') for row in receipts)),
        'reference': metadata(task_root / 'reference.py'),
        'final_source': metadata(task_root / 'workspace/kernel.py'),
        'torch_calls': torch_calls(task_root / 'workspace/kernel.py'),
        'fallback_context': source_excerpt(task_root / 'workspace/kernel.py', *excerpt_ranges[task_id]),
        'worker_status_counts': {}, 'journals': [],
        'learning_artifacts': [str(p.relative_to(ROOT)) for p in sorted((task_root / 'learning').glob('*'))],
    }
    for kind in ('evaluations', 'profiles'):
        item['worker_status_counts'][kind] = dict(Counter(
            read_json(p).get('status', 'unknown')
            for p in (task_root / 'execution' / kind).glob('*/status.json')))
    scopes = list(task_root.glob('.atrex-supervisor-runtime/*'))
    rid = result['last_promotion']['gateway_record_id']
    record_paths = [s / 'measurements/records' / rid / 'record.json' for s in scopes]
    record_paths = [p for p in record_paths if p.is_file()]
    if len(record_paths) != 1:
        raise ValueError(f'Expected unique final measurement for {task_id}: {record_paths}')
    record_path = record_paths[0]
    record = read_json(record_path)
    item['last_record'] = metadata(record_path)
    item['last_record'].update({
        'created_at': record['created_at'], 'operation': record['operation'],
        'gateway_record_id': rid, 'kernels': record['kernels'],
        'exit_code': record['response'].get('exit_code'),
    })
    measured = record['response']['agent_result']['result']
    item['measurement'] = {side: measure_summary(measured[side]) for side in ('baseline', 'candidate')}
    item['measurement']['comparison'] = measured['comparison']
    item['measurement']['speedup_vs_incumbent'] = measured['speedup']
    item['measurement']['correct'] = measured['correct']
    kernel_id = record['kernels']['candidate']['kernel_id']
    sealed_kernel = record_path.parents[2] / 'kernels' / kernel_id / 'kernel.py'
    item['archived_candidate'] = metadata(sealed_kernel)
    item['source_digest_matches_record'] = (
        item['final_source']['sha256'] == item['archived_candidate']['sha256'] ==
        record['kernels']['candidate']['kernel_artifact_digest'].removeprefix('sha256:') ==
        measured['candidate']['candidate_sha256'])
    samples = []
    for line in record['response'].get('stdout', '').splitlines():
        if line.startswith('[sandbox] ABBA_JSON='):
            abba = json.loads(line.split('=', 1)[1])
            for entry in abba.get('measurements', []):
                values = entry['result'].get('timing_samples_ms', [])
                samples.append({
                    'revision': entry['revision'], 'repeat': entry['repeat'],
                    'correct': entry['result'].get('correct'),
                    'correctness_passed': entry['result'].get('correctness_passed'),
                    'correctness_total': entry['result'].get('correctness_total'),
                    'sample_count': len(values),
                    'sample_mean_ms': statistics.fmean(values) if values else None,
                    'sample_median_ms': statistics.median(values) if values else None,
                })
    item['abba_samples_summary'] = samples
    for scope in scopes:
        for path in sorted(scope.glob('journals/episodes/*/journal.json')):
            journal = read_json(path)
            item['journals'].append({
                **metadata(path),
                **{k: journal.get(k) for k in ('episode', 'state', 'candidate_commit',
                   'candidate_kernel_digest', 'acceptance_checks', 'finalized_at')},
            })
    output['tasks'].append(item)

for rel in ('docs/memory/state.md', 'docs/基线实验1/README.md',
            'docs/经验实验1/怎么实验.md', 'docs/经验机制/接入流程.md',
            'baseline/kernelbench/evaluate.py', 'baseline/light.py',
            'baseline/run.py', 'baseline/pi/budget.mjs',
            'baseline/experience/archive.py', 'baseline/experience/schema.py',
            'baseline/experience/__init__.py', 'baseline/experience/extract.py'):
    output['documents'].append(metadata(ROOT / rel))
output['current_chain_learning_artifacts'] = [str(p.relative_to(ROOT))
    for pattern in ('*/*/learning/publish.json', '*/*/learning/snapshot.json', '*/*/learning/extraction.json')
    for p in sorted((ROOT / 'runs/baseline1').glob(pattern))]
output['total_confirmed_tokens'] = sum(t['budget']['total'] for t in output['tasks'])
output['total_receipts'] = sum(t['receipt_count'] for t in output['tasks'])
print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
