"""Read-only verification, streamed to the project host over SSH.

The program prints JSON to stdout and never writes on the remote host. It checks
the historical CSV against its source files and also inventories newer task
states. It does not rerun candidates or assert that recorded timings generalize.
"""

import collections
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
RUNS = (ROOT / 'runs/integration').resolve()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe(path, root=RUNS):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(root) or path.name == 'pass.txt':
        raise ValueError('path outside permitted evidence tree: ' + str(path))
    return path


def group_summary(rows, key):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    result = {}
    for name, group in sorted(groups.items()):
        measured = [r for r in group if r['state'] == 'completed'
                    and r['selected_candidate_verified'] == 'True'
                    and r['speedup_eager'] and r['speedup_compile']]
        def geomean(field):
            values = [float(row[field]) for row in measured]
            return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None
        result[name] = {
            'completed': sum(r['state'] == 'completed' for r in group),
            'completed_with_selected_evidence': len(measured),
            'eager_geomean_selected': geomean('speedup_eager'),
            'compile_geomean_selected': geomean('speedup_compile'),
            'faster_than_eager': sum(float(r['speedup_eager']) > 1 for r in measured),
            'faster_than_compile': sum(float(r['speedup_compile']) > 1 for r in measured),
        }
    return result


def main():
    anchors = [
        'results/experiments.csv', 'results/matrix-summary.json',
        'results/task-usage.csv', 'results/usage-summary.json',
        'results/memory-coverage-audit.json',
        'reviews/matrix-artifact-audit.json',
        'reviews/matrix-saved-output-recheck.json',
        'runs/preflight-sum-20261108-a1/harness-result-v5.json',
        'runs/preflight-sum-20261108-a1/harness-result-gpu-v2.json',
    ]
    hashes = {name: digest(ROOT / name) for name in anchors}
    with (ROOT / 'results/experiments.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    matrix = [r for r in rows if r['run_id'].startswith('matrix-v1-')]
    errors, checks = [], []
    for row in rows:
        identifier = row['run_id']
        check = {'run_id': identifier, 'state_in_csv': row['state']}
        try:
            result_path = safe(row['result'])
            if digest(result_path) != row['result_sha256']:
                raise ValueError('result hash differs from CSV')
            result = read(result_path)
            metadata = read(result_path.parent / 'manifest.json')['metadata']
            if any(str(metadata.get(k)) != row[k] for k in ('run_id', 'task_id', 'condition', 'order')):
                raise ValueError('manifest identity differs from CSV')
            if result.get('status') != row['state']:
                raise ValueError('result status differs from CSV')
            if row['selected_candidate_verified'] == 'True':
                selected = result['selected']
                evidence = safe(selected['evaluation']['harness_evidence'], result_path.parent.resolve())
                raw = read(evidence)
                if digest(evidence) != selected['evaluation']['harness_evidence_sha256']:
                    raise ValueError('selected harness evidence hash differs')
                source = safe(selected['source'], result_path.parent.resolve())
                if digest(source) != selected['sha256'] or selected['sha256'] != raw['candidate_sha256']:
                    raise ValueError('candidate source hash differs')
                if not all(raw.get(k) is True for k in ('valid', 'correct', 'eligible_for_success', 'fresh_process_verified')):
                    raise ValueError('selected evidence not valid/correct/eligible/fresh')
                if raw.get('correctness_passed') != 18 or raw.get('correctness_total') != 18:
                    raise ValueError('selected evidence not 18/18')
                samples = raw['workers']['candidate_1']['timing']['samples_ms']
                if len(samples) != 100 or statistics.median(samples) != raw['workers']['candidate_1']['timing']['median_ms']:
                    raise ValueError('candidate timing median or sample count mismatch')
                for baseline in ('eager', 'compile'):
                    baseline_samples = raw['workers'][baseline]['timing']['samples_ms']
                    median = statistics.median(baseline_samples)
                    if len(baseline_samples) != 100 or median != raw['workers'][baseline]['timing']['median_ms']:
                        raise ValueError('baseline timing median or sample count mismatch: ' + baseline)
                    calculated = median / statistics.median(samples)
                    if not math.isclose(calculated, raw['speedup'][baseline], rel_tol=1e-12):
                        raise ValueError('speed ratio differs from timings: ' + baseline)
                    if not math.isclose(calculated, float(row['speedup_' + baseline]), rel_tol=1e-12):
                        raise ValueError('speed ratio differs from CSV: ' + baseline)
                check.update(selected_evidence_sha256=digest(evidence), correctness='18/18',
                             timing_samples=100, speedup=raw['speedup'])
            check['check'] = 'matched'
        except (KeyError, OSError, ValueError, TypeError, ZeroDivisionError) as exc:
            check.update(check='error', error=str(exc))
            errors.append(check)
        checks.append(check)

    manifests = []
    usage = {'known_tokens': 0, 'settled_calls': 0, 'unknown_calls': 0,
             'inflight_tasks': 0, 'duplicate_receipt_ids': [], 'ledger_errors': []}
    seen = set()
    training_pairs = []
    for manifest_path in sorted(RUNS.glob('*/manifest.json')):
        manifest = read(manifest_path)
        meta = manifest['metadata']
        if not meta.get('run_id', '').startswith('matrix-v1-'):
            continue
        directory = manifest_path.parent
        result_path = directory / 'result.json'
        result = read(result_path) if result_path.is_file() else {}
        budget_path = directory / 'budget.json'
        state = {'run_id': meta['run_id'], 'task_id': meta['task_id'],
                 'condition': meta['condition'], 'state': result.get('status', 'no_result'),
                 'result_path': str(result_path) if result_path.is_file() else None}
        if budget_path.is_file():
            budget = read(budget_path)
            total = 0
            for receipt in budget.get('receipts', []):
                item = receipt.get('usage')
                if item is None:
                    usage['unknown_calls'] += 1
                    continue
                rid = receipt.get('bridge_request_id')
                if rid in seen:
                    usage['duplicate_receipt_ids'].append(rid)
                seen.add(rid)
                if item.get('prompt_tokens', 0) + item.get('completion_tokens', 0) != item.get('total_tokens'):
                    usage['ledger_errors'].append(meta['run_id'] + ': receipt token sum')
                total += item.get('total_tokens', 0)
                usage['settled_calls'] += 1
            if total != budget.get('total'):
                usage['ledger_errors'].append(meta['run_id'] + ': budget total')
            usage['known_tokens'] += total
            usage['inflight_tasks'] += bool(budget.get('inflight'))
            state.update(budget_total=total, budget_unknown=bool(budget.get('unknown')),
                         inflight=bool(budget.get('inflight')), budget_sha256=digest(budget_path))
        if meta['condition'] == 'C3' and '-train-k3' in meta['run_id']:
            try:
                receipt = read(safe(directory / 'paired-receipt.json'))['injection_audit']
                command = manifest['command']
                prior_path = safe(command[command.index('--paired-c2-receipt') + 1])
                prior = read(prior_path)['injection_audit']
                event_counts = {}
                for label, task_dir, prepared in (
                        ('c2', prior_path.parent, prior), ('c3', directory, receipt)):
                    events_path = safe(task_dir / 'retrieval.jsonl')
                    events = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines()]
                    injected = [event for event in events if event.get('event') == 'injected']
                    event_counts[label] = len(injected)
                    if any(event.get('actual_text') != prepared['injection_text'] for event in injected):
                        raise ValueError(label + ' actual injection differs from receipt')
                training_pairs.append({'run_id': meta['run_id'],
                    'same_text': receipt['injection_text'] == prior['injection_text'],
                    'same_prepared_records': receipt['prepared_records'] == prior['prepared_records'],
                    'token_count': receipt['token_count'], 'c2_receipt': str(prior_path),
                    'actual_injection_events': event_counts})
            except (KeyError, OSError, ValueError, TypeError, IndexError) as exc:
                training_pairs.append({'run_id': meta['run_id'], 'error': str(exc)})
        manifests.append(state)

    prior_output = read(ROOT / 'reviews/matrix-saved-output-recheck.json')
    prior_artifact = read(ROOT / 'reviews/matrix-artifact-audit.json')
    prior_memory = read(ROOT / 'results/memory-coverage-audit.json')
    historical_usage = read(ROOT / 'results/usage-summary.json')
    preflight = []
    for name in ('harness-result-v5.json', 'harness-result-gpu-v2.json'):
        path = ROOT / 'runs/preflight-sum-20261108-a1' / name
        recorded = read(path)
        preflight.append({'file': str(path), 'sha256': digest(path),
            'valid': recorded.get('valid'), 'correct': recorded.get('correct'),
            'correctness_passed': recorded.get('correctness_passed'),
            'correctness_total': recorded.get('correctness_total'),
            'latency_ms': recorded.get('latency_ms'), 'speedup': recorded.get('speedup'),
            'sum_worker_wall_seconds': sum(worker.get('wall_seconds', 0)
                                           for worker in recorded.get('workers', {}).values())})
    stores = []
    store_root = (ROOT / 'runs/stores/matrix-v1').resolve()
    for state_path in sorted(store_root.glob('*/state.json')):
        state = read(state_path)
        snapshot_path = safe(state_path.parent / state['active_snapshot_path'], store_root)
        envelope = read(snapshot_path)
        serialized = json.dumps(envelope['payload'], ensure_ascii=False, sort_keys=True,
                                separators=(',', ':'), allow_nan=False).encode('utf-8')
        calculated = 'sha256:' + hashlib.sha256(serialized).hexdigest()
        stores.append({'store': state_path.parent.name, 'frozen': state['frozen'],
            'snapshot_id': state['active_snapshot_id'],
            'snapshot_hash_matches': calculated == envelope['snapshot_id'] == state['active_snapshot_id'],
            'outcomes': dict(collections.Counter(r['outcome'] for r in envelope['payload']['records']))})
    summary = {
        'observed_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'hostname': os.uname().nodename,
        'remote_root': str(ROOT),
        'scope': 'Read-only verification of stored records and recorded timings; no new GPU run.',
        'anchor_sha256': hashes,
        'csv': {'all_rows': len(rows), 'matrix_rows': len(matrix),
                'states_all': dict(collections.Counter(r['state'] for r in rows)),
                'states_matrix': dict(collections.Counter(r['state'] for r in matrix)),
                'by_condition_matrix': group_summary(matrix, 'condition'),
                'by_task_matrix': group_summary(matrix, 'task_id'),
                'errors': errors, 'checks': checks},
        'current_manifests': manifests,
        'current_usage_from_matrix_budgets': usage,
        'preflight': preflight,
        'historical_usage': {k: historical_usage.get(k) for k in
                             ('known_total_tokens', 'settled_calls', 'unknown_calls', 'inflight_tasks', 'api_usd')},
        'training_c2_c3_pairs': training_pairs,
        'current_stores': stores,
        'prior_saved_output_recheck': {
            'scope': prior_output.get('scope'), 'tasks': len(prior_output.get('tasks', [])),
            'pairs': sum(r.get('checked_pairs', 0) for r in prior_output.get('tasks', [])),
            'errors': prior_output.get('errors')},
        'prior_artifact_audit': {'scope': prior_artifact.get('scope'),
            'tasks': len(prior_artifact.get('tasks', [])), 'errors': prior_artifact.get('errors')},
        'prior_memory_audit': {'scope': prior_memory.get('scope'), 'errors': prior_memory.get('errors'),
            'stores': prior_memory.get('stores'), 'failure_card_injections': prior_memory.get('failure_card_injections')},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
