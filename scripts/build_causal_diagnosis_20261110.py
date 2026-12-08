"""Reconstruct matched comparisons and memory coverage from completed records."""
import collections
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
SOURCE = ROOT / 'results/completion_20261109'
OUT = ROOT / 'results/causal_diagnosis_20261110'
TRAIN = ('L1_P23', 'L1_P25', 'L1_P47', 'L1_P48')
HELD = ('L1_P24', 'L1_P49')
ORDERS = ('Order_A', 'Order_B', 'Order_C')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inside(path, root):
    result = Path(path).resolve(strict=True)
    if not result.is_relative_to(root.resolve()) or result.name == 'pass.txt':
        raise ValueError('Evidence path outside permitted project tree')
    return result


def mean(values):
    return statistics.mean(values) if values else None


def main():
    if OUT.exists():
        raise RuntimeError('Diagnostic output already exists; inspect before recreating')
    final = read(SOURCE / 'combined-summary.json')
    if final['effective_completed_identities'] != 72 or final['errors'] or final['preservation_errors']:
        raise ValueError('Final matrix is not cleanly reconciled')
    with (SOURCE / 'combined-experiments.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['in_completed_identity_count'].lower() == 'true']
    if len(rows) != 72 or len({r['canonical_id'] for r in rows}) != 72:
        raise ValueError('Expected exactly 72 unique completed identities')
    runs = {}
    for row in rows:
        path = inside(row['result_path'], ROOT / 'runs/integration')
        result = read(path)
        if result['status'] != 'completed' or not result.get('selected') or row['selected_verified'].lower() != 'true':
            raise ValueError('Completed identity lacks verified selected candidate')
        evidence = inside(result['selected']['evaluation']['harness_evidence'], path.parent)
        raw = read(evidence)
        if digest(evidence) != result['selected']['evaluation']['harness_evidence_sha256']:
            raise ValueError('Selected evidence changed')
        receipt_path = path.parent / 'paired-receipt.json'
        receipt = read(receipt_path)['injection_audit'] if receipt_path.is_file() else None
        injection_path = path.parent / 'retrieval.jsonl'
        events = [json.loads(line) for line in injection_path.read_text(encoding='utf-8').splitlines()] if injection_path.is_file() else []
        k = int(row['canonical_id'].rsplit('-k', 1)[1])
        key = (row['task_id'], row['condition'], row['order'], k)
        if key in runs:
            raise ValueError('Duplicate analytical identity')
        runs[key] = {'row': row, 'result': result, 'raw': raw, 'receipt': receipt, 'events': events,
                     'directory': path.parent, 'result_sha256': digest(path)}

    def get(task, condition, order, k=3):
        return runs[(task, condition, 'baseline' if condition == 'C0' else order, k)]

    def injection(run):
        audit = run['receipt']
        if audit is None:
            return {'cards': 0, 'tokens': 0, 'text_sha256': hashlib.sha256(b'').hexdigest(),
                    'empty_reason': 'C0', 'actual_injection_events': 0, 'outcomes': [],
                    'families': [], 'sources': [], 'padding_fraction': None}
        active = [event for event in run['events'] if event.get('event') == 'injected']
        if audit['injection_text'] and len(active) != 3:
            raise ValueError('Nonempty memory not observed at all three generation requests')
        if not audit['injection_text'] and active:
            raise ValueError('Unexpected event for empty memory')
        original = audit['original_records']
        return {'cards': audit['selected_card_count'], 'tokens': audit['token_count'],
                'text_sha256': audit['injection_sha256'], 'empty_reason': audit['empty_reason'],
                'actual_injection_events': len(active),
                'outcomes': [row['outcome'] for row in original],
                'families': [row['family'] for row in original],
                'sources': sorted({task for ref in audit['prepared_records'] for task in ref['source_task_ids']}),
                'padding_fraction': audit.get('padding', {}).get('fraction_of_target'),
                'snapshot_id': audit['snapshot_id'], 'pool_id': audit['pool_id'],
                'selected_ids': [x['record_id'] for x in audit['prepared_records']]}

    pairs = []
    for task in TRAIN + HELD:
        for order in ORDERS:
            for left, right in (('C2', 'C0'), ('C3', 'C2'), ('C1', 'C2')):
                a, b = get(task, left, order), get(task, right, order)
                if (a['raw']['contract_sha256'] != b['raw']['contract_sha256'] or
                        a['raw']['reference_sha256'] != b['raw']['reference_sha256']):
                    raise ValueError('Paired task contracts or reference mismatch')
                ia, ib = injection(a), injection(b)
                pair = {'phase': 'training' if task in TRAIN else 'heldout', 'task': task, 'order': order,
                        'comparison': left + '/' + right, 'left_run': a['row']['run_id'],
                        'right_run': b['row']['run_id'], 'left_speedup_eager': float(a['row']['speedup_eager']),
                        'right_speedup_eager': float(b['row']['speedup_eager']),
                        'ratio_of_eager_speedups': float(a['row']['speedup_eager']) / float(b['row']['speedup_eager']),
                        'left_injection': ia, 'right_injection': ib,
                        'same_memory_text': ia['text_sha256'] == ib['text_sha256'],
                        'same_selected_ids_in_order': ia.get('selected_ids') == ib.get('selected_ids'),
                        'same_selected_id_set': set(ia.get('selected_ids', [])) == set(ib.get('selected_ids', []))}
                if left == 'C3' and (ia['pool_id'] != ib['pool_id'] or ia['snapshot_id'] != ib['snapshot_id']
                                     or ia['tokens'] != ib['tokens'] or ia['cards'] != ib['cards']):
                    raise ValueError('C2/C3 paired contract differs')
                pairs.append(pair)

    stores = []
    for order in 'ABC':
        for condition in ('C1', 'C2'):
            directory = ROOT / 'runs/stores/matrix-v1' / f'Order_{order}_{condition}'
            state = read(directory / 'state.json')
            envelope = read(inside(directory / state['active_snapshot_path'], directory))
            cards = envelope['payload']['records']
            stores.append({'order': 'Order_' + order, 'condition': condition, 'frozen': state['frozen'],
                           'snapshot_id': state['active_snapshot_id'],
                           'records': [{'outcome': card['outcome'], 'family': card['family'],
                                        'source_task_ids': card['source_task_ids']} for card in cards]})

    extraction = []
    for task in TRAIN:
        for order in ORDERS:
            run = get(task, 'C2', order)
            observations, status_counts = [], collections.Counter()
            for directory in sorted((run['directory'] / 'execution/evaluations').glob('*')):
                harness, gate = directory / 'harness.json', directory / 'static-gate.json'
                if harness.is_file():
                    data = read(harness)
                    status_counts['harness:' + str(data.get('status'))] += 1
                    speed = (data.get('speedup') or {}).get('eager')
                    passes = all(data.get(key) is True for key in ('correct', 'all_pass', 'eligible_for_success', 'fresh_process_verified'))
                    if data.get('kind') == 'candidate' and passes and speed is not None and speed > 1:
                        observations.append({'eligible_as_success': True, 'speedup_eager': speed})
                    if data.get('kind') == 'candidate' and data.get('status') == 'candidate_failed':
                        observations.append({'eligible_as_failure': True})
                elif gate.is_file():
                    decision = read(gate).get('decision')
                    status_counts['static_gate:' + str(decision)] += 1
                    if decision == 'reject':
                        observations.append({'eligible_as_failure': True})
                else:
                    status_counts['no_harness_or_static_gate'] += 1
            extracted_path = run['directory'] / 'extracted-records.json'
            extracted = read(extracted_path) if extracted_path.is_file() else None
            extraction.append({'task': task, 'order': order, 'run_id': run['row']['run_id'],
                               'selected_speedup_eager': float(run['row']['speedup_eager']),
                               'evaluation_statuses': dict(status_counts),
                               'eligible_success_observations': sum(bool(o.get('eligible_as_success')) for o in observations),
                               'eligible_failure_observations': sum(bool(o.get('eligible_as_failure')) for o in observations),
                               'episode_failure_labels': [a.get('failure') for a in run['result']['attempts'] if a.get('failure')],
                               'extracted_outcomes': [card['outcome'] for card in extracted] if extracted is not None else None})

    c3 = [p for p in pairs if p['comparison'] == 'C3/C2']
    c2 = [p for p in pairs if p['comparison'] == 'C2/C0']
    c1c2 = [p for p in pairs if p['comparison'] == 'C1/C2']
    capacity = final['capacity_comparison']
    nonempty = [p for p in c2 if p['left_injection']['cards'] > 0]
    stats = {'completed_identities': len(rows), 'unique_tasks': len({r['task_id'] for r in rows}),
             'correct_selected_identities': len(rows), 'c0_task_count': sum(r['condition'] == 'C0' for r in rows),
             'c2_c3_training_pairs': sum(p['phase'] == 'training' for p in c3),
             'c2_c3_training_identical': sum(p['phase'] == 'training' and p['same_memory_text'] for p in c3),
             'c2_c3_training_both_empty': sum(p['phase'] == 'training' and p['left_injection']['cards'] == 0 for p in c3),
             'c2_c3_held_pairs': sum(p['phase'] == 'heldout' for p in c3),
             'c2_c3_held_identical': sum(p['phase'] == 'heldout' and p['same_memory_text'] for p in c3),
             'c2_c3_held_same_id_set': sum(p['phase'] == 'heldout' and p['same_selected_id_set'] for p in c3),
             'c2_vs_c0_nonempty_training': sum(p['phase'] == 'training' for p in nonempty),
             'c2_vs_c0_nonempty_held': sum(p['phase'] == 'heldout' for p in nonempty),
             'c1_c2_identical_text': sum(p['same_memory_text'] for p in c1c2),
             'c1_c2_pairs': len(c1c2),
             'failure_cards_in_six_final_stores': sum(card['outcome'] == 'failure' for store in stores for card in store['records']),
             'c2_training_eligible_failure_observations': sum(row['eligible_failure_observations'] for row in extraction),
             'c2_training_eligible_success_by_task': {task: sum(row['eligible_success_observations'] for row in extraction if row['task'] == task) for task in TRAIN}}
    OUT.mkdir()
    result = {'observed_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'scope': 'Descriptive reconstruction of saved task records; not a new experiment or significance test.',
              'source_manifest_sha256': digest(SOURCE / 'SHA256SUMS'), 'stats': stats, 'pairs': pairs,
              'stores': stores, 'extraction': extraction, 'capacity': capacity,
              'limits': ['C0 is shared across three orders; timing samples are not independent agent runs.',
                         'P49 has development-stage exposure; P23/P24/P25 use adapted workload shapes.',
                         'Exact local o200k_base counts do not verify the provider tokenizer.',
                         'C2/C0 comparisons with nonempty memory are descriptive and lack independent repeated runs.']}
    (OUT / 'causal-evidence.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    flat = []
    for p in pairs:
        flat.append({'phase': p['phase'], 'task': p['task'], 'order': p['order'], 'comparison': p['comparison'],
                     'left_run': p['left_run'], 'right_run': p['right_run'],
                     'left_speedup_eager': p['left_speedup_eager'], 'right_speedup_eager': p['right_speedup_eager'],
                     'ratio_of_eager_speedups': p['ratio_of_eager_speedups'],
                     'left_cards': p['left_injection']['cards'], 'right_cards': p['right_injection']['cards'],
                     'same_memory_text': p['same_memory_text'], 'same_selected_id_set': p['same_selected_id_set']})
    with (OUT / 'matched-comparisons.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
