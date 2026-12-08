"""Read recorded evidence without model calls or candidate execution."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TEAM = Path('/data/weiruiyang2024/starmind')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def receipt_stats(budget, teammate=False):
    receipts = budget['receipts']
    values = [item.get('usage') for item in receipts]
    known = [value for value in values if value is not None]
    totals = [value['totalTokens' if teammate else 'total_tokens'] for value in known]
    return {
        'limit': budget['limit'], 'total': budget['total'], 'calls': len(receipts),
        'receipt_sum': sum(totals), 'sum_matches': sum(totals) == budget['total'],
        'unknown': budget.get('unknown'), 'inflight': bool(budget.get('inflight')),
        'overshoot': budget.get('overshoot'),
        'models': dict(Counter(item.get('model') for item in receipts)),
        'admission_rejected': budget.get('admission_rejected'),
        'request_ids_unique': len({item['id'] for item in receipts}) == len(receipts),
    }


def allocation(path):
    output = subprocess.check_output(['du', '-s', '-B1', str(path)], text=True)
    return int(output.split()[0])


def audit_pilot():
    recorded = read(ROOT / 'results/pilot_v2_20261112/summary.json')
    previous = {row['run_id']: row for row in recorded['rows']}
    rows, jobs, bridge_ids = [], [], []
    for lane in ('baseline', 'A'):
        state = read(ROOT / 'runs/matrix/pilot-v2' / lane / 'state.json')
        for job in state['jobs']:
            directory = Path(job['result']).parent
            result = read(directory / 'result.json')
            metadata = read(directory / 'manifest.json')['metadata']
            budget = read(directory / 'budget.json')
            bridge_ids.extend(item['bridge_request_id'] for item in budget['receipts'])
            retrieval = read(directory / 'retrieval_audit.json')
            selected = result['selected']
            evaluation = selected['evaluation']
            harness_path = Path(evaluation['harness_evidence'])
            raw = read(harness_path)
            attempts = result['attempts']
            candidates = {name: raw['workers'][name] for name in ('candidate_0', 'candidate_1')}
            median = statistics.median(candidates['candidate_1']['timing']['samples_ms'])
            first = attempts[0].get('evaluation') or {}
            injection_events = []
            if (directory / 'retrieval.jsonl').is_file():
                injection_events = [json.loads(line) for line in
                                    (directory / 'retrieval.jsonl').read_text().splitlines()]
            injected = [event for event in injection_events if event.get('event') == 'injected']
            selected_cards = retrieval.get('prepared_records') or []
            row = {
                'run_id': job['run_id'], 'task': result['task_id'],
                'condition': metadata['condition'], 'status': result['status'],
                'family': previous[job['run_id']]['family'],
                'budget': receipt_stats(budget),
                'wall_seconds': result['wall_seconds'], 'matrix_wall_seconds': job['wall_seconds'],
                'ep1_pass': first.get('all_pass') is True,
                'all_pass': raw['all_pass'], 'latency_ms': median,
                'speedup': raw['speedup'], 'output_modes': dict(Counter(
                    case.get('output_mode', 'unrecorded') for worker in candidates.values()
                    for case in worker['cases'])),
                'source_hash_matches': digest(Path(selected['source'])) == raw['candidate_sha256'],
                'harness_file_hash_matches': digest(harness_path) == evaluation['harness_evidence_sha256'],
                'median_matches': median == raw['latency_ms']['candidate'],
                'stored_summary_matches': budget['total'] == previous[job['run_id']]['total_tokens']
                    and raw['all_pass'] == previous[job['run_id']]['all_pass'],
                'fresh_pids_distinct': candidates['candidate_0']['launcher_pid'] != candidates['candidate_1']['launcher_pid'],
                'injected_tokens': retrieval.get('token_count', 0),
                'cards': [card['record_id'] for card in selected_cards],
                'snapshot_id': retrieval.get('snapshot_id'), 'pool_id': retrieval.get('pool_id'),
                'injection_sha256': retrieval.get('injection_sha256'),
                'padding_fraction': (retrieval.get('padding') or {}).get('fraction_of_target'),
                'current_task_leaked': any(result['task_id'] in card['source_task_ids'] for card in selected_cards),
                'actual_injection_events': len(injected),
                'actual_injection_hashes_match': all(event.get('actual_text_sha256') == retrieval.get('injection_sha256')
                                                    for event in injected),
                'result_sha256': digest(directory / 'result.json'), 'harness_path': str(harness_path),
                'harness_sha256': raw.get('harness_sha256'),
                'gpu_snapshot': raw.get('gpu_snapshot_before'),
                'allocated_bytes': allocation(directory),
                'attempts': [{'episode': item['episode'], 'all_pass': (item.get('evaluation') or {}).get('all_pass'),
                              'failure': item.get('failure'), 'diagnostic': item.get('diagnostic'),
                              'has_profile': 'profile' in item} for item in attempts],
            }
            rows.append(row)
        jobs.append(read(ROOT / 'runs/jobs' / ('pilot-v2-baseline-gpu1' if lane == 'baseline' else 'pilot-v2-order-a-gpu2') / 'state.json'))
    pairs = []
    for row in rows:
        if row['condition'] == 'C2':
            partner = next(item for item in rows if item['task'] == row['task'] and item['condition'] == 'C3')
            pairs.append({'task': row['task'], 'heldout': '-held-' in row['run_id'],
                          'tokens': [row['injected_tokens'], partner['injected_tokens']],
                          'same_pool': row['pool_id'] == partner['pool_id'],
                          'same_snapshot': row['snapshot_id'] == partner['snapshot_id'],
                          'same_card_set': set(row['cards']) == set(partner['cards']),
                          'same_text': row['injection_sha256'] == partner['injection_sha256']})
    cards = []
    for path in (ROOT / 'runs/stores/pilot-v2').glob('*/state.json'):
        state = read(path)
        for card in read(path.parent / state['active_snapshot_path'])['payload']['records']:
            observed = next(item for item in card['evidence'] if item['evidence_id'] == 'observed')
            observed_data = read(observed['uri'])
            expected_hash = observed_data.get('candidate_sha256')
            profiles = []
            for evidence in card['evidence']:
                if evidence['kind'] == 'profiling':
                    profile = read(evidence['uri'])
                    profiles.append({'candidate_sha256': profile.get('candidate_sha256'),
                                     'matches_observed': expected_hash is not None and expected_hash == profile.get('candidate_sha256'),
                                     'kernel_names': [kernel.get('name') for kernel in profile.get('kernels', [])],
                                     'throughput_fields': [{key: value for key, value in kernel.get('metrics', {}).items()
                                                           if any(term in key.lower() for term in ('dram', 'throughput'))}
                                                          for kernel in profile.get('kernels', [])[:1]],
                                     'path': evidence['uri']})
            cards.append({'store': path.parent.name, 'record_id': card['record_id'], 'outcome': card['outcome'],
                          'family': card['family'], 'failure': card['failure'],
                          'observed_status': observed_data.get('status'), 'observed_failure': observed_data.get('failure'),
                          'observed_reason': observed_data.get('reason'), 'observed_correct': observed_data.get('correct'),
                          'evidence_hash_matches': digest(observed['uri']) == observed['sha256'],
                          'profile': profiles, 'hardware': card['hardware'],
                          'bottleneck': card['bottleneck'], 'profiling_summary': card['profiling']['summary'],
                          'frozen': state['frozen']})
    return {'rows': rows, 'jobs': jobs, 'pairs': pairs, 'cards': cards,
            'preflight': read(ROOT / 'runs/matrix/pilot-v2/A/preflight_v2.json'),
            'totals': {'jobs': len(rows), 'tokens': sum(row['budget']['total'] for row in rows),
                       'calls': sum(row['budget']['calls'] for row in rows),
                       'bridge_receipts_globally_unique': len(bridge_ids) == len(set(bridge_ids)),
                       'wall_sum_seconds': sum(row['matrix_wall_seconds'] for row in rows)}}


def audit_team():
    batch = TEAM / 'runs/baseline1/baseline1_off_20261107'
    rows = []
    for task in ('L1_P47', 'L1_P48', 'L1_P49'):
        directory = batch / task
        result = read(directory / 'result.json')
        budget = read(directory / 'budget.json')
        receipts = budget['receipts']
        rows.append({'task': task, 'status': result['status'], 'episodes': result['episodes'],
                     'promotions': result['promotions'], 'budget': receipt_stats(budget, teammate=True),
                     'first_request_ms': min(item['started_at'] for item in receipts),
                     'last_request_ms': max(item['finished_at'] for item in receipts),
                     'request_span_seconds': (max(item['finished_at'] for item in receipts)
                                               - min(item['started_at'] for item in receipts)) / 1000,
                     'allocated_bytes': allocation(directory), 'result_sha256': digest(directory / 'result.json'),
                     'kernel_sha256': digest(directory / 'workspace/kernel.py'),
                     'last_promotion': result['last_promotion']})
    manifest = read(batch / 'manifest.json')
    config = manifest.get('config') or {}
    return {'rows': rows, 'manifest_sha256': digest(batch / 'manifest.json'),
            'config': {key: config.get(key) for key in ('model', 'provider', 'thinking', 'episodes',
                         'token_budget', 'warmup', 'correctness_trials', 'timing_trials', 'discard_first', 'pi_package')},
            'experience': manifest.get('experience')}


def audit_failed_pi():
    rows = []
    for identifier in ('5e6291eca124042de0691286', 'eb70a176ae7f42855535f9d5'):
        directory = ROOT / 'runs/integration' / identifier
        state = read(directory / 'workspace/.atrex_long_horizon/state.json')
        budget = read(directory / 'budget.json')
        source_files = directory / '.atrex_long_horizon_worktrees'
        kernels = [{'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest(path)}
                   for path in source_files.glob('*/kernel.py')]
        sessions = []
        for path in (directory / 'workspace/.atrex_long_horizon/episodes').glob('*/sessions/*/provider/stdout.stream-json'):
            text = path.read_text(encoding='utf-8')
            sessions.append({'path': str(path), 'sha256': digest(path),
                             'contains_insufficient_reserve': 'insufficient_conservative_reserve' in text,
                             'contains_pi_assistant_error': 'pi_assistant_error' in text,
                             'contains_503': '503' in text,
                             'contains_error_stop': '"stopReason":"error"' in text.replace(' ', '')})
        rows.append({'directory': str(directory), 'budget': receipt_stats(budget),
                     'attempts': state['attempts'], 'worktree_kernels': kernels, 'sessions': sessions})
    return rows


def counterexample():
    sys.path.insert(0, str(ROOT))
    import torch
    from harness.worker import serialize_output_for_check, compare_tensors
    from harness.contract import EvidenceError
    count, seed = 16_777_216, 42
    generator = torch.Generator().manual_seed((seed ^ 0x5A5A5A5A) & 0x7FFFFFFFFFFFFFFF)
    sampled_indices = torch.randint(0, count, (2_097_152,), generator=generator)
    seen = torch.zeros(1024, dtype=torch.bool)
    seen[sampled_indices[sampled_indices < 1024]] = True
    changed_index = int((~seen).nonzero()[0])
    expected = torch.ones(count, dtype=torch.float32)
    actual = expected.clone()
    actual[changed_index] = -1.0
    expected_digest, mode = serialize_output_for_check(expected, seed)
    actual_digest, actual_mode = serialize_output_for_check(actual, seed)
    compare_tensors(expected_digest, actual_digest, {'tolerances': {'float32': {'atol': 1e-4, 'rtol': 1e-4}}})
    full_rejected = False
    try:
        compare_tensors(expected, actual, {'tolerances': {'float32': {'atol': 1e-4, 'rtol': 1e-4}}})
    except EvidenceError:
        full_rejected = True
    return {'scope': 'Synthetic CPU counterexample; not a GPU experiment', 'torch': torch.__version__,
            'elements': count, 'bytes': count * 4, 'seed': seed, 'changed_index': changed_index,
            'old_value': 1.0, 'new_value': -1.0, 'output_mode': mode, 'actual_mode': actual_mode,
            'digest_elements': expected_digest.numel(), 'digest_equal': torch.equal(expected_digest, actual_digest),
            'full_comparison_rejected': full_rejected}


def recheck_tensors():
    sys.path.insert(0, str(ROOT))
    import torch
    from harness.worker import compare_tensors
    torch.set_num_threads(4)
    rows = []
    for lane in ('baseline', 'A'):
        for job in read(ROOT / 'runs/matrix/pilot-v2' / lane / 'state.json')['jobs']:
            selected = read(job['result'])['selected']['evaluation']
            harness_path = Path(selected['harness_evidence'])
            raw = read(harness_path)
            directory = Path(raw['evidence_directory'])
            contract = read(directory / 'contract.json')
            comparisons = Counter()
            checked_hashes = 0
            for worker_name, worker in raw['workers'].items():
                for case in worker['cases']:
                    artifact = directory / worker_name / (case['id'] + '.pt')
                    if digest(artifact) != case['output_sha256']:
                        raise ValueError('Saved output hash mismatch: ' + str(artifact))
                    checked_hashes += 1
                    if worker_name != 'eager':
                        expected_path = directory / 'eager' / artifact.name
                        compare_tensors(torch.load(expected_path, weights_only=True, map_location='cpu'),
                                        torch.load(artifact, weights_only=True, map_location='cpu'), contract)
                        comparisons[case.get('output_mode', 'unrecorded')] += 1
                expected = directory / 'eager/r0_case0.pt'
                compare_tensors(torch.load(expected, weights_only=True, map_location='cpu'),
                                torch.load(directory / worker_name / 'post_timing.pt', weights_only=True, map_location='cpu'),
                                contract)
                comparisons[worker['cases'][0].get('output_mode', 'unrecorded')] += 1
            rows.append({'run_id': job['run_id'], 'checked_output_hashes': checked_hashes,
                         'comparisons': dict(comparisons), 'passed': True})
    return {'scope': 'CPU reload of selected saved tensors/digests only; not a GPU rerun or full large-output validation',
            'rows': rows, 'output_hashes': sum(row['checked_output_hashes'] for row in rows),
            'comparisons': dict(sum((Counter(row['comparisons']) for row in rows), Counter()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--counterexample', action='store_true')
    parser.add_argument('--recheck-tensors', action='store_true')
    args = parser.parse_args()
    report = {'time_utc': datetime.now(timezone.utc).isoformat(), 'audit_script_sha256': digest(__file__),
              'scope': 'Read-only records audit; no model requests or candidate execution'}
    if args.counterexample:
        report['counterexample'] = counterexample()
    elif args.recheck_tensors:
        report['tensors'] = recheck_tensors()
    else:
        report.update(pilot=audit_pilot(), teammate=audit_team(), failed_pi=audit_failed_pi())
        report['source_hashes'] = {name: digest(ROOT / name) for name in
                                   ('harness/worker.py', 'harness/evaluate.py', 'integration/direct_campaign.py',
                                    'integration/experience.py', 'integration/budget_proxy.py',
                                    'scripts/summarize_pilot_v2.py')}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
