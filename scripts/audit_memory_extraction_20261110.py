"""Inspect recorded C2 training candidates against the actual card admission rule."""
import collections
import csv
import json
from pathlib import Path

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/causal_diagnosis_20261110'
TRAIN = {'L1_P23', 'L1_P25', 'L1_P47', 'L1_P48'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    target = OUT / 'extraction-candidates.json'
    if target.exists():
        raise RuntimeError('Candidate audit already exists')
    with (ROOT / 'results/completion_20261109/combined-experiments.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['in_completed_identity_count'].lower() == 'true'
                and row['task_id'] in TRAIN and row['condition'] == 'C2' and row['canonical_id'].endswith('-k3')]
    if len(rows) != 12:
        raise ValueError('Expected 12 training C2 cells')
    results = []
    for row in rows:
        directory = Path(row['result_path']).resolve(strict=True).parent
        if not directory.is_relative_to((ROOT / 'runs/integration').resolve()):
            raise ValueError('Task escapes project')
        for path in sorted((directory / 'execution/evaluations').glob('*/harness.json')):
            raw = read(path)
            if raw.get('kind') != 'candidate':
                continue
            flags = {key: raw.get(key) for key in ('correct', 'all_pass', 'eligible_for_success', 'fresh_process_verified')}
            speed = (raw.get('speedup') or {}).get('eager')
            passes = all(value is True for value in flags.values())
            results.append({'task': row['task_id'], 'order': row['order'], 'run_id': row['run_id'],
                            'harness_status': raw.get('status'), 'flags': flags, 'speedup_eager': speed,
                            'eligible_success_card': passes and speed is not None and speed > 1,
                            'eligible_failure_card': raw.get('status') == 'candidate_failed', 'evidence': str(path)})
    counts = {}
    for task in sorted(TRAIN):
        items = [row for row in results if row['task'] == task]
        speeds = [row['speedup_eager'] for row in items if row['speedup_eager'] is not None]
        counts[task] = {'candidates': len(items), 'all_required_flags_true': sum(all(v is True for v in row['flags'].values()) for row in items),
                        'eager_speedup_min': min(speeds) if speeds else None, 'eager_speedup_max': max(speeds) if speeds else None,
                        'above_eager': sum(speed > 1 for speed in speeds),
                        'eligible_success_cards': sum(row['eligible_success_card'] for row in items),
                        'eligible_failure_cards': sum(row['eligible_failure_card'] for row in items),
                        'harness_statuses': dict(collections.Counter(str(row['harness_status']) for row in items))}
    target.write_text(json.dumps({'scope': 'Recorded C2 training harness candidates only; no new experiment.',
                                  'by_task': counts, 'candidates': results}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()
