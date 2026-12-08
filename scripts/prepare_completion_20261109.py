"""Prepare isolated, auditable copies and plans for the 15 remaining matrix cells."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'
RUNS = ROOT / 'runs/integration'
sys.path.insert(0, str(ROOT))
from harness.task_registry import build_contract

PAIRED = {
    'A': '017ac733c268b16923621456',
    'B': 'f6b6518b143ed1d6a3c14d8c',
    'C': 'bc1e0a69dc076295e8ad3ca9',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(run, task, condition, order):
    return hashlib.sha256(json.dumps([run, task, condition, order]).encode()).hexdigest()[:24]


def check_snapshot(path, expected):
    envelope = read(path)
    canonical = json.dumps(envelope['payload'], ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'), allow_nan=False).encode()
    actual = 'sha256:' + hashlib.sha256(canonical).hexdigest()
    if actual != expected or envelope['snapshot_id'] != expected:
        raise ValueError('Snapshot hash mismatch: ' + str(path))


def main():
    if OUT.exists():
        raise RuntimeError('Completion directory already exists; inspect it before doing anything')
    references = {}
    for order, ident in PAIRED.items():
        directory = RUNS / ident
        manifest, result, budget = (read(directory / n) for n in ('manifest.json', 'result.json', 'budget.json'))
        meta, receipt = manifest['metadata'], read(directory / 'paired-receipt.json')
        if (meta['run_id'] != f'rerun-20261109-{order}-C2-L1_P24-held-k3'
                or meta['task_id'] != 'L1_P24' or meta['condition'] != 'C2'
                or meta['order'] != 'Order_' + order or result['status'] != 'completed'
                or budget['unknown'] or budget['inflight']):
            raise ValueError('Paired C2 run is not the expected completed/settled attempt: ' + order)
        if receipt['task_id'] != 'L1_P24' or receipt['order'] != 'Order_' + order:
            raise ValueError('Paired receipt task/order mismatch: ' + order)
        snapshot = Path(receipt['snapshot_path']).resolve(strict=True)
        if not snapshot.is_relative_to(directory.resolve()):
            raise ValueError('Paired snapshot escapes source task: ' + order)
        check_snapshot(snapshot, receipt['snapshot_id'])
        source_store = ROOT / 'runs/stores/matrix-v1' / f'Order_{order}_C2'
        state = read(source_store / 'state.json')
        if not state['frozen'] or state['success_only'] or state['active_snapshot_id'] != receipt['snapshot_id']:
            raise ValueError('Frozen source store does not match paired receipt: ' + order)
        active = (source_store / state['active_snapshot_path']).resolve(strict=True)
        if not active.is_relative_to(source_store.resolve()):
            raise ValueError('Source snapshot escapes store')
        check_snapshot(active, state['active_snapshot_id'])
        if read(directory / 'contract.json') != build_contract('L1_P24', 'final'):
            raise ValueError('P24 contract changed')
        mismatches = [name for name, expected in manifest['source_sha256'].items()
                      if digest(ROOT / 'integration' / name) != expected]
        evidence = read(Path(result['selected']['evaluation']['harness_evidence']))
        mismatches += ['harness/' + name for name, expected in evidence['harness_sha256'].items()
                       if digest(ROOT / 'harness' / name) != expected]
        if mismatches:
            raise ValueError('Source mismatch: ' + ', '.join(mismatches))
        references[order] = {'source_store': str(source_store), 'state_sha256': digest(source_store / 'state.json'),
                             'snapshot': str(active), 'snapshot_sha256': digest(active),
                             'snapshot_id': state['active_snapshot_id'],
                             'paired_receipt': str(directory / 'paired-receipt.json'),
                             'paired_receipt_sha256': digest(directory / 'paired-receipt.json'),
                             'paired_injection_tokens': receipt['injection_audit']['token_count']}
    # Check P49 uses the same final contract as the already completed held-out C2.
    sample_id = identity('matrix-v1-A-C2-L1_P49-held-k3', 'L1_P49', 'C2', 'Order_A')
    if read(RUNS / sample_id / 'contract.json') != build_contract('L1_P49', 'final'):
        raise ValueError('P49 contract changed')

    specs = [(o, 'C3', 'L1_P24', 3) for o in 'ABC']
    specs += [(o, 'C2', t, k) for t in ('L1_P49', 'L1_P24') for o in 'ABC' for k in (1, 6)]
    jobs, rows = [], []
    for index, (order, condition, task, top_k) in enumerate(specs):
        run = f'completion-20261109-{order}-{condition}-{task}-held-k{top_k}'
        canonical = f'matrix-v1-{order}-{condition}-{task}-held-k{top_k}'
        job_id = f'completion-20261109-{order.lower()}-{condition.lower()}-{task.lower()}-k{top_k}'
        order_name = 'Order_' + order
        for name in (run, canonical):
            target = RUNS / identity(name, task, condition, order_name)
            if target.exists():
                raise ValueError('Target identity already exists: ' + str(target))
        if (ROOT / 'runs/jobs' / job_id).exists():
            raise ValueError('Job identity already exists: ' + job_id)
        store = OUT / 'stores' / run
        args = ['--task', task, '--run-id', run, '--device', str(index % 4),
                '--condition', condition, '--order', order_name, '--episodes', '3',
                '--store-dir', str(store), '--freeze-store', '--top-k', str(top_k)]
        if condition == 'C3':
            args += ['--paired-c2-receipt', references[order]['paired_receipt']]
        job = {'job_id': job_id, 'module': 'integration.direct_campaign', 'arguments': args,
               'deadline': '2026-11-10T06:00:00+08:00'}
        jobs.append(job)
        rows.append({'run_id': run, 'canonical_id': canonical, 'job_id': job_id,
                     'task_id': task, 'condition': condition, 'order': order_name, 'top_k': top_k,
                     'device': index % 4, 'store': str(store),
                     'snapshot_id': references[order]['snapshot_id'],
                     'paired_receipt': references[order]['paired_receipt'] if condition == 'C3' else None,
                     'run_directory': str(RUNS / identity(run, task, condition, order_name))})

    prior = []
    for path in sorted(RUNS.glob('*/manifest.json')):
        run = read(path)['metadata']['run_id']
        budget = path.parent / 'budget.json'
        if run.startswith(('matrix-v1-', 'rerun-20261109-')) and budget.is_file():
            prior.append({'run_id': run, 'budget': str(budget), 'sha256': digest(budget)})
    OUT.mkdir()
    for row in rows:
        ref = references[row['order'][-1]]
        state_path = Path(ref['source_store']) / 'state.json'
        state = read(state_path)
        target = Path(row['store'])
        relative = Path(state['active_snapshot_path'])
        (target / relative).parent.mkdir(parents=True)
        shutil.copyfile(state_path, target / 'state.json')
        shutil.copyfile(ref['snapshot'], target / relative)
        if digest(target / 'state.json') != ref['state_sha256'] or digest(target / relative) != ref['snapshot_sha256']:
            raise ValueError('Isolated store copy mismatch: ' + row['run_id'])
    for batch in range(5):
        subset = jobs[3 * batch:3 * batch + 3]
        manifest = {'purpose': 'Remaining matrix cells, independent frozen snapshots; max three simultaneous jobs.',
                    'jobs': subset}
        (OUT / f'batch-{batch + 1}.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    record = {'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'references': references, 'tasks': rows, 'prior_budget_hashes': prior,
              'prior_archive_manifest_sha256': digest(ROOT / 'results/rerun_20261109_recovery/SHA256SUMS'),
              'note': 'Three active jobs limit bridge queue exposure; GPUs are rotated. Prior stores and ledgers are read only.'}
    (OUT / 'setup.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'destination': str(OUT), 'tasks': len(rows), 'batches': 5,
                      'prior_ledgers': len(prior), 'paired_tokens': {o: references[o]['paired_injection_tokens'] for o in references}}))


if __name__ == '__main__':
    main()
