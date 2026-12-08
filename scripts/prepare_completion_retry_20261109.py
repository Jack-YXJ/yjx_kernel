"""Create explicitly requested fresh attempts without modifying unknown ledgers."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    setup = read(OUT / 'setup.json')
    target_root = OUT / 'retries'
    if target_root.exists() or (OUT / 'batch-6.json').exists():
        raise RuntimeError('Retry setup exists; inspect rather than repeat')
    rows, jobs, preserved = [], [], []
    for index, old in enumerate(setup['tasks'][6:9]):
        budget_path = Path(old['run_directory']) / 'budget.json'
        result_path = Path(old['run_directory']) / 'result.json'
        budget, result = read(budget_path), read(result_path)
        if not budget['unknown'] or budget['inflight'] or result['status'] == 'completed':
            raise ValueError('Expected an interrupted unknown-usage task: ' + old['run_id'])
        preserved.append({'run_id': old['run_id'], 'budget': str(budget_path),
                          'budget_sha256': digest(budget_path), 'result_sha256': digest(result_path)})
        order = old['order'][-1]
        task, condition, k = old['task_id'], old['condition'], old['top_k']
        run = f'completion-20261109-retry-{order}-{condition}-{task}-held-k{k}'
        job_id = f'completion-20261109-retry-{order.lower()}-{condition.lower()}-{task.lower()}-k{k}'
        identity = hashlib.sha256(json.dumps([run, task, condition, old['order']]).encode()).hexdigest()[:24]
        directory = ROOT / 'runs/integration' / identity
        if directory.exists() or (ROOT / 'runs/jobs' / job_id).exists():
            raise ValueError('Retry target already exists: ' + run)
        ref = setup['references'][order]
        state_path = Path(ref['source_store']) / 'state.json'
        state = read(state_path)
        if (not state['frozen'] or state['active_snapshot_id'] != old['snapshot_id']
                or digest(state_path) != ref['state_sha256'] or digest(Path(ref['snapshot'])) != ref['snapshot_sha256']):
            raise ValueError('Original frozen source changed: ' + order)
        store = target_root / 'stores' / run
        row = dict(old, run_id=run, job_id=job_id, device=index, store=str(store),
                   run_directory=str(directory), retry_of=old['run_id'])
        arguments = ['--task', task, '--run-id', run, '--device', str(index), '--condition', condition,
                     '--order', old['order'], '--episodes', '3', '--store-dir', str(store),
                     '--freeze-store', '--top-k', str(k)]
        jobs.append({'job_id': job_id, 'module': 'integration.direct_campaign', 'arguments': arguments,
                     'deadline': '2026-11-10T06:00:00+08:00'})
        rows.append(row)
    target_root.mkdir()
    for row in rows:
        ref = setup['references'][row['order'][-1]]
        source = Path(ref['source_store'])
        state = read(source / 'state.json')
        relative = Path(state['active_snapshot_path'])
        target = Path(row['store'])
        (target / relative).parent.mkdir(parents=True)
        shutil.copyfile(source / 'state.json', target / 'state.json')
        shutil.copyfile(ref['snapshot'], target / relative)
        if digest(target / 'state.json') != ref['state_sha256'] or digest(target / relative) != ref['snapshot_sha256']:
            raise ValueError('Retry copy mismatch: ' + row['run_id'])
    record = {'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'reason': 'User explicitly requested new attempts after connection interruption; unknown ledgers retained.',
              'tasks': rows, 'preserved_interrupted_attempts': preserved}
    (target_root / 'setup.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (OUT / 'batch-6.json').write_text(json.dumps({'purpose': 'Explicit new attempts, separately accounted',
                                                  'jobs': jobs}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'retry_tasks': len(rows), 'destination': str(target_root)}))


if __name__ == '__main__':
    main()
