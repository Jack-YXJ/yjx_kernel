"""Create fresh attempts for cells affected by verified external GPU contention."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'
sys.path.insert(0, str(ROOT))
from scripts.completion_batch_check_20261109 import resource_issues, status


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batch', type=int, choices=(4, 5))
    args = parser.parse_args()
    setup = read(OUT / 'setup.json')
    resource_batch = args.batch + 3
    record_path = OUT / 'retries' / f'resource-setup-{args.batch}.json'
    manifest_path = OUT / f'batch-{resource_batch}.json'
    if record_path.exists() and manifest_path.exists():
        existing, manifest = read(record_path), read(manifest_path)
        if (existing['source_batch'] != args.batch or
                {row['job_id'] for row in existing['tasks']} != {job['job_id'] for job in manifest['jobs']}):
            raise ValueError('Existing resource retry plan differs')
        for item in existing['preserved_attempts']:
            budget_path = Path(item['budget'])
            if digest(budget_path) != item['budget_sha256'] or digest(budget_path.parent / 'result.json') != item['result_sha256']:
                raise ValueError('Existing resource retry source changed')
        for row in existing['tasks']:
            ref = setup['references'][row['order'][-1]]
            state = read(Path(row['store']) / 'state.json')
            snapshot = (Path(row['store']) / state['active_snapshot_path']).resolve(strict=True)
            if state['active_snapshot_id'] != row['snapshot_id'] or digest(snapshot) != ref['snapshot_sha256']:
                raise ValueError('Existing resource retry snapshot changed')
        print(json.dumps({'source_batch': args.batch, 'retry_batch': resource_batch,
                          'retry_tasks': len(existing['tasks']), 'existing_plan_verified': True}))
        return
    if record_path.exists() or manifest_path.exists():
        raise RuntimeError('Resource retry setup is partial; inspect before continuing')
    originals = setup['tasks'][(args.batch - 1) * 3:args.batch * 3]
    affected = []
    for old in originals:
        job = status(old['job_id'])
        directory = Path(old['run_directory'])
        result, budget = read(directory / 'result.json'), read(directory / 'budget.json')
        if (job['status'] != 'completed' or result['status'] != 'completed'
                or budget['unknown'] or budget['inflight'] or budget['overshoot']):
            raise ValueError('Batch has unsettled or incomplete usage; no automatic retry')
        issues = resource_issues(directory, result)
        if issues:
            affected.append((old, issues))
    if not affected:
        raise ValueError('No verified external GPU contention in this batch')
    rows, jobs, preserved = [], [], []
    for index, (old, issues) in enumerate(affected):
        order, task, condition, k = old['order'][-1], old['task_id'], old['condition'], old['top_k']
        run = f'completion-20261109-resource-retry-{order}-{condition}-{task}-held-k{k}'
        job_id = f'completion-20261109-resource-retry-{order.lower()}-{condition.lower()}-{task.lower()}-k{k}'
        identity = hashlib.sha256(json.dumps([run, task, condition, old['order']]).encode()).hexdigest()[:24]
        directory = ROOT / 'runs/integration' / identity
        if directory.exists() or (ROOT / 'runs/jobs' / job_id).exists():
            raise ValueError('Resource retry target exists: ' + run)
        ref = setup['references'][order]
        state_path = Path(ref['source_store']) / 'state.json'
        state = read(state_path)
        if (not state['frozen'] or state['active_snapshot_id'] != old['snapshot_id']
                or digest(state_path) != ref['state_sha256'] or digest(Path(ref['snapshot'])) != ref['snapshot_sha256']):
            raise ValueError('Frozen source changed')
        store = OUT / 'retries' / 'resource-stores' / run
        row = dict(old, run_id=run, job_id=job_id, device=index, store=str(store),
                   run_directory=str(directory), retry_of=old['run_id'], retry_reason='external_gpu_contention')
        arguments = ['--task', task, '--run-id', run, '--device', str(index), '--condition', condition,
                     '--order', old['order'], '--episodes', '3', '--store-dir', str(store),
                     '--freeze-store', '--top-k', str(k)]
        jobs.append({'job_id': job_id, 'module': 'integration.direct_campaign', 'arguments': arguments,
                     'deadline': '2026-11-11T23:59:00+08:00'})
        rows.append(row)
        old_dir = Path(old['run_directory'])
        preserved.append({'run_id': old['run_id'], 'budget': str(old_dir / 'budget.json'),
                          'budget_sha256': digest(old_dir / 'budget.json'),
                          'result_sha256': digest(old_dir / 'result.json'), 'resource_issues': issues})
    for row in rows:
        ref = setup['references'][row['order'][-1]]
        source = Path(ref['source_store'])
        state = read(source / 'state.json')
        relative = Path(state['active_snapshot_path'])
        target = Path(row['store'])
        (target / relative).parent.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source / 'state.json', target / 'state.json')
        shutil.copyfile(ref['snapshot'], target / relative)
        if digest(target / 'state.json') != ref['state_sha256'] or digest(target / relative) != ref['snapshot_sha256']:
            raise ValueError('Resource retry store copy mismatch')
    record = {'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'reason': 'Explicitly requested completion; fresh attempts after verified external GPU contention.',
              'source_batch': args.batch, 'tasks': rows, 'preserved_attempts': preserved}
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest_path.write_text(json.dumps({'purpose': 'Resource-contended cells, independent attempts',
                                         'jobs': jobs}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'source_batch': args.batch, 'retry_batch': resource_batch, 'retry_tasks': len(rows)}))


if __name__ == '__main__':
    main()
