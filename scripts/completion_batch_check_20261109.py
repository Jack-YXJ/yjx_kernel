"""Check a completion batch before or after execution without changing its evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel')
sys.path.insert(0, str(ROOT))
from scripts.remote_job import status


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def resource_issues(directory, result):
    """Identify trusted evaluator evidence of external GPU contention."""
    markers = ('Selected GPU has an external compute process', 'GPU queue deadline exceeded', 'gpu_interference')
    issues = []
    for attempt in result.get('attempts', []):
        texts = [str(attempt.get('diagnostic', '')), str((attempt.get('profile') or {}).get('diagnostic', ''))]
        for text in texts:
            if any(marker in text for marker in markers):
                issues.append({'episode': attempt.get('episode'), 'reason': text})
    for path in (directory / 'execution').glob('**/status.json'):
        value = read(path)
        reason = str(value.get('reason', ''))
        if any(marker in reason for marker in markers):
            issues.append({'status_file': str(path), 'reason': reason})
    for path in (directory / 'execution').glob('**/interference.json'):
        issues.append({'interference_file': str(path), 'reason': 'gpu_interference'})
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('ready', 'monitor', 'inventory', 'finished'))
    parser.add_argument('batch', type=int, choices=range(1, 9))
    parser.add_argument('--index', type=int)
    parser.add_argument('--device-override', type=int, choices=range(0, 4))
    args = parser.parse_args()
    setup = read(ROOT / 'results/completion_20261109/setup.json')
    rows = (read(ROOT / 'results/completion_20261109/retries' / f'resource-setup-{args.batch - 3}.json')['tasks'] if args.batch in (7, 8) else
            read(ROOT / 'results/completion_20261109/retries/setup.json')['tasks'] if args.batch == 6
            else setup['tasks'][(args.batch - 1) * 3:args.batch * 3])
    if args.index is not None:
        if not 0 <= args.index < len(rows):
            raise ValueError('Job index outside batch')
        rows = [dict(rows[args.index])]
    if args.device_override is not None:
        if args.mode != 'ready' or args.index is None:
            raise ValueError('GPU override is only permitted for one readiness check')
        rows[0]['device'] = args.device_override
    errors, observations = [], []
    for row in rows:
        job = status(row['job_id'])
        directory = Path(row['run_directory'])
        info = {'job_id': row['job_id'], 'job_status': job['status']}
        if args.mode == 'ready':
            if job['status'] != 'missing' or directory.exists():
                errors.append(row['job_id'] + ': target already exists')
        elif args.mode == 'inventory':
            budget_path = directory / 'budget.json'
            if budget_path.is_file():
                budget = read(budget_path)
                info.update(unknown=bool(budget.get('unknown')), inflight=bool(budget.get('inflight')),
                            known_tokens=budget.get('total'))
            info['process_live'] = job.get('process_live', False)
            info['run_directory_exists'] = directory.exists()
        elif args.mode == 'monitor':
            if job['status'] in ('missing', 'failed'):
                errors.append(row['job_id'] + ': job is missing or failed')
            elif job['status'] in ('launched', 'running') and not job.get('process_live'):
                errors.append(row['job_id'] + ': wrapper is not live')
        else:
            if job['status'] != 'completed' or job.get('returncode') != 0:
                errors.append(row['job_id'] + ': job did not finish successfully')
            budget_path, result_path = directory / 'budget.json', directory / 'result.json'
            if not budget_path.is_file() or not result_path.is_file():
                errors.append(row['job_id'] + ': result or ledger missing')
            else:
                budget, result = read(budget_path), read(result_path)
                receipts = budget.get('receipts', [])
                known = [r['usage']['total_tokens'] for r in receipts if r.get('usage') is not None]
                info.update(result_status=result.get('status'), episodes=result.get('episodes'),
                            tokens=budget.get('total'), settled_calls=len(known),
                            unknown=budget.get('unknown'), inflight=bool(budget.get('inflight')))
                if (result.get('status') != 'completed' or result.get('episodes') != 3
                        or budget.get('unknown') or budget.get('inflight') or budget.get('overshoot')
                        or len(known) != len(receipts) or sum(known) != budget.get('total') or not known):
                    errors.append(row['job_id'] + ': incomplete run or unresolved usage')
                issues = resource_issues(directory, result)
                if issues:
                    info['resource_issues'] = issues
                    errors.append(row['job_id'] + ': external GPU contention affected evaluation')
        observations.append(info)
    busy = []
    if args.mode == 'monitor':
        busy = [{'job_id': x['job_id'], 'status': x['job_status']} for x in observations
                if x['job_status'] != 'completed']
    if args.mode == 'ready':
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                          '--format=csv,noheader,nounits'], text=True)
        devices = {int(a.strip()): (int(b.strip()), int(c.strip()))
                   for a, b, c in (line.split(',') for line in output.strip().splitlines())}
        uuid_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
        uuids = {int(a.strip()): b.strip() for a, b in (line.split(',') for line in uuid_rows.strip().splitlines())}
        compute_rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                                '--format=csv,noheader'], text=True)
        occupied = {line.split(',')[0].strip() for line in compute_rows.splitlines() if ',' in line}
        for row in rows:
            index = row['device']
            if index not in devices or devices[index][0] >= 512 or devices[index][1] != 0 or uuids.get(index) in occupied:
                busy.append({'gpu': index, 'measurement': devices.get(index)})
        listeners = subprocess.check_output(['ss', '-ltn'], text=True)
        if any(line.split()[3].endswith(':18723') for line in listeners.splitlines()[1:]):
            busy.append({'port': 18723, 'reason': 'already listening'})
    result = {'batch': args.batch, 'mode': args.mode, 'errors': errors, 'busy': busy,
              'jobs': observations, 'ready': not errors and not busy}
    print(json.dumps(result, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
