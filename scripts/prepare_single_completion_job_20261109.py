"""Record a single unstarted cell assigned to a currently idle physical GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'
sys.path.insert(0, str(ROOT))
from scripts.remote_job import status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batch', type=int, choices=(5, 7, 8))
    parser.add_argument('index', type=int)
    parser.add_argument('device', type=int, choices=range(4))
    args = parser.parse_args()
    source_path = OUT / f'batch-{args.batch}.json'
    source = json.loads(source_path.read_text(encoding='utf-8'))
    if not 0 <= args.index < len(source['jobs']):
        raise ValueError('Job index outside batch')
    job = source['jobs'][args.index]
    if status(job['job_id'])['status'] != 'missing':
        raise ValueError('Job already exists; do not relaunch')
    arguments = list(job['arguments'])
    def value(option):
        return arguments[arguments.index(option) + 1]
    identity = hashlib.sha256(json.dumps([value('--run-id'), value('--task'), value('--condition'), value('--order')]).encode()).hexdigest()[:24]
    if (ROOT / 'runs/integration' / identity).exists():
        raise ValueError('Task directory already exists')
    prior_device = value('--device')
    arguments[arguments.index('--device') + 1] = str(args.device)
    single = dict(job, arguments=arguments)
    target = OUT / 'single-jobs' / f'batch-{args.batch}-index-{args.index}.json'
    payload = {'purpose': 'One isolated cell on an idle A30, with original model and contract.',
               'source_batch': args.batch, 'source_index': args.index,
               'original_device': prior_device, 'assigned_device': args.device, 'jobs': [single]}
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        previous = json.loads(target.read_text(encoding='utf-8'))
        if previous != payload:
            raise ValueError('Single-job plan exists with different settings')
    else:
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'manifest': str(target), 'job_id': job['job_id'], 'device': args.device}))


if __name__ == '__main__':
    main()
