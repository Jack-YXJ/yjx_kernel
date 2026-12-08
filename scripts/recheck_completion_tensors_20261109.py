"""Read-only CPU recheck of completed rerun outputs, streamed over SSH."""

import datetime
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
RUNS = (ROOT / 'runs/integration').resolve()
sys.path.insert(0, str(ROOT))

import torch
from harness.contract import load_contract, make_plan
from harness.worker import compare_tensors


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def safe(path, base=RUNS):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(base) or path.name == 'pass.txt':
        raise ValueError('evidence outside permitted task tree')
    return path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('L1_P49', 'L1_P24'))
    parser.add_argument('--condition', choices=('C1', 'C2', 'C3'))
    options = parser.parse_args()
    torch.set_num_threads(1)
    began = time.monotonic()
    tasks, errors = [], []
    for manifest_path in sorted(RUNS.glob('*/manifest.json')):
        meta = read(manifest_path)['metadata']
        if not meta.get('run_id', '').startswith('completion-20261109-'):
            continue
        if options.task and meta.get('task_id') != options.task:
            continue
        if options.condition and meta.get('condition') != options.condition:
            continue
        result_path = manifest_path.parent / 'result.json'
        if not result_path.is_file():
            continue
        result = read(result_path)
        if result.get('status') != 'completed' or not result.get('selected'):
            continue
        row = {'run_id': meta['run_id'], 'checked_pairs': 0,
               'tensor_hash_checks': 0, 'result_sha256': digest(result_path)}
        try:
            task_root = manifest_path.parent.resolve()
            selected = result['selected']
            evidence_path = safe(selected['evaluation']['harness_evidence'], task_root)
            evidence_sha = digest(evidence_path)
            if evidence_sha != selected['evaluation']['harness_evidence_sha256']:
                raise ValueError('harness evidence hash mismatch')
            raw = read(evidence_path)
            evidence_dir = safe(raw['evidence_directory'], task_root)
            contract = load_contract(safe(evidence_dir / 'contract.json', task_root))
            row.update(evidence=str(evidence_path), evidence_sha256=evidence_sha)
            workers = raw['workers']
            hashes = {name: {c['id']: c['output_sha256'] for c in w['cases']}
                      for name, w in workers.items()}

            def tensor(worker, name, case_id=None):
                path = safe(evidence_dir / worker / name, task_root)
                if not path.is_file() or path.stat().st_size > 64 * 1024 ** 2:
                    raise ValueError('missing or oversized tensor file')
                if case_id is not None:
                    if digest(path) != hashes[worker][case_id]:
                        raise ValueError('saved tensor hash mismatch')
                    row['tensor_hash_checks'] += 1
                return torch.load(path, map_location='cpu', weights_only=True)

            for repeat in (0, 1):
                plan = make_plan(contract, raw['reference_sha256'], raw['seed'], repeat)
                candidate = f'candidate_{repeat}'
                if [case['id'] for case in workers[candidate]['cases']] != [case['id'] for case in plan]:
                    raise ValueError('candidate case list differs from contract plan')
                for case in plan:
                    cid = case['id']
                    reference = tensor('eager', cid + '.pt', cid)
                    for worker in (candidate, 'compile'):
                        compare_tensors(reference, tensor(worker, cid + '.pt', cid), contract)
                        row['checked_pairs'] += 1
            case = make_plan(contract, raw['reference_sha256'], raw['seed'], 0)[0]
            reference = tensor('eager', case['id'] + '.pt', case['id'])
            for worker in ('eager', 'compile', 'candidate_0', 'candidate_1'):
                compare_tensors(reference, tensor(worker, 'post_timing.pt'), contract)
                row['checked_pairs'] += 1
            row['status'] = 'saved_outputs_passed_contract_comparison'
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            row.update(status='error', error=str(exc))
            errors.append({'run_id': meta['run_id'], 'error': str(exc)})
        tasks.append(row)
    output = {'observed_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'scope': 'CPU comparison of saved tensors under the existing contract; no new GPU execution',
              'task_filter': options.task,
              'condition_filter': options.condition,
              'torch_version': torch.__version__, 'elapsed_seconds': round(time.monotonic() - began, 3),
              'tasks_checked': len(tasks), 'tensor_pairs_checked': sum(r['checked_pairs'] for r in tasks),
              'tensor_file_hash_checks': sum(r['tensor_hash_checks'] for r in tasks),
              'errors': errors, 'tasks': tasks}
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
