"""Preserve a checksum-verified checkpoint using evidence already on the server."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='20261109_2312')
    options = parser.parse_args()
    if not re.fullmatch(r'[0-9]{8}_[0-9]{4}', options.label):
        raise ValueError('Invalid checkpoint label')
    target = OUT / ('checkpoint_' + options.label)
    if target.exists():
        raise RuntimeError('Checkpoint already exists')
    target.mkdir()
    for name in ('report.md', 'combined-summary.json', 'combined-experiments.csv', 'tensor-recheck.json',
                 'tensor-recheck-c3.json', 'setup.json', 'unknown-request-index.json'):
        source = OUT / name
        if source.is_file():
            shutil.copyfile(source, target / name)
    (target / 'retry-setup.json').write_bytes((OUT / 'retries/setup.json').read_bytes())
    for path in sorted((OUT / 'retries').glob('resource-setup-*.json')):
        shutil.copyfile(path, target / path.name)
    setup = json.loads((OUT / 'setup.json').read_text(encoding='utf-8'))
    retries = json.loads((OUT / 'retries/setup.json').read_text(encoding='utf-8'))
    copied = []
    resource_rows = [row for path in sorted((OUT / 'retries').glob('resource-setup-*.json'))
                     for row in json.loads(path.read_text(encoding='utf-8'))['tasks']]
    for row in setup['tasks'] + retries['tasks'] + resource_rows:
        directory = Path(row['run_directory'])
        result_path = directory / 'result.json'
        if not result_path.is_file():
            continue
        status = json.loads(result_path.read_text(encoding='utf-8')).get('status')
        if status == 'running':
            continue
        for name in ('manifest.json', 'result.json', 'budget.json', 'contract.json', 'paired-receipt.json',
                     'retrieval_audit.json', 'pre-task-snapshot.json'):
            source = directory / name
            if source.is_file():
                dest = target / 'task-records' / row['run_id'] / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
        copied.append({'run_id': row['run_id'], 'status': status})
    (target / 'checkpoint.json').write_text(json.dumps({
        'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'scope': 'Intermediate checkpoint; active retries and future cells are not claimed complete.',
        'terminal_attempts': copied}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rows = [digest(p) + '  ' + p.relative_to(target).as_posix() for p in sorted(target.rglob('*')) if p.is_file()]
    (target / 'SHA256SUMS').write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({'checkpoint': str(target), 'terminal_attempts': len(copied), 'files': len(rows)}))


if __name__ == '__main__':
    main()
