"""Extend only unstarted jobs to the original project deadline; retain prior manifests."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'
sys.path.insert(0, str(ROOT))
from scripts.remote_job import status


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    records = []
    for batch in (5, 7):
        path = OUT / f'batch-{batch}.json'
        backup = OUT / f'batch-{batch}-initial-deadline.json'
        if backup.exists():
            raise RuntimeError('Deadline backup exists; inspect before changing')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        for job in manifest['jobs']:
            if status(job['job_id'])['status'] != 'missing':
                raise ValueError('Cannot change an already started job')
        shutil.copyfile(path, backup)
        old_hash = digest(backup)
        for job in manifest['jobs']:
            job['deadline'] = '2026-11-11T23:59:00+08:00'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)
        records.append({'batch': batch, 'previous_sha256': old_hash, 'updated_sha256': digest(path),
                        'deadline': '2026-11-11T23:59:00+08:00'})
    (OUT / 'deadline-extension.json').write_text(json.dumps({'reason': 'Wait for shared GPU within original project deadline',
                                                              'batches': records}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'updated_batches': [r['batch'] for r in records]}))


if __name__ == '__main__':
    main()
