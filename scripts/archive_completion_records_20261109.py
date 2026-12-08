"""Copy compact completion artifacts while leaving the original run trees intact."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    setup = json.loads((OUT / 'setup.json').read_text(encoding='utf-8'))
    retry_path = OUT / 'retries/setup.json'
    retry_setup = json.loads(retry_path.read_text(encoding='utf-8')) if retry_path.is_file() else {'tasks': [], 'preserved_interrupted_attempts': []}
    resource_setups = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT / 'retries').glob('resource-setup-*.json'))]
    rows = setup['tasks'] + retry_setup['tasks'] + [row for group in resource_setups for row in group['tasks']]
    preserved = {item['run_id'] for item in retry_setup['preserved_interrupted_attempts']}
    dest = OUT / 'task-records'
    manifest_path = OUT / 'task-records-manifest.json'
    if dest.exists():
        if not manifest_path.is_file():
            raise RuntimeError('Task record archive is incomplete; inspect it before continuing')
        existing = json.loads(manifest_path.read_text(encoding='utf-8'))
        if {item['run_id'] for item in existing} != {row['run_id'] for row in rows}:
            raise ValueError('Existing task archive has different run identities')
        specs = {row['run_id']: row for row in rows}
        for item in existing:
            base = (dest / item['run_id']).resolve(strict=True)
            if not base.is_relative_to(dest.resolve()):
                raise ValueError('Existing task archive escapes destination')
            for entry in item['files']:
                path = (base / entry['path']).resolve(strict=True)
                if not path.is_relative_to(base) or digest(path) != entry['sha256']:
                    raise ValueError('Existing task record hash mismatch')
                relative = Path(entry['path'])
                spec = specs[item['run_id']]
                source = ((ROOT / 'runs/jobs' / spec['job_id'] / relative.relative_to('job'))
                          if relative.parts[0] == 'job' else (Path(spec['run_directory']) / relative))
                if not source.is_file() or digest(source) != entry['sha256']:
                    raise ValueError('Existing task record no longer matches source')
        print(json.dumps({'tasks': len(existing), 'files': sum(len(x['files']) for x in existing),
                          'existing_archive_verified': True}))
        return
    for row in rows:
        directory = Path(row['run_directory']).resolve(strict=True)
        if not directory.is_relative_to(ROOT / 'runs/integration'):
            raise ValueError('Run escapes project')
        result = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
        if result['status'] != 'completed' and row['run_id'] not in preserved:
            raise ValueError('Task did not complete: ' + row['run_id'])
    dest.mkdir()
    manifest = []
    for row in rows:
        directory = Path(row['run_directory']).resolve(strict=True)
        names = ('manifest.json', 'result.json', 'budget.json', 'contract.json', 'gpu.json',
                 'paired-receipt.json', 'retrieval_audit.json', 'retrieval.jsonl',
                 'experience_injected.md', 'pre-task-snapshot.json')
        sources = [directory / name for name in names]
        sources += list(directory.glob('episode-*.json')) + list(directory.glob('candidate-*.py'))
        sources += list((directory / 'execution/evaluations').glob('*/harness.json'))
        sources += list((directory / 'execution/evaluations').glob('*/static-gate.json'))
        for area in ('evaluations', 'profiles'):
            sources += list((directory / 'execution' / area).glob('*/status.json'))
            sources += list((directory / 'execution' / area).glob('*/interference.json'))
        copied = []
        for path in sorted(set(sources)):
            if not path.is_file():
                continue
            source = path.resolve(strict=True)
            if not source.is_relative_to(directory) or source.name == 'pass.txt':
                raise ValueError('Task record escapes source')
            relative = path.relative_to(directory)
            target = dest / row['run_id'] / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
            if digest(source) != digest(target):
                raise ValueError('Task record copy mismatch')
            copied.append({'path': relative.as_posix(), 'sha256': digest(target)})
        jobdir = ROOT / 'runs/jobs' / row['job_id']
        for name in ('job.json', 'state.json', 'stdout.log', 'stderr.log', 'wrapper.stdout.log', 'wrapper.stderr.log'):
            source = jobdir / name
            if source.is_file():
                target = dest / row['run_id'] / 'job' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if digest(source) != digest(target):
                    raise ValueError('Job record copy mismatch')
                copied.append({'path': 'job/' + name, 'sha256': digest(target)})
        manifest.append({'run_id': row['run_id'], 'source': str(directory), 'files': copied})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'tasks': len(manifest), 'files': sum(len(x['files']) for x in manifest)}))


if __name__ == '__main__':
    main()
