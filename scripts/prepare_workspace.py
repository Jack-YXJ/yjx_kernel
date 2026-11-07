import datetime
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile


PROJECT = Path('/data/weiruiyang2024/yjx_kernel')
TEAM = Path('/data/weiruiyang2024/starmind')


def archive_source(source, target, selections):
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite existing source snapshot: {target}')
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    paths = [relative for relative in selections if (source / relative).exists()]
    archive = subprocess.check_output(['git', '-C', str(source), 'archive', '--format=tar', revision, *paths])
    target.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        for member in bundle.getmembers():
            resolved = (target / member.name).resolve()
            if not resolved.is_relative_to(target.resolve()) or member.issym() or member.islnk():
                raise ValueError(f'Unsafe archive member: {member.name}')
        bundle.extractall(target, filter='data')
    return {'source': str(source), 'revision': revision, 'selected_paths': paths, 'archive_sha256': hashlib.sha256(archive).hexdigest()}


def main():
    if PROJECT.resolve() != PROJECT or not (PROJECT / 'AGENTS.md').is_file():
        raise RuntimeError('Expected existing authorized project and rules')
    for relative in ['logs', '.cache/tmp', '.cache/cuda', '.cache/triton', '.cache/torchinductor', '.cache/torch_extensions', '.cache/xdg', 'vendor']:
        (PROJECT / relative).mkdir(parents=True, exist_ok=True)
    manifest = {'created_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(), 'sources': {}}
    for name, selections in [
        ('atrex-kernel-agent', ['src', 'packages', 'pyproject.toml', 'README.md', 'LICENSE']),
        ('KernelBench', ['KernelBench', 'src', 'pyproject.toml', 'README.md', 'LICENSE']),
    ]:
        manifest['sources'][name] = archive_source(TEAM / 'third_party' / name, PROJECT / 'vendor' / name, selections)
    target = PROJECT / 'vendor/starmind/baseline'
    if target.exists():
        raise FileExistsError('Team snapshot already exists')
    copies = {}
    for source in (TEAM / 'baseline').rglob('*'):
        relative = source.relative_to(TEAM)
        if source.is_file() and source.suffix in {'.py', '.md', '.ts', '.mjs', '.patch'} and not {'__pycache__', 'runtime-records'}.intersection(source.parts):
            destination = PROJECT / 'vendor/starmind' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            copies[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest['sources']['starmind'] = {'source': str(TEAM), 'revision': subprocess.check_output(['git', '-C', str(TEAM), 'rev-parse', 'HEAD'], text=True).strip(), 'files_sha256': copies, 'snapshot_type': 'working-tree-files; hashes authoritative for uncommitted changes'}
    manifest['python_dependency'] = {'path': str(TEAM / '.venv/bin/python'), 'mode': 'read-only interpreter and packages; run -B; all experiment caches redirected under yjx_kernel'}
    (PROJECT / 'vendor/sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'vendor_ready': True, 'copied_team_files': len(copies), 'sources_manifest': str(PROJECT / 'vendor/sources.json')}))


if __name__ == '__main__':
    main()
