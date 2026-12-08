"""Bounded remote steps for the completion report and evidence bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'
SCRIPTS = ROOT / 'scripts'


def run(script, *args):
    result = subprocess.run([sys.executable, '-B', str(SCRIPTS / script), *args], cwd=ROOT,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(script + ' failed: ' + result.stderr[-4000:] + result.stdout[-4000:])
    return result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('recheck', 'summary', 'archive', 'verify', 'verify-remote'))
    args = parser.parse_args()
    if args.stage == 'recheck':
        data = run('recheck_completion_tensors_20261109.py')
        result = json.loads(data)
        if result['errors']:
            raise ValueError('Saved tensor recheck reported errors')
        setup = json.loads((OUT / 'setup.json').read_text(encoding='utf-8'))
        retry_path = OUT / 'retries/setup.json'
        retries = json.loads(retry_path.read_text(encoding='utf-8'))['tasks'] if retry_path.is_file() else []
        expected = 0
        resource_rows = [row for p in sorted((OUT / 'retries').glob('resource-setup-*.json'))
                         for row in json.loads(p.read_text(encoding='utf-8'))['tasks']]
        for row in setup['tasks'] + retries + resource_rows:
            path = Path(row['run_directory']) / 'result.json'
            if path.is_file():
                item = json.loads(path.read_text(encoding='utf-8'))
                expected += item.get('status') == 'completed' and bool(item.get('selected'))
        if result['tasks_checked'] != expected:
            raise ValueError('Saved tensor recheck does not cover all completed selected candidates')
        temporary = OUT / 'tensor-recheck.json.tmp'
        temporary.write_text(data, encoding='utf-8', newline='\n')
        temporary.replace(OUT / 'tensor-recheck.json')
        print(json.dumps({k: result[k] for k in ('tasks_checked', 'tensor_pairs_checked', 'errors')}))
    elif args.stage == 'summary':
        print(run('summarize_completion_20261109.py').strip())
    elif args.stage == 'archive':
        print(run('archive_completion_records_20261109.py').strip())
        target = OUT / 'tools'
        target.mkdir(exist_ok=True)
        for name in ('prepare_completion_20261109.py', 'prepare_completion_retry_20261109.py', 'prepare_resource_retry_20261109.py',
                     'prepare_single_completion_job_20261109.py', 'completion_batch_check_20261109.py',
                     'recheck_completion_tensors_20261109.py', 'summarize_completion_20261109.py',
                     'archive_completion_records_20261109.py', 'checksum_completion_20261109.py',
                     'finalize_completion_remote_20261109.py'):
            source, dest = SCRIPTS / name, target / name
            if dest.exists():
                if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(dest.read_bytes()).digest():
                    raise ValueError('Archived tool differs: ' + name)
            else:
                shutil.copyfile(source, dest)
    elif args.stage == 'verify':
        model_dir = OUT / 'model-requests'
        verify = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=model_dir,
                                capture_output=True, text=True)
        if verify.returncode:
            raise ValueError('Transferred model evidence failed checksum validation')
        index = json.loads((OUT / 'model-request-index.json').read_text(encoding='utf-8'))
        manifest = json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))
        if len(index['records']) != len(manifest['requests']):
            raise ValueError('Transferred model evidence count mismatch')
        print(run('checksum_completion_20261109.py').strip())
        verify = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=OUT,
                                capture_output=True, text=True)
        if verify.returncode:
            raise ValueError('Final bundle failed checksum validation')
        print(json.dumps({'model_requests': len(index['records']), 'checksums': 'passed'}))
    else:
        print(run('checksum_completion_20261109.py').strip())
        verify = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=OUT,
                                capture_output=True, text=True)
        if verify.returncode:
            raise ValueError('Final remote bundle failed checksum validation')
        print(json.dumps({'checksums': 'passed', 'local_model_evidence': 'not_uploaded'}))


if __name__ == '__main__':
    main()
