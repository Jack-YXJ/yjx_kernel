import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


ROOT = Path('/data/weiruiyang2024/yjx_kernel')
PYTHON = Path('/data/weiruiyang2024/starmind/.venv/bin/python')
PERTH = datetime.timezone(datetime.timedelta(hours=8))


def now():
    return datetime.datetime.now(PERTH).isoformat()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def job_path(identifier):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}', identifier):
        raise ValueError('Invalid job identifier')
    return ROOT / 'runs/jobs' / identifier


def alive(pid, identifier):
    if type(pid) is not int:
        return False
    command = Path(f'/proc/{pid}/cmdline')
    if not command.exists():
        return False
    words = command.read_bytes().split(b'\0')
    return str(Path(__file__)).encode() in words and identifier.encode() in words and b'run' in words


def status(identifier):
    directory = job_path(identifier)
    path = directory / 'state.json'
    if not path.exists():
        return {'job_id': identifier, 'status': 'missing'}
    state = json.loads(path.read_text())
    state['process_live'] = alive(state.get('wrapper_pid'), identifier)
    return state


def launch(payload):
    import fcntl
    if set(payload) != {'job', 'environment'}:
        raise ValueError('Expected job and environment fields')
    job = payload['job']
    identifier = job['job_id']
    module = job['module']
    if module != 'harness.evaluate' and not re.fullmatch(r'integration\.[a-zA-Z_][a-zA-Z0-9_.]*', module):
        raise ValueError('Only a project integration module or harness.evaluate may be launched')
    source = ROOT.joinpath(*module.split('.')).with_suffix('.py')
    if not source.is_file() or source.resolve() != source:
        raise ValueError('The requested integration entry point is not installed')
    arguments = job.get('arguments', [])
    if not isinstance(arguments, list) or not all(isinstance(value, str) for value in arguments):
        raise ValueError('Arguments must be strings')
    environment_keys = set(payload['environment'])
    if module == 'harness.evaluate' and not environment_keys:
        pass
    elif environment_keys != {'YJX_BRIDGE_KEY'} or len(payload['environment']['YJX_BRIDGE_KEY']) < 24:
        raise ValueError('Expected the ephemeral bridge key only')
    deadline = datetime.datetime.fromisoformat(job['deadline'])
    if deadline.utcoffset() is None or deadline > datetime.datetime(2026, 11, 11, 23, 59, tzinfo=PERTH):
        raise ValueError('Deadline exceeds the project deadline')
    if deadline <= datetime.datetime.now(PERTH):
        raise ValueError('Job deadline has already passed')
    directory = job_path(identifier)
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    with (directory / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = directory / 'job.json'
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous['job_sha256'] != fingerprint:
                raise ValueError('Existing job identifier has different settings')
            return status(identifier)
        command = [str(PYTHON), '-B', '-m', module, *arguments]
        if module == 'harness.evaluate':
            if '--device' not in arguments or arguments.index('--device') + 1 >= len(arguments):
                raise ValueError('Harness job requires an explicit physical GPU')
            device = arguments[arguments.index('--device') + 1]
            if not device.isdecimal():
                raise ValueError('Invalid GPU index')
            identifier_text = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
            if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', identifier_text):
                raise ValueError('Ambiguous physical GPU UUID')
            for area in ('integration', 'baseline1'):
                gpu_lock = ROOT / '.cache' / area / (identifier_text + '.lock')
                gpu_lock.parent.mkdir(parents=True, exist_ok=True)
                command = ['/usr/bin/flock', '-n', '-E', '75', str(gpu_lock), *command]
        write_json(manifest, {'job': job, 'job_sha256': fingerprint, 'launched_at': now(), 'command': command})
        environment = dict(os.environ)
        environment.update(payload['environment'])
        environment.update(PYTHONDONTWRITEBYTECODE='1', YJX_BRIDGE_URL='http://127.0.0.1:18723/v1')
        for variable, relative in {'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'xdg', 'CUDA_CACHE_PATH': 'cuda', 'TRITON_CACHE_DIR': 'triton', 'TORCHINDUCTOR_CACHE_DIR': 'torchinductor', 'TORCH_EXTENSIONS_DIR': 'torch_extensions'}.items():
            path = ROOT / '.cache' / relative
            path.mkdir(parents=True, exist_ok=True)
            environment[variable] = str(path)
        try:
            with (directory / 'wrapper.stdout.log').open('ab') as stdout, (directory / 'wrapper.stderr.log').open('ab') as stderr:
                process = subprocess.Popen([str(PYTHON), '-B', str(Path(__file__)), 'run', identifier], cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError as error:
            state = {'job_id': identifier, 'status': 'failed', 'reason': 'wrapper_start_failed', 'error_type': type(error).__name__, 'job_sha256': fingerprint, 'updated_at': now()}
            write_json(directory / 'state.json', state)
            return state
        state = {'job_id': identifier, 'status': 'launched', 'wrapper_pid': process.pid, 'job_sha256': fingerprint, 'updated_at': now(), 'log_directory': str(directory)}
        write_json(directory / 'state.json', state)
        return state


def run(identifier):
    import fcntl
    directory = job_path(identifier)
    with (directory / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads((directory / 'job.json').read_text())
        state = json.loads((directory / 'state.json').read_text())
    job = manifest['job']
    deadline = datetime.datetime.fromisoformat(job['deadline'])
    started = time.monotonic()
    with (directory / 'stdout.log').open('ab') as stdout, (directory / 'stderr.log').open('ab') as stderr:
        try:
            process = subprocess.Popen(manifest['command'], cwd=ROOT, env=dict(os.environ), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError as error:
            state.update(status='failed', reason='integration_start_failed', error_type=type(error).__name__, updated_at=now())
            write_json(directory / 'state.json', state)
            return
        state.update(status='running', child_pid=process.pid, started_at=now(), updated_at=now())
        write_json(directory / 'state.json', state)
        reason = None
        while process.poll() is None:
            if datetime.datetime.now(PERTH) >= deadline:
                reason = 'deadline_reached'
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(1)
        if process.returncode == 75 and job['module'] == 'harness.evaluate':
            reason = 'gpu_lock_busy'
        state.update(status='completed' if process.returncode == 0 else 'failed', returncode=process.returncode, reason=reason, finished_at=now(), updated_at=now(), wall_seconds=time.monotonic() - started)
        write_json(directory / 'state.json', state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch', 'status', 'run'])
    parser.add_argument('job_id', nargs='?')
    options = parser.parse_args()
    if options.action == 'launch':
        print(json.dumps(launch(json.load(sys.stdin))))
    elif options.action == 'status':
        print(json.dumps(status(options.job_id)))
    else:
        run(options.job_id)


if __name__ == '__main__':
    main()
