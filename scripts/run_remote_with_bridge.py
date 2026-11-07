import argparse
import datetime
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.chat_bridge import make_server
from agent.codex_backend import BackendConfig, CodexBackend, probe_cli


def write_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def ssh_command(ssh, command):
    return [str(ssh), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'MyProject', command]


def remote_call(ssh, command, payload=None):
    result = subprocess.run(ssh_command(ssh, command), input=json.dumps(payload).encode() if payload is not None else b'', capture_output=True, timeout=25)
    if result.returncode:
        raise ConnectionError(f'SSH command failed with exit {result.returncode}')
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--codex-bin', type=Path, required=True)
    parser.add_argument('--ssh-bin', type=Path, default=Path('C:/Windows/System32/OpenSSH/ssh.exe'))
    parser.add_argument('--job', type=Path)
    parser.add_argument('--health-only', action='store_true')
    options = parser.parse_args()
    if options.health_only == bool(options.job):
        parser.error('Choose --health-only or --job')
    configuration = BackendConfig(model=options.model, codex_bin=options.codex_bin)
    backend = CodexBackend(configuration, cli_version=probe_cli(configuration))
    secret = secrets.token_urlsafe(32)
    server = make_server(backend, secret, 18723)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    state_path = logs / 'bridge-supervisor.json'
    job = json.loads(options.job.read_text(encoding='utf-8-sig')) if options.job else None
    tunnel = None
    launched = False
    last_state = None
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    try:
        with (logs / 'bridge-tunnel.stderr.log').open('ab') as tunnel_log:
            while True:
                if tunnel is None or tunnel.poll() is not None:
                    tunnel = subprocess.Popen([str(options.ssh_bin), '-N', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3', '-R', '127.0.0.1:18723:127.0.0.1:18723', 'MyProject'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=tunnel_log, creationflags=flags)
                    time.sleep(2)
                try:
                    if tunnel.poll() is not None:
                        raise ConnectionError('Reverse SSH tunnel is not running')
                    if not launched:
                        command = "python3 -c 'import json,sys,urllib.request; values=json.load(sys.stdin); request=urllib.request.Request(\"http://127.0.0.1:18723/health\",headers={\"Authorization\":\"Bearer \"+values[\"key\"]}); print(urllib.request.urlopen(request,timeout=15).read().decode())'"
                        health = remote_call(options.ssh_bin, command, {'key': secret})
                        if health.get('model') != options.model:
                            raise RuntimeError('Remote endpoint model differs from fixed model')
                        state = {'status': 'connected', 'supervisor_pid': os.getpid(), 'tunnel_pid': tunnel.pid, 'model': options.model, 'remote_health': health, 'observed_at': datetime.datetime.now().astimezone().isoformat()}
                        write_json(state_path, state)
                        if options.health_only:
                            print(json.dumps(state), flush=True)
                            return
                        state = remote_call(options.ssh_bin, 'python3 -B /data/weiruiyang2024/yjx_kernel/scripts/remote_job.py launch', {'job': job, 'environment': {'YJX_BRIDGE_KEY': secret}})
                        launched = True
                    else:
                        state = remote_call(options.ssh_bin, 'python3 -B /data/weiruiyang2024/yjx_kernel/scripts/remote_job.py status ' + job['job_id'])
                    state.update(supervisor_pid=os.getpid(), tunnel_pid=tunnel.pid, model=options.model)
                    write_json(state_path, state)
                    if state.get('status') != last_state:
                        print(json.dumps(state), flush=True)
                        last_state = state.get('status')
                    if state.get('status') in {'completed', 'failed'}:
                        return
                    if state.get('status') == 'missing' or state.get('process_live') is False:
                        raise RuntimeError('Job wrapper is no longer live without a terminal result; inspect before resuming')
                    time.sleep(20)
                except (ConnectionError, subprocess.TimeoutExpired, OSError) as error:
                    state = {'status': 'connection_wait', 'error_type': type(error).__name__, 'supervisor_pid': os.getpid(), 'tunnel_pid': tunnel.pid, 'retry_seconds': 300, 'job_launched': launched, 'observed_at': datetime.datetime.now().astimezone().isoformat()}
                    write_json(state_path, state)
                    print(json.dumps(state), flush=True)
                    time.sleep(300)
    finally:
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=10)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)


if __name__ == '__main__':
    main()
