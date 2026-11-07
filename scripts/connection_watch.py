import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PERTH = datetime.timezone(datetime.timedelta(hours=8))


def save_state(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def probe(alias):
    arguments = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ConnectionAttempts=1', alias, 'true']
    started = time.monotonic()
    try:
        result = subprocess.run(arguments, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
        return {'connected': result.returncode == 0, 'returncode': result.returncode, 'detail': result.stderr.strip()[:1200], 'elapsed_seconds': round(time.monotonic() - started, 3)}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'connected': False, 'returncode': None, 'detail': f'{type(error).__name__}: {error}', 'elapsed_seconds': round(time.monotonic() - started, 3)}


def run(alias, interval, deadline):
    log_directory = ROOT / 'logs'
    log_directory.mkdir(exist_ok=True)
    lock_path = log_directory / 'connection-watch.lock'
    with lock_path.open('a+b') as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        attempt = 0
        while datetime.datetime.now(PERTH) < deadline:
            attempt += 1
            result = probe(alias)
            observed = datetime.datetime.now(PERTH)
            next_attempt = min(observed + datetime.timedelta(seconds=interval), deadline)
            result.update(observed_at=observed.isoformat(), next_attempt_at=next_attempt.isoformat(), attempt=attempt, pid=os.getpid(), alias=alias, interval_seconds=interval, deadline=deadline.isoformat(), purpose='SSH connectivity only; no experiment restart or model process supervision')
            with (log_directory / 'reconnect.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            save_state(log_directory / 'reconnect-state.json', result)
            if previous is None or previous != result['connected']:
                print(json.dumps(result, ensure_ascii=False), flush=True)
            previous = result['connected']
            remaining = (next_attempt - datetime.datetime.now(PERTH)).total_seconds()
            if remaining > 0:
                time.sleep(remaining)
        save_state(log_directory / 'reconnect-state.json', {'status': 'deadline_reached', 'pid': os.getpid(), 'observed_at': datetime.datetime.now(PERTH).isoformat(), 'attempts': attempt})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--alias', default='MyProject')
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--deadline', default='2026-11-11T23:59:00+08:00')
    parser.add_argument('--once', action='store_true')
    options = parser.parse_args()
    if options.interval < 300:
        parser.error('Reconnect interval must be at least five minutes')
    deadline = datetime.datetime.fromisoformat(options.deadline)
    if deadline.utcoffset() is None:
        parser.error('Deadline must include timezone')
    if options.once:
        result = probe(options.alias)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result['connected'] else 1
    run(options.alias, options.interval, deadline)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
