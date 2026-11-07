"""CPU-only validation of the compile namespace fix; writes reviews only."""
import hashlib
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
names = ['harness/sandbox.py', 'harness/tests/test_sandbox.py', 'harness/worker.py',
         'harness/contract.py', 'harness/contract.json', 'harness/evaluate.py']


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


before = hashes()
from harness.sandbox import build_command, worker_environment

e = json.loads((ROOT / 'reviews/preflight-v3-remote-evidence.json').read_text(encoding='utf-8-sig'))
manifest = json.loads(e['files']['runs/preflight-sum-20261108-a1/harness-result-v3.evidence/compile.inputs/launch.json']['text'])
mounts = manifest['mounts']
targets = {mount['target']: mount['source'] for mount in mounts}
libraries = [mount['source'] for mount in mounts if mount['source'] in ('/lib', '/lib64', '/lib32')]
prefixes = [mount['source'] for mount in mounts if mount['type'] == 'ro-bind'
            and mount['source'] == mount['target'] and mount['source'] not in ['/usr', '/sys'] + libraries]
runtime = ['/etc/ld.so.cache', '/etc/alternatives', '/etc/localtime']
environment = worker_environment(manifest['command'][-7], manifest['gpu']['uuid'])
assert environment == dict(manifest['environment'], USER='yjx-worker', LOGNAME='yjx-worker')
command, new_mounts = build_command(
    bwrap=manifest['command'][0], python_executable=manifest['command'][-7],
    prefixes=prefixes, libraries=libraries,
    harness_files=[m['source'] for m in mounts if m['target'].startswith('/harness_src/')],
    source=targets['/input/source.py'], contract=targets['/input/contract.json'],
    request_path=targets['/input/request.json'], output_directory=targets['/work'],
    gpu_nodes=[m['source'] for m in mounts if m['type'] == 'dev-bind'],
    environment=environment, runtime_paths=runtime)


def strip_additions(command):
    cleaned = []
    index = 0
    while index < len(command):
        if command[index] == '--ro-bind' and command[index+1] in runtime:
            assert command[index+1] == command[index+2]
            index += 3
        elif command[index] == '--setenv' and command[index+1] in ('USER', 'LOGNAME'):
            assert command[index+2] == 'yjx-worker'
            index += 3
        else:
            cleaned.append(command[index])
            index += 1
    return cleaned


assert strip_additions(command) == manifest['command']
assert [m for m in new_mounts if m['source'] not in runtime] == mounts
assert all(m['type'] == 'ro-bind' for m in new_mounts if m['source'] in runtime)
assert max(i for i, word in enumerate(command) if word == '--ro-bind') < command.index('--remount-ro')

probe = json.loads((ROOT / 'reviews/compile-namespace-probe-evidence.json').read_text(encoding='utf-8-sig'))
rows = json.loads(probe['files']['runs/environment-probes/compile-namespace-v1/summary.json']['text'])
normalized = {}
for row in rows:
    path = '/data/weiruiyang2024/yjx_kernel/runs/environment-probes/compile-namespace-v1/' + row['variant']
    normalized[row['variant']] = [word.replace(path, '<OUTPUT>') for word in row['command']]
    individual = json.loads(probe['files']['runs/environment-probes/compile-namespace-v1/' + row['variant'] + '/result.json']['text'])
    assert individual == row
assert all(strip_additions(command) == normalized['current'] for command in normalized.values())

started = datetime.now(timezone.utc).isoformat()
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromName('harness.tests.test_sandbox'))
after = hashes()
v3 = json.loads(e['files']['runs/preflight-sum-20261108-a1/harness-result-v3.json']['text'])
assert all(before[name] == v3['harness_sha256'][Path(name).name]
           for name in ('harness/worker.py', 'harness/contract.py', 'harness/evaluate.py'))
assert before['harness/contract.json'] == 'd3160f91d26a5f1fbe40ad5cbf47623fda23c5d0911fb3fbef2cde9fcd4ef73f'
report = {'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
          'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
          'tests_passed': result.wasSuccessful(), 'source_sha256': before, 'sources_unchanged': before == after,
          'actual_v3_boundary_plus_only_fixed_identity_and_three_ro_paths': True,
          'runtime_mounts_precede_root_remount': True, 'probe_individuals_match_summary': True,
          'probe_commands_differ_only_in_declared_changes_and_output_dirs': True,
          'numeric_contract_worker_evaluate_unchanged': True, 'gpu_or_compiler_executed': False}
(ROOT / 'reviews/compile-boundary-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
(ROOT / 'reviews/compile-boundary-cpu.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(stream.getvalue())
print(json.dumps(report, indent=2))
sys.exit(0 if result.wasSuccessful() and before == after else 1)
