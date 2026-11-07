"""CPU-only review: no bwrap/GPU execution, writes limited to reviews."""
import hashlib
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FILES = ['harness/sandbox.py', 'harness/tests/test_sandbox.py', 'harness/contract.py',
         'harness/contract.json', 'harness/worker.py', 'harness/evaluate.py']


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}


before = hashes()
from harness.sandbox import build_command

evidence = json.loads((ROOT / 'reviews/preflight-v2-remote-evidence.json').read_text(encoding='utf-8-sig'))
name = 'runs/preflight-sum-20261108-a1/harness-result-v2.evidence/eager.inputs/launch.json'
manifest = json.loads(evidence['files'][name]['text'])
mounts = manifest['mounts']
targets = {mount['target']: mount['source'] for mount in mounts}
libraries = [mount['source'] for mount in mounts if mount['source'] in ('/lib', '/lib64', '/lib32')]
prefixes = [mount['source'] for mount in mounts if mount['type'] == 'ro-bind'
            and mount['source'] == mount['target'] and mount['source'] not in ['/usr', '/sys'] + libraries]
command, generated_mounts = build_command(
    bwrap=manifest['command'][0], python_executable=manifest['command'][-7],
    prefixes=prefixes, libraries=libraries,
    harness_files=[mount['source'] for mount in mounts if mount['target'].startswith('/harness_src/')],
    source=targets['/input/source.py'], contract=targets['/input/contract.json'],
    request_path=targets['/input/request.json'], output_directory=targets['/work'],
    gpu_nodes=[mount['source'] for mount in mounts if mount['type'] == 'dev-bind'],
    environment=manifest['environment'])
expected = list(manifest['command'])
index = next(i for i in range(len(expected) - 1) if expected[i:i+2] == ['--remount-ro', '/proc'])
del expected[index:index+2]
equivalent = command == expected and generated_mounts == mounts

stream = io.StringIO()
started = datetime.now(timezone.utc).isoformat()
suite = unittest.defaultTestLoader.loadTestsFromName('harness.tests.test_sandbox')
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
after = hashes()
original = json.loads((ROOT / 'reviews/contract-resumed-static-evidence.json').read_text())['source_sha256']
measurement_unchanged = all(before[name] == original[name] for name in
                            ('harness/contract.py', 'harness/contract.json', 'harness/worker.py'))
report = {'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
          'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
          'tests_passed': result.wasSuccessful(), 'source_sha256': before,
          'sources_unchanged': before == after,
          'actual_v2_launch_reconstruction_diff_only_remove_proc_remount': equivalent,
          'numeric_contract_and_worker_unchanged': measurement_unchanged,
          'gpu_or_bwrap_executed': False}
(ROOT / 'reviews/proc-boundary-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
(ROOT / 'reviews/proc-boundary-cpu.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(stream.getvalue())
print(json.dumps(report, indent=2))
sys.exit(0 if result.wasSuccessful() and before == after and equivalent and measurement_unchanged else 1)
