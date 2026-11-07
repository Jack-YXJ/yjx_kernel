"""CPU-only controller wiring tests. All process/timing rows are explicit fixtures.

Never runs worker.run, torch, a candidate, bwrap, nvidia-smi, or a model.
Temporary fixture files live under reviews and are removed; no experiment output
is generated. Existing real small-probe traces are used only as parser inputs.
"""
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'reviews'
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
FILES = ['harness/worker.py', 'harness/evaluate.py', 'harness/trace.py',
         'harness/contract.py', 'harness/contract.json', 'harness/metrics.py']


def hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}


BEFORE = hashes()
import harness.evaluate as controller
import harness.worker as worker
from harness.contract import EvidenceError, sha256, trace_audit
from harness.trace import TraceCaptureError, case_trace
from harness.metrics import aggregate

EVIDENCE = json.loads((P/'ncu-and-profiler-session-evidence.json').read_text(encoding='utf-8-sig'))
RAW = json.loads(EVIDENCE['files']['runs/environment-probes/profiler-session-v1/persistent/full.trace.json']['text'])


class WiringReview(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.cpu-controller-fixture-', dir=P)
        self.directory = Path(self.temporary.name).resolve()
        assert self.directory.is_relative_to(P.resolve())
        self.addCleanup(self.temporary.cleanup)
        self.cases = [{'id': str(i), 'seed': 42+i, 'shape': [2, 257, 33],
                       'kind': 'CPU-fixture-only', 'dtype': 'float32'} for i in range(3)]
        self.request = {'directory': str(self.directory), 'source_sha256': 'CPU-fixture-source-not-executed',
                        'role': 'candidate', 'cases': self.cases}
        self.raw = copy.deepcopy(RAW)
        self.result = {'pid': 123, 'source_sha256': self.request['source_sha256'],
                       'isolation_observed': {'readonly_probes_passed': True}, 'cases': [],
                       'timing': {'samples_ms': [1.0]*100, 'median_ms': 1.0, 'warmup': 10}, 'audit': []}
        for case in self.cases:
            path = self.directory/(case['id']+'.pt')
            path.write_bytes(b'CPU hash-protocol fixture; not a tensor or experimental result')
            self.result['cases'].append(dict(case, output_sha256=sha256(path)))
        self.rebuild()

    def save(self):
        (self.directory/'worker.json').write_text(json.dumps(self.result), encoding='utf-8')

    def rebuild(self):
        path = self.directory/'full.trace.json'
        path.write_text(json.dumps(self.raw), encoding='utf-8')
        digest = sha256(path)
        self.result['full_trace_sha256'] = digest
        self.result['audit'] = []
        for case in self.cases:
            selected = case_trace(self.raw, 'yjx_case_'+case['id'])
            selected['yjx_case']['full_trace_sha256'] = digest
            path = self.directory/(case['id']+'.trace.json')
            path.write_text(json.dumps(selected), encoding='utf-8')
            self.result['audit'].append(dict(case=case['id'], trace_sha256=sha256(path), **trace_audit(selected)))
        self.save()

    def run_controller(self, code=0):
        process = SimpleNamespace(pid=999, wait=lambda timeout: code)
        with patch('harness.sandbox.prepare', return_value=(['CPU-fixture-never-launched'], {'fixture': True})), \
             patch.object(controller.subprocess, 'Popen', return_value=process):
            return controller._run_worker(self.request, {'fixture': True}, 1)

    def test_real_raw_slice_reconstruction_accepts_consistent_evidence(self):
        result = self.run_controller()
        self.assertEqual(len(result['audit']), 3)
        self.assertEqual([item['kernel_count'] for item in result['audit']], [2, 2, 2])

    def test_changed_slice_even_with_updated_file_hash_is_rejected(self):
        path = self.directory/'1.trace.json'
        selected = json.loads(path.read_text())
        selected['traceEvents'] = [event for event in selected['traceEvents'] if event.get('cat') != 'kernel']
        path.write_text(json.dumps(selected), encoding='utf-8')
        self.result['audit'][1]['trace_sha256'] = sha256(path)
        self.save()
        with self.assertRaisesRegex(EvidenceError, 'independently reconstructed'):
            self.run_controller()

    def test_other_case_slice_cannot_substitute_case1(self):
        path = self.directory/'1.trace.json'
        path.write_bytes((self.directory/'0.trace.json').read_bytes())
        self.result['audit'][1]['trace_sha256'] = sha256(path)
        self.save()
        with self.assertRaisesRegex(EvidenceError, 'independently reconstructed'):
            self.run_controller()

    def test_forged_kernel_count_is_rejected(self):
        self.result['audit'][1]['kernel_count'] = 999
        self.save()
        with self.assertRaisesRegex(EvidenceError, 'Recorded case audit differs'):
            self.run_controller()

    def test_changed_full_trace_hash_is_rejected(self):
        with (self.directory/'full.trace.json').open('a') as handle:
            handle.write(' ')
        with self.assertRaisesRegex(EvidenceError, 'Full runtime trace identity mismatch'):
            self.run_controller()

    def test_controller_detects_missing_case1_activity_from_raw(self):
        correlations = set(case_trace(self.raw, 'yjx_case_1')['yjx_case']['kernel_correlations'])
        self.raw['traceEvents'] = [event for event in self.raw['traceEvents'] if not
                                  (event.get('cat') == 'kernel' and str(event.get('args', {}).get('correlation')) in correlations)]
        path = self.directory/'full.trace.json'
        path.write_text(json.dumps(self.raw), encoding='utf-8')
        digest = sha256(path)
        self.result['full_trace_sha256'] = digest
        for index in range(3):
            path = self.directory/(str(index)+'.trace.json')
            selected = json.loads(path.read_text())
            selected['yjx_case']['full_trace_sha256'] = digest
            path.write_text(json.dumps(selected), encoding='utf-8')
            self.result['audit'][index]['trace_sha256'] = sha256(path)
        self.save()
        with self.assertRaisesRegex(TraceCaptureError, 'correlated GPU activities are absent'):
            self.run_controller()

    def test_source_bound_failure_is_classified_as_trace_incomplete(self):
        failure = {'kind': 'runtime_audit_incomplete', 'source_sha256': self.request['source_sha256'],
                   'error_type': 'TraceCaptureError', 'reason': 'CPU fixture missing activity'}
        (self.directory/'failure.json').write_text(json.dumps(failure), encoding='utf-8')
        with self.assertRaisesRegex(TraceCaptureError, 'CPU fixture missing activity'):
            self.run_controller(code=1)

    def test_wrong_source_failure_is_not_reclassified(self):
        failure = {'kind': 'runtime_audit_incomplete', 'source_sha256': 'different-source', 'reason': 'fixture'}
        (self.directory/'failure.json').write_text(json.dumps(failure), encoding='utf-8')
        with self.assertRaises(EvidenceError) as caught:
            self.run_controller(code=1)
        self.assertNotIsInstance(caught.exception, TraceCaptureError)

    def test_capture_incomplete_stays_missing_in_aggregate(self):
        row = {'task_id': 'CPU-fixture', 'contract_sha256': 'CPU-fixture',
               'status': 'runtime_audit_incomplete', 'reference_valid': True, 'valid': False,
               'speedup': {'eager': None, 'compile': None}}
        for baseline in ('eager', 'compile'):
            value = aggregate([row], baseline=baseline)
            self.assertFalse(value['complete'])
            self.assertEqual(value['measured_tasks'], 0)
            self.assertEqual(value['missing_tasks'], 1)
            self.assertIsNone(value['correctness_gated_geomean'])
            self.assertTrue(all(item is None for item in value['fast_p'].values()))

    def test_evaluate_clears_failed_candidate_ratio_on_capture_error(self):
        # OS and tensor interfaces are synthetic here; no process, model or tensor is run.
        metadata = {'git_commit': 'CPU-fixture-revision', 'model': 'CPU-fixture-NOT-LLM',
                    'condition': 'unit-test-NOT-experiment', 'model_parameters': {}}
        calls = []

        def subprocess_result(command, **kwargs):
            if command[0] == 'git':
                return SimpleNamespace(stdout=metadata['git_commit']+'\n')
            if command[0] == 'nvidia-smi' and '-q' in command:
                return SimpleNamespace(stdout='<nvidia_smi_log><gpu><uuid>GPU-fixture</uuid><minor_number>0</minor_number></gpu></nvidia_smi_log>', args=command)
            if command[0] == 'nvidia-smi':
                return SimpleNamespace(stdout='0, GPU-fixture, CPU-fixture, 0 MiB, 0 MiB, 0 %, fixture\n', args=command)
            raise AssertionError('Unexpected process invocation: '+str(command))

        def worker_fixture(request, gpu, timeout):
            calls.append(request['role'])
            if request['role'] == 'candidate':
                raise TraceCaptureError('CPU-fixture capture unavailable')
            return {'timing': {'median_ms': 1.0}, 'fixture': True}

        with patch.object(controller.subprocess, 'run', side_effect=subprocess_result), \
             patch('harness.sandbox.require_bwrap', return_value={'fixture': True}), \
             patch.object(controller, '_run_worker', side_effect=worker_fixture), \
             patch.object(controller, '_load_tensor', return_value=None), \
             patch.object(worker, 'compare_tensors', return_value=None):
            value = controller.evaluate(reference=ROOT/'runs/preflight-sum-20261108-a1/reference.py',
                                        candidate=ROOT/'runs/preflight-sum-20261108-a1/candidate.py',
                                        output=self.directory/'CPU-FIXTURE-NOT-EXPERIMENT.json', device=0, seed=42,
                                        metadata=metadata, review=json.loads((P/'preflight-sum-20261108-a1-review.json').read_text()))
        self.assertEqual(calls, ['eager', 'compile', 'candidate'])
        self.assertEqual(value['status'], 'runtime_audit_incomplete')
        self.assertEqual(value['speedup'], {'eager': None, 'compile': None})
        self.assertFalse(value['valid'])
        self.assertFalse(value['eligible_for_success'])
        self.assertTrue(value['reference_valid'])


if __name__ == '__main__':
    started = datetime.now(timezone.utc).isoformat()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(WiringReview))
    after = hashes()
    report = {'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'CPU unit fixtures and saved trace parsing only; no GPU/model/process execution',
              'tests': result.testsRun, 'failures': [test.id() for test, _ in result.failures],
              'errors': [test.id() for test, _ in result.errors], 'source_sha256': BEFORE,
              'sources_unchanged': BEFORE == after, 'gpu_llm_or_profiler_started': False}
    (P/'persistent-wiring-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
    (P/'persistent-wiring-cpu.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stream.getvalue())
    print(json.dumps(report, indent=2))
    sys.exit(0 if result.wasSuccessful() and BEFORE == after else 1)
