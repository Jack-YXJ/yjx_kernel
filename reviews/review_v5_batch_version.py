"""Final bounded CPU review of pending v5 batch trace version; no GPU execution."""
import copy
import hashlib
import importlib.util
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'reviews'
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
names = ('harness/trace.py', 'harness/worker.py', 'harness/evaluate.py',
         'harness/contract.py', 'harness/contract.json', 'harness/metrics.py', 'harness/tests/test_trace.py')


def hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


before = hashes()
from harness.trace import case_traces, TraceCaptureError
from harness.contract import trace_audit

spec = importlib.util.spec_from_file_location('v5_cpu_wiring_fixtures', P/'test_persistent_wiring_review.py')
wiring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wiring)
suite = unittest.TestSuite([
    unittest.defaultTestLoader.loadTestsFromName('harness.tests.test_trace'),
    unittest.defaultTestLoader.loadTestsFromTestCase(wiring.WiringReview),
])
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)

evidence = json.loads((P/'ncu-and-profiler-session-evidence.json').read_text(encoding='utf-8-sig'))
prefix = 'runs/environment-probes/profiler-session-v1/'
real = []
for mode in ('restart', 'persistent'):
    for group in ([[0], [1], [2]] if mode == 'restart' else [[0, 1, 2]]):
        name = prefix+mode+(f'/raw-{group[0]}.json' if mode == 'restart' else '/full.trace.json')
        item = evidence['files'][name]
        assert hashlib.sha256(item['text'].encode()).hexdigest() == item['sha256']
        trace = json.loads(item['text'])
        selected = case_traces(trace, [f'yjx_case_{case}' for case in group])
        for case in group:
            sliced = selected[f'yjx_case_{case}']
            audit = trace_audit(sliced)
            assert audit == {'kernel_count': 2, 'streams': ['7'], 'kernel_names': ['_reduce_rows']}
            real.append({'mode': mode, 'case': case, 'raw_trace_sha256': item['sha256'],
                         'audit': audit, 'yjx_case': sliced['yjx_case']})

negatives = []


def reject(name, trace, labels, expected):
    try:
        case_traces(trace, labels)
    except TraceCaptureError as error:
        assert str(error) == expected, (name, str(error))
        negatives.append({'name': name, 'rejected': True, 'error': str(error)})
    else:
        raise AssertionError(name+' incorrectly accepted')


fixtures = json.loads((P/'trace-helper-additional-cpu-findings.json').read_text())['fixtures']
reject('T02_original_runtime_partial', fixtures['partial_runtime_launch_activity'], ['case'],
       'Some CUDA launches lack correlated GPU activity')
reject('T03_original_old_case_kernel', fixtures['prior_case_activity_reusing_correlation'], ['case'],
       'Correlated kernel lies outside the synchronized case range')
full = json.loads(evidence['files'][prefix+'persistent/full.trace.json']['text'])
labels = ['yjx_case_0', 'yjx_case_1', 'yjx_case_2']
selected = case_traces(full, labels)
correlations = set(selected['yjx_case_1']['yjx_case']['launch_correlations'])
scope = next(event for event in full['traceEvents'] if event.get('name') == 'yjx_case_1' and event.get('cat') == 'user_annotation')

removed = copy.deepcopy(full)
removed['traceEvents'] = [event for event in removed['traceEvents'] if not
                         (event.get('cat') == 'kernel' and str(event.get('args', {}).get('correlation')) in correlations)]
reject('real_case1_GPU_activity_removed', removed, labels, 'CUDA launches exist but correlated GPU activities are absent')
assert len(case_traces(removed, ['yjx_case_0', 'yjx_case_2'])) == 2
foreign = copy.deepcopy(full)
for event in foreign['traceEvents']:
    if event.get('cat') in ('cuda_driver', 'cuda_runtime') and 'LaunchKernel' in event.get('name', '') \
            and str(event.get('args', {}).get('correlation')) in correlations:
        event['tid'] = 999
reject('real_case1_foreign_thread', foreign, labels, 'Case has no attributable CUDA kernel launch evidence')
duplicate = copy.deepcopy(full)
duplicate['traceEvents'].append(copy.deepcopy(scope))
reject('real_duplicate_CPU_range', duplicate, labels, 'Expected one unique trusted case range')
outside = copy.deepcopy(full)
launch = copy.deepcopy(next(event for event in full['traceEvents'] if event.get('cat') == 'cuda_driver'
                            and str(event.get('args', {}).get('correlation')) in correlations))
launch['ts'] = scope['ts'] - 1
outside['traceEvents'].append(launch)
reject('outside_launch_reuses_correlation', outside, labels, 'Launch correlation is reused outside the trusted case scope')
mixed = copy.deepcopy(full)
event = next(event for event in mixed['traceEvents'] if event.get('cat') == 'kernel'
             and str(event.get('args', {}).get('correlation')) in correlations)
event['args']['context'] = 999
reject('real_case1_mixed_context', mixed, labels, 'Case contains multiple GPU device/context identities')

after = hashes()
assert result.wasSuccessful() and before == after
assert before['harness/contract.json'] == 'd3160f91d26a5f1fbe40ad5cbf47623fda23c5d0911fb3fbef2cde9fcd4ef73f'
report = {'reviewed_at_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': before,
          'sources_unchanged': True, 'CPU_tests': {'total': result.testsRun, 'trace_tests': 13,
          'controller_wiring_tests': 10, 'failures': len(result.failures), 'errors': len(result.errors)},
          'real_trace_batch_replays': real, 'independent_existing_negative_checks': negatives,
          'decision': 'approved_current_hashes_for_v5_complete_GPU_engineering_acceptance_by_Lead',
          'new_scope_requirements_added': False, 'GPU_LLM_profiler_executed_by_verifier': False,
          'full_GPU_acceptance_or_formal_freeze': False}
(P/'v5-batch-version-review.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
(P/'v5-batch-version-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
print(json.dumps({'tests': report['CPU_tests'], 'real_cases': len(real), 'existing_negatives': len(negatives),
                  'decision': report['decision'], 'source_sha256': before}, indent=2))
