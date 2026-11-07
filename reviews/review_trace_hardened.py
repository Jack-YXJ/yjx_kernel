"""Independent CPU replay of hardened trace helper; no GPU/LLM or source writes."""
import copy
import hashlib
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
FILES = ('harness/trace.py', 'harness/tests/test_trace.py', 'harness/worker.py',
         'harness/contract.py', 'harness/contract.json')


def hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}


before = hashes()
from harness.trace import case_trace, TraceCaptureError
from harness.contract import trace_audit

source = json.loads((P/'ncu-and-profiler-session-evidence.json').read_text(encoding='utf-8-sig'))
earlier = json.loads((P/'profiler-session-v1-review.json').read_text())
prefix = 'runs/environment-probes/profiler-session-v1/'
real = []
for row in earlier['case_reviews']:
    mode, case = row['mode'], row['case']
    name = prefix + mode + (f'/raw-{case}.json' if mode == 'restart' else '/full.trace.json')
    item = source['files'][name]
    assert hashlib.sha256(item['text'].encode()).hexdigest() == item['sha256'] == row['raw_trace_sha256']
    sliced = case_trace(json.loads(item['text']), f'yjx_case_{case}')
    audit = trace_audit(sliced)
    assert audit == {'kernel_count': 2, 'streams': ['7'], 'kernel_names': ['_reduce_rows']}
    assert set(sliced['yjx_case']['kernel_correlations']) == set(str(x) for x in row['launch_correlations'])
    real.append({'mode': mode, 'case': case, 'raw_trace_sha256': item['sha256'],
                 'audit': audit, 'yjx_case': sliced['yjx_case']})

negatives = []


def rejected(name, trace, label, expected_error):
    try:
        case_trace(trace, label)
    except TraceCaptureError as error:
        assert str(error) == expected_error, (name, str(error), expected_error)
        negatives.append({'name': name, 'rejected': True, 'error': str(error)})
    else:
        raise AssertionError(name + ' was incorrectly accepted')


fixtures = json.loads((P/'trace-helper-additional-cpu-findings.json').read_text())['fixtures']
rejected('T02_original_partial_runtime_fixture', fixtures['partial_runtime_launch_activity'], 'case',
         'Some CUDA launches lack correlated GPU activity')
rejected('T03_original_prior_case_fixture', fixtures['prior_case_activity_reusing_correlation'], 'case',
         'Correlated kernel lies outside the synchronized case range')

persistent = json.loads(source['files'][prefix+'persistent/full.trace.json']['text'])
label = 'yjx_case_1'
scope = next(event for event in persistent['traceEvents'] if event.get('name') == label and event.get('cat') == 'user_annotation')
selected = case_trace(persistent, label)
correlations = set(selected['yjx_case']['launch_correlations'])
removed = copy.deepcopy(persistent)
removed['traceEvents'] = [event for event in removed['traceEvents'] if not
                         (event.get('cat') == 'kernel' and str(event.get('args', {}).get('correlation')) in correlations)]
rejected('real_case1_activity_removed_other_cases_retained', removed, label,
         'CUDA launches exist but correlated GPU activities are absent')
for case in (0, 2):
    assert trace_audit(case_trace(removed, f'yjx_case_{case}'))['kernel_count'] == 2

foreign = copy.deepcopy(persistent)
for event in foreign['traceEvents']:
    if event.get('cat') in ('cuda_runtime', 'cuda_driver') and 'LaunchKernel' in event.get('name', '') \
            and str(event.get('args', {}).get('correlation')) in correlations:
        event['tid'] = 999
rejected('real_case1_launches_moved_to_foreign_thread', foreign, label,
         'Case has no attributable CUDA kernel launch evidence')

duplicate = copy.deepcopy(persistent)
duplicate['traceEvents'].append(copy.deepcopy(scope))
rejected('duplicate_real_CPU_range', duplicate, label, 'Expected one unique trusted case range')

reused = copy.deepcopy(persistent)
launch = next(event for event in reused['traceEvents'] if event.get('cat') == 'cuda_driver'
              and str(event.get('args', {}).get('correlation')) in correlations)
outside = copy.deepcopy(launch)
outside['ts'] = scope['ts'] - 1
reused['traceEvents'].append(outside)
rejected('real_case1_correlation_reused_by_outside_launch', reused, label,
         'Launch correlation is reused outside the trusted case scope')

mixed = copy.deepcopy(persistent)
kernel = next(event for event in mixed['traceEvents'] if event.get('cat') == 'kernel'
              and str(event.get('args', {}).get('correlation')) in correlations)
kernel['args']['context'] = 999
rejected('real_case1_mixed_GPU_context', mixed, label, 'Case contains multiple GPU device/context identities')

stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromName('harness.tests.test_trace'))
after = hashes()
assert before == after and result.wasSuccessful()
report = {'reviewed_at_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': before,
          'sources_unchanged': True, 'existing_CPU_tests': result.testsRun,
          'failures': len(result.failures), 'errors': len(result.errors),
          'real_trace_case_replays': real, 'independent_negative_checks': negatives,
          'T01_T02_T03_closed_in_reviewed_scope': True,
          'decision': 'approved_for_complete_worker_engineering_wiring_and_GPU_acceptance_by_Lead',
          'full_worker_activation_reviewed': False, 'formal_contract_frozen': False,
          'v4_root_cause_proven': False, 'candidate_correctness_speedup_certified': False,
          'gpu_llm_profiler_executed_by_verifier': False,
          'negative_checks_are_CPU_mutations_of_saved_copies_not_new_GPU_observations': True}
(P/'trace-hardened-review.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
(P/'trace-hardened-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
print(json.dumps({'existing_CPU_tests': result.testsRun, 'real_cases': len(real),
                  'independent_negative_checks': negatives, 'decision': report['decision'],
                  'source_sha256': before}, indent=2))
