"""CPU-only review of the CPU-annotation selector revision against saved traces."""
import copy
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
P = ROOT / 'reviews'
FILES = ['harness/trace.py', 'harness/tests/test_trace.py', 'harness/worker.py',
         'harness/contract.py', 'harness/contract.json']


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}


before = hashes()
from harness.trace import case_trace, TraceCaptureError
from harness.contract import trace_audit

evidence = json.loads((P / 'ncu-and-profiler-session-evidence.json').read_text(encoding='utf-8-sig'))
remote = json.loads((P / 'profiler-session-v1-reparsed-cpu-scopes.json').read_text(encoding='utf-8-sig'))
prefix = 'runs/environment-probes/profiler-session-v1/'
checks = []
for row in remote:
    name = prefix + row['mode'] + (f"/raw-{row['case']}.json" if row['mode'] == 'restart' else '/full.trace.json')
    raw = evidence['files'][name]
    assert raw['sha256'] == row['raw_trace_sha256']
    assert before['harness/trace.py'] == row['parser_sha256']
    sliced = case_trace(json.loads(raw['text']), 'yjx_case_' + str(row['case']))
    audit = trace_audit(sliced)
    assert audit == row['audit'] == {'kernel_count': 2, 'streams': ['7'], 'kernel_names': ['_reduce_rows']}
    checks.append({'mode': row['mode'], 'case': row['case'], 'audit': audit,
                   'raw_trace_sha256': raw['sha256'], 'yjx_case': sliced['yjx_case']})
persistent = json.loads(evidence['files'][prefix+'persistent/full.trace.json']['text'])
second = case_trace(persistent, 'yjx_case_1')['yjx_case']['kernel_correlations']
removed = copy.deepcopy(persistent)
removed['traceEvents'] = [event for event in removed['traceEvents']
                          if not (event.get('cat') == 'kernel' and str(event.get('args', {}).get('correlation')) in second)]
try:
    case_trace(removed, 'yjx_case_1')
except TraceCaptureError as error:
    missing_case_rejected = str(error)
else:
    raise AssertionError('Other case kernels masked case1 capture loss')
assert trace_audit(case_trace(removed, 'yjx_case_0'))['kernel_count'] == 2
assert trace_audit(case_trace(removed, 'yjx_case_2'))['kernel_count'] == 2

fixtures = json.loads((P/'trace-helper-additional-cpu-findings.json').read_text())['fixtures']
negative_results = {}
for name, trace in fixtures.items():
    try:
        sliced = case_trace(trace, 'case')
    except TraceCaptureError as error:
        negative_results[name] = {'accepted': False, 'reason': str(error)}
    else:
        negative_results[name] = {'accepted': True, 'yjx_case': sliced['yjx_case'],
                                  'kernel_names': [event['name'] for event in sliced['traceEvents'] if event.get('cat') == 'kernel']}
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromName('harness.tests.test_trace'))
after = hashes()
assert before == after and result.wasSuccessful()
report = {'reviewed_at_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': before,
          'sources_unchanged': before == after, 'existing_tests': result.testsRun,
          'failures': len(result.failures), 'errors': len(result.errors),
          'real_trace_reparse_cases': checks, 'missing_real_case1_rejected_while_other_cases_remain': missing_case_rejected,
          'synthetic_robustness_negative_results': negative_results,
          'T01_closed': True, 'T02_T03_closed': all(not row['accepted'] for row in negative_results.values()),
          'v4_restart_root_cause_proven': False, 'full_worker_activated': False,
          'gpu_or_profiler_executed_by_verifier': False}
(P/'trace-scope-revision-review.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
(P/'trace-scope-revision-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
print(json.dumps({'CPU_tests': result.testsRun, 'real_trace_cases_passed': len(checks), 'T01_closed': True,
                  'case1_loss_rejected': missing_case_rejected, 'negative_results': negative_results,
                  'source_hashes': before}, indent=2))
