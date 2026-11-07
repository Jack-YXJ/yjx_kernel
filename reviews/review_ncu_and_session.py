"""Offline evidence review only. Does not execute CUDA, a candidate, or a profiler."""
import csv
import hashlib
import io
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
REVIEWS = ROOT / 'reviews'
evidence = json.loads((REVIEWS / 'ncu-and-profiler-session-evidence.json').read_text(encoding='utf-8-sig'))
files = evidence['files']
ncu = 'runs/profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1/'
probe = 'runs/environment-probes/profiler-session-v1/'


def data(name):
    return json.loads(files[name]['text'])


state, result = data(ncu + 'state.json'), data(ncu + 'profile-result.json')
complete = data(ncu + 'all-kernel-metrics.json')
launch = data(ncu + 'profile-launch.json')
csv_rows = list(csv.reader(io.StringIO(files[ncu + 'metrics-full.csv']['text'])))
header, units, *measurements = csv_rows
columns = {name: index for index, name in enumerate(header)}
metric_mismatches = []
for row, kernel in zip(measurements, complete['kernels']):
    for metric, value in kernel['metrics'].items():
        index = columns[metric]
        raw = row[index]
        if isinstance(value['value'], (int, float)):
            actual = float(raw.replace(',', ''))
            matches = actual == value['value'] or math.isnan(actual) and math.isnan(value['value'])
        else:
            matches = raw == value['value']
        if not matches or units[index] != value['unit']:
            metric_mismatches.append({'kernel': row[0], 'metric': metric, 'raw': raw, 'parsed': value})
checks = {
    'terminal_completed_exit0': state['status'] == 'completed' and state['worker_exit_code'] == 0,
    'under_hard_limit': state['elapsed_seconds'] < state['hard_limit_seconds'] == 600,
    'two_launches_full_metrics': complete['kernel_count'] == len(complete['kernels']) == len(measurements) == 2,
    '1701_metrics_each': all(len(kernel['metrics']) == 1701 for kernel in complete['kernels']),
    'all_3402_metrics_and_units_match_raw_csv': not metric_mismatches,
    'raw_report_hash_matches': evidence['hash_only'][ncu+'worker/report/ncu.ncu-rep']['sha256'] == result['artifacts']['worker/report/ncu.ncu-rep'],
    'csv_hash_matches': files[ncu+'metrics-full.csv']['sha256'] == result['artifacts']['worker/report/analysis/metrics.csv'],
    'worker_profile_hash_matches': files[ncu+'worker/report/profile.json']['sha256'] == result['artifacts']['worker/report/profile.json'],
    'profile_launch_hash_matches': files[ncu+'profile-launch.json']['sha256'] == result['profile_launch_sha256'],
    'candidate_source_hash': evidence['hash_only'][ncu+'inputs/kernel.py']['sha256'] == result['candidate_sha256'] == state['candidate_sha256'] == '5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f',
    'source_copy_hashes': all(evidence['hash_only'][ncu+name]['sha256'] == evidence['hash_only'][ncu+'inputs/'+name]['sha256'] for name in ('kernel.py', 'reference.py')),
    'profile_scoring_excluded': result['kind'] == 'profile' and result['all_pass'] is False and result['eligible_for_success'] is False and result['correctness_measured'] is False and launch['performance_score_from_profile'] is False,
    'compact_metrics_are_subset_of_full': all(all(full['metrics'][name] == value for name, value in compact['metrics'].items()) for compact, full in zip(result['kernels'], complete['kernels'])),
}
assert all(checks.values()), (checks, metric_mismatches[:3])
ncu_review = {'checks': checks, 'hashes': {name.removeprefix(ncu): files[name]['sha256'] for name in
              (ncu+'state.json', ncu+'profile-result.json', ncu+'all-kernel-metrics.json', ncu+'metrics-full.csv')},
              'rawreport': evidence['hash_only'][ncu+'worker/report/ncu.ncu-rep'],
              'metric_counts': [len(kernel['metrics']) for kernel in complete['kernels']],
              'elapsed_seconds': state['elapsed_seconds'], 'full_correctness_or_speedup_certified': False,
              'binary_report_reexported_by_verifier': False,
              'raw_csv_launch_identity': [{header[i]: row[i] for i in range(11)} for row in measurements]}

before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
          ('harness/trace.py', 'harness/tests/test_trace.py', 'harness/worker.py')}
assert before['harness/trace.py'] == files['harness/trace.py']['sha256'], 'Helper changed since evidence snapshot; read revised source before retesting'
from harness.trace import case_trace, TraceCaptureError

stream = io.StringIO()
test_result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
    unittest.defaultTestLoader.loadTestsFromName('harness.tests.test_trace'))
case_reviews = []
for mode in ('restart', 'persistent'):
    correlations_by_case = []
    for case in range(3):
        name = probe + mode + (f'/raw-{case}.json' if mode == 'restart' else '/full.trace.json')
        trace = data(name)
        events = trace['traceEvents']
        label = 'yjx_case_' + str(case)
        matching = [event for event in events if event.get('name') == label and event.get('ph') == 'X']
        scopes = [event for event in matching if event.get('cat') == 'user_annotation']
        assert len(scopes) == 1
        scope = scopes[0]
        begin, end = scope['ts'], scope['ts'] + scope['dur']
        hosts = [event for event in events if event.get('pid') == scope['pid'] and event.get('tid') == scope['tid']
                 and isinstance(event.get('ts'), (int, float)) and begin <= event['ts'] < end
                 and event.get('cat') in ('cpu_op', 'cuda_runtime', 'cuda_driver', 'user_annotation')]
        launches = [event for event in hosts if event.get('cat') in ('cuda_driver', 'cuda_runtime')
                    and 'LaunchKernel' in event.get('name', '')]
        correlations = {event['args']['correlation'] for event in launches}
        kernels = [event for event in events if event.get('cat') == 'kernel'
                   and event.get('args', {}).get('correlation') in correlations]
        assert len(launches) == len(kernels) == 2
        assert {event['args']['correlation'] for event in kernels} == correlations
        assert {event['name'] for event in kernels} == {'_reduce_rows'}
        assert {event['args']['stream'] for event in kernels} == {7}
        assert not any(any(token in event.get('name', '').lower() for token in
                          ('cublas', 'cudnn', 'aten::sum', 'aten::mean', 'aten::max')) for event in hosts)
        assert all(begin <= event['ts'] < end and event['ts']+event.get('dur', 0) <= end for event in kernels)
        correlations_by_case.append(correlations)
        try:
            case_trace(trace, label)
        except TraceCaptureError as error:
            helper_error = str(error)
        else:
            helper_error = None
        assert helper_error == 'Expected one unique trusted case range'
        case_reviews.append({'mode': mode, 'case': case, 'raw_trace_sha256': files[name]['sha256'],
                             'range_matches_categories': [event.get('cat') for event in matching],
                             'CPU_range': {'pid': scope['pid'], 'tid': scope['tid'], 'ts': begin, 'end': end},
                             'launch_correlations': sorted(correlations),
                             'kernels': [{'name': event['name'], 'ts': event['ts'], 'dur': event['dur'],
                                          'args': event['args']} for event in kernels],
                             'current_helper_error_reproduced_offline': helper_error})
    if mode == 'persistent':
        assert all(a.isdisjoint(b) for i, a in enumerate(correlations_by_case) for b in correlations_by_case[i+1:])

after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in before}
assert before == after and test_result.wasSuccessful()
session_review = {'existing_cpu_tests': {'tests': test_result.testsRun, 'failures': len(test_result.failures),
                   'errors': len(test_result.errors), 'source_hashes': before, 'sources_unchanged': before == after},
                  'case_reviews': case_reviews, 'persistent_case_correlations_pairwise_disjoint': True,
                  'current_helper_ready_for_worker_activation': False,
                  'blocking_bug': 'CPU user_annotation and GPU gpu_user_annotation share case label; current selector counts both',
                  'small_restart_probe_reproduced_v4_activity_loss': False,
                  'all_cases_have_own_two_candidate_kernels': True,
                  'inspection_method': 'independent offline CPU annotation pid/tid and correlation analysis; production helper not modified',
                  'gpu_or_profiler_executed_by_verifier': False}
(REVIEWS / 'ncu-preflight-review.json').write_text(json.dumps(ncu_review, indent=2)+'\n', encoding='utf-8')
(REVIEWS / 'profiler-session-v1-review.json').write_text(json.dumps(session_review, indent=2)+'\n', encoding='utf-8')
(REVIEWS / 'trace-helper-cpu.log').write_text(stream.getvalue(), encoding='utf-8')
print(json.dumps({'ncu_checks': checks, 'existing_CPU_tests': test_result.testsRun,
                  'own_correlations': [{'mode': row['mode'], 'case': row['case'], 'correlations': row['launch_correlations']}
                                       for row in case_reviews], 'helper_activation_ready': False}, indent=2))
