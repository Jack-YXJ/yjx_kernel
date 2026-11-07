import unittest

from harness.contract import EvidenceError, trace_audit
from harness.trace import TraceCaptureError, case_trace, case_traces


class TraceSliceTests(unittest.TestCase):
    def fixture(self):
        trace = {'traceEvents': [
            {'name': 'case:first', 'cat': 'user_annotation', 'ph': 'X', 'ts': 10, 'dur': 10},
            {'name': 'cuLaunchKernelEx', 'cat': 'cuda_driver', 'ph': 'X', 'ts': 12, 'dur': 1, 'args': {'correlation': 1}},
            {'name': 'first_kernel', 'cat': 'kernel', 'ph': 'X', 'ts': 13, 'dur': 2, 'args': {'correlation': 1, 'stream': 7}},
            {'name': 'case:second', 'cat': 'user_annotation', 'ph': 'X', 'ts': 30, 'dur': 10},
            {'name': 'cuLaunchKernelEx', 'cat': 'cuda_driver', 'ph': 'X', 'ts': 32, 'dur': 1, 'args': {'correlation': 2}},
            {'name': 'second_kernel', 'cat': 'kernel', 'ph': 'X', 'ts': 33, 'dur': 2, 'args': {'correlation': 2, 'stream': 7}},
        ]}
        for event in trace['traceEvents']:
            event.update(pid=0 if event['cat'] == 'kernel' else 2, tid=7 if event['cat'] == 'kernel' else 2)
            if event['cat'] == 'kernel':
                event['args'].update(device=0, context=1)
        return trace

    def test_first_case_kernel_cannot_mask_second_case_capture_loss(self):
        trace = self.fixture()
        trace['traceEvents'] = [event for event in trace['traceEvents'] if event.get('name') != 'second_kernel']
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:second')

    def test_cases_have_distinct_correlated_kernels(self):
        result = trace_audit(case_trace(self.fixture(), 'case:second'))
        self.assertEqual(result['kernel_names'], ['second_kernel'])
        self.assertEqual(result['kernel_count'], 1)

    def test_duplicate_range_is_ambiguous(self):
        trace = self.fixture()
        trace['traceEvents'].append(dict(trace['traceEvents'][0]))
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:first')

    def test_gpu_copy_of_annotation_does_not_duplicate_cpu_scope(self):
        trace = self.fixture()
        trace['traceEvents'].append({'name': 'case:first', 'cat': 'gpu_user_annotation', 'ph': 'X', 'ts': 13, 'dur': 2, 'pid': 0, 'tid': 7})
        result = trace_audit(case_trace(trace, 'case:first'))
        self.assertEqual(result['kernel_names'], ['first_kernel'])

    def test_partial_driver_capture_is_not_accepted(self):
        trace = self.fixture()
        trace['traceEvents'].append({'name': 'cuLaunchKernel', 'cat': 'cuda_driver', 'ph': 'X', 'ts': 34, 'dur': 1, 'pid': 2, 'tid': 2, 'args': {'correlation': 3}})
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:second')

    def test_library_fallback_event_remains_visible(self):
        trace = self.fixture()
        trace['traceEvents'].append({'name': 'aten::sum', 'cat': 'cpu_op', 'ph': 'X', 'ts': 34, 'dur': 1, 'pid': 2, 'tid': 2})
        with self.assertRaisesRegex(EvidenceError, 'forbidden library fallback'):
            trace_audit(case_trace(trace, 'case:second'))

    def test_multiple_stream_violation_is_preserved(self):
        trace = self.fixture()
        trace['traceEvents'] += [
            {'name': 'cuLaunchKernel', 'cat': 'cuda_driver', 'ph': 'X', 'ts': 34, 'dur': 1, 'pid': 2, 'tid': 2, 'args': {'correlation': 3}},
            {'name': 'another_kernel', 'cat': 'kernel', 'ph': 'X', 'ts': 35, 'dur': 1, 'pid': 0, 'tid': 8, 'args': {'correlation': 3, 'stream': 8, 'device': 0, 'context': 1}},
        ]
        with self.assertRaisesRegex(EvidenceError, 'multiple CUDA execution streams'):
            trace_audit(case_trace(trace, 'case:second'))

    def test_nonfinite_range_is_rejected(self):
        trace = self.fixture()
        trace['traceEvents'][0]['dur'] = float('nan')
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:first')

    def test_runtime_only_partial_capture_is_rejected(self):
        trace = self.fixture()
        trace['traceEvents'][4]['cat'] = 'cuda_runtime'
        trace['traceEvents'].append({'name': 'cudaLaunchKernel', 'cat': 'cuda_runtime', 'ph': 'X', 'ts': 34, 'dur': 1, 'pid': 2, 'tid': 2, 'args': {'correlation': 3}})
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:second')

    def test_old_case_kernel_cannot_satisfy_reused_correlation(self):
        trace = self.fixture()
        trace['traceEvents'][4]['args']['correlation'] = 1
        trace['traceEvents'] = [event for event in trace['traceEvents'] if event['name'] == 'first_kernel' or event.get('ts', 0) >= 30]
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:second')

    def test_foreign_thread_launch_cannot_supply_case_activity(self):
        trace = self.fixture()
        trace['traceEvents'][4]['tid'] = 3
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:second')

    def test_duplicate_launch_correlation_is_not_silently_collapsed(self):
        trace = self.fixture()
        duplicate = dict(trace['traceEvents'][4])
        duplicate['ts'] = 34
        trace['traceEvents'].append(duplicate)
        with self.assertRaises(TraceCaptureError):
            case_trace(trace, 'case:second')

    def test_batch_case_order_and_nonoverlap_are_enforced(self):
        result = case_traces(self.fixture(), ['case:first', 'case:second'])
        self.assertEqual(len(result), 2)
        with self.assertRaises(TraceCaptureError):
            case_traces(self.fixture(), ['case:second', 'case:first'])


if __name__ == '__main__':
    unittest.main()
