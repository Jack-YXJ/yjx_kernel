import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path('/data/weiruiyang2024/yjx_kernel')


def worker(request_path):
    sys.path.insert(0, '/harness_src')
    from harness.contract import sha256, trace_audit
    from harness.sandbox import observe_boundary
    from harness.trace import TraceCaptureError, case_trace
    from harness.worker import dispatch_guard
    request = json.loads(Path(request_path).read_text())
    boundary = observe_boundary(request)
    if sha256('/input/source.py') != request['source_sha256']:
        raise ValueError('Candidate source changed')
    import torch
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    specification = importlib.util.spec_from_file_location('probe_candidate', '/input/source.py')
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    model = module.ModelNew(1).cuda().eval()
    directory = Path('/work')
    records = []

    def execute(index):
        generator = torch.Generator(device='cpu').manual_seed(42 + index)
        inputs = torch.rand((2, 257, 33), generator=generator).cuda()
        original = inputs.clone()
        expected = inputs.sum(dim=1, keepdim=True)
        torch.cuda.synchronize()
        with torch.profiler.record_function('yjx_case_' + str(index)):
            with dispatch_guard():
                actual = model(inputs)
            torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        if not torch.equal(inputs, original):
            raise ValueError('Candidate modified the diagnostic input')
        return {'case': index, 'numerical_check': True, 'max_abs_difference': (actual - expected).abs().max().item()}

    def record_audit(record, trace):
        try:
            selected = case_trace(trace, 'yjx_case_' + str(record['case']))
            record['audit'] = trace_audit(selected)
            (directory / ('case-' + str(record['case']) + '.trace.json')).write_text(json.dumps(selected))
        except (TraceCaptureError, ValueError) as error:
            record['audit_error'] = {'type': type(error).__name__, 'reason': str(error)}

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    if request['probe_mode'] == 'restart':
        for index in range(3):
            with torch.profiler.profile(activities=activities) as profiler:
                record = execute(index)
            raw = directory / ('raw-' + str(index) + '.json')
            profiler.export_chrome_trace(str(raw))
            record_audit(record, json.loads(raw.read_text()))
            records.append(record)
    else:
        with torch.profiler.profile(activities=activities) as profiler:
            for index in range(3):
                records.append(execute(index))
        raw = directory / 'full.trace.json'
        profiler.export_chrome_trace(str(raw))
        trace = json.loads(raw.read_text())
        for record in records:
            record_audit(record, trace)
    result = {'mode': request['probe_mode'], 'purpose': 'small GPU instrumentation diagnostic, not a KernelBench score', 'records': records, 'boundary': boundary}
    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def run():
    import fcntl
    sys.path.insert(0, str(ROOT))
    from harness.contract import sha256
    from harness.sandbox import prepare
    from harness.static_check import require_clear, scan
    candidate = ROOT / 'runs/preflight-sum-20261108-a1/candidate.py'
    review = json.loads((ROOT / 'reviews/preflight-sum-20261108-a1-review.json').read_text())
    require_clear(scan(candidate.read_text()), sha256(candidate), review)
    gpu = {'index': 0, 'uuid': 'GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837', 'device_node': '/dev/nvidia0'}
    directory = ROOT / 'runs/environment-probes/profiler-session-v1'
    directory.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        for area in ('baseline1', 'integration'):
            lock_path = ROOT / '.cache' / area / (gpu['uuid'] + '.lock')
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(lock_path.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        if gpu['uuid'] in active:
            raise RuntimeError('GPU 0 is busy')
        summary = []
        for mode in ('restart', 'persistent'):
            work = directory / mode
            work.mkdir()
            request = {'directory': str(work), 'source': str(candidate), 'contract': str(ROOT / 'harness/contract.json'), 'source_sha256': sha256(candidate), 'probe_mode': mode}
            command, manifest = prepare(request, gpu)
            position = command.index('--remount-ro')
            command[position:position] = ['--ro-bind', str(Path(__file__)), '/probe.py']
            command[-7:] = [sys.executable, '-I', '-B', '/probe.py', '--request', '/input/request.json']
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            (work / 'stdout.log').write_text(result.stdout)
            (work / 'stderr.log').write_text(result.stderr)
            record = {'mode': mode, 'returncode': result.returncode, 'command': command, 'manifest': manifest, 'stderr': result.stderr[-3000:]}
            if (work / 'result.json').exists():
                record['result'] = json.loads((work / 'result.json').read_text())
            summary.append(record)
            print(json.dumps({key: value for key, value in record.items() if key not in ('command', 'manifest')}), flush=True)
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--request')
    arguments = parser.parse_args()
    worker(arguments.request) if arguments.request else run()
