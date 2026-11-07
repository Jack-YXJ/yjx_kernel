import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


PROJECT = Path('/data/weiruiyang2024/yjx_kernel')


def main():
    os.environ.update({
        'CUDA_VISIBLE_DEVICES': 'GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837',
        'PYTHONDONTWRITEBYTECODE': '1',
        'CUDA_CACHE_PATH': str(PROJECT / '.cache/cuda'),
        'TRITON_CACHE_DIR': str(PROJECT / '.cache/triton'),
        'TORCHINDUCTOR_CACHE_DIR': str(PROJECT / '.cache/torchinductor'),
        'TORCH_EXTENSIONS_DIR': str(PROJECT / '.cache/torch_extensions'),
        'XDG_CACHE_HOME': str(PROJECT / '.cache/xdg'),
        'TMPDIR': str(PROJECT / '.cache/tmp'),
    })
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if os.environ['CUDA_VISIBLE_DEVICES'] in processes:
        raise RuntimeError('Selected GPU has a compute process; retry later')
    import torch
    import triton
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    inputs = torch.randn(1048576, device='cuda', dtype=torch.float32)
    def operation(tensor):
        return torch.sin(tensor) + 1.0
    started = time.monotonic()
    compiled = torch.compile(operation, fullgraph=True)
    reference = operation(inputs)
    actual = compiled(inputs)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    compilation_seconds = time.monotonic() - started
    samples = []
    for iteration in range(110):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        compiled(inputs)
        end.record()
        torch.cuda.synchronize()
        if iteration >= 10:
            samples.append(begin.elapsed_time(end))
    result = {
        'purpose': 'environment smoke only; not a KernelBench result or pilot',
        'observed_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'torch': torch.__version__, 'triton': triton.__version__, 'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0), 'gpu_uuid': os.environ['CUDA_VISIBLE_DEVICES'],
        'torch_compile_works': True, 'correctness_passed': True,
        'warmup': 10, 'timing_trials': 100, 'median_ms': statistics.median(samples),
        'compilation_and_first_check_seconds': compilation_seconds,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'timing_samples_ms': samples,
    }
    path = PROJECT / 'logs/torch-environment.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'timing_samples_ms'}))


if __name__ == '__main__':
    main()
