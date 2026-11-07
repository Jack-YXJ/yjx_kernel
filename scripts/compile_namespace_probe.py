import json
from pathlib import Path
import subprocess
import sys


ROOT = Path('/data/weiruiyang2024/yjx_kernel')


def main():
    manifest = json.loads((ROOT / 'runs/preflight-sum-20261108-a1/harness-result-v3.evidence/compile.inputs/launch.json').read_text())
    command = manifest['command']
    boundary = max(index for index, value in enumerate(command) if value == sys.executable)
    original = command[:boundary]
    old_directory = ROOT / 'runs/preflight-sum-20261108-a1/harness-result-v3.evidence/compile'
    destination = ROOT / 'runs/environment-probes/compile-namespace-v1'
    destination.mkdir(parents=True, exist_ok=False)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if 'GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837' in processes:
        raise RuntimeError('GPU 0 is busy')
    code = 'import torch,json; function=torch.compile(lambda tensor:torch.sin(tensor)+1.0,backend="inductor",mode="default",fullgraph=True); value=function(torch.zeros(1024,device="cuda")); torch.cuda.synchronize(); print(json.dumps({"compiled":True,"first_value":value[0].item()}))'
    results = []
    for name, identity, runtime_files in [('current', False, False), ('cache_identity', True, False), ('identity_and_runtime_files', True, True)]:
        directory = destination / name
        for relative in ['', 'home', 'tmp', 'shm', 'cache', 'cache/inductor', 'cache/triton', 'cache/cuda']:
            (directory / relative).mkdir(parents=True, exist_ok=True)
        arguments = [word.replace(str(old_directory), str(directory), 1) if word == str(old_directory) or word.startswith(str(old_directory) + '/') else word for word in original]
        if runtime_files:
            mounts = []
            for path in ['/etc/ld.so.cache', '/etc/alternatives', '/etc/localtime']:
                if Path(path).exists():
                    mounts += ['--ro-bind', path, path]
            offset = arguments.index('--remount-ro')
            arguments[offset:offset] = mounts
        if identity:
            arguments += ['--setenv', 'USER', 'yjx-worker', '--setenv', 'LOGNAME', 'yjx-worker']
        arguments += [sys.executable, '-I', '-B', '-c', code]
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=120)
        record = {'variant': name, 'command': arguments, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr, 'purpose': 'tiny compile namespace diagnostic; not a benchmark'}
        (directory / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
        results.append(record)
        print(json.dumps({key: value[-3500:] if isinstance(value, str) else value for key, value in record.items() if key != 'command'}), flush=True)
    (destination / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
