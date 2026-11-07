import datetime
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path('/data/weiruiyang2024/yjx_kernel')


def variant_command(original, old_directory, directory, remove_readonly, add_cache):
    command = []
    index = 0
    while index < len(original):
        word = original[index]
        if word == '--remount-ro' and original[index + 1] in remove_readonly:
            index += 2
            continue
        replace_output = word == str(old_directory) or word.startswith(str(old_directory) + '/')
        command.append(word.replace(str(old_directory), str(directory), 1) if replace_output else word)
        index += 1
    if add_cache:
        command += ['--ro-bind', '/etc/ld.so.cache', '/etc/ld.so.cache']
    return command


def main():
    manifest_path = ROOT / 'runs/preflight-sum-20261108-a1/harness-result-v2.evidence/eager.inputs/launch.json'
    manifest = json.loads(manifest_path.read_text())
    commands = manifest['command']
    interpreter_index = max(index for index, value in enumerate(commands) if value == sys.executable)
    prefix = commands[:interpreter_index]
    old_directory = ROOT / 'runs/preflight-sum-20261108-a1/harness-result-v2.evidence/eager'
    output = ROOT / 'runs/environment-probes/cuda-namespace-v2'
    output.mkdir(parents=True, exist_ok=False)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if 'GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837' in processes:
        raise RuntimeError('GPU 0 is not idle')
    code = 'import torch,json; available=torch.cuda.is_available(); print(json.dumps({"available":available,"count":torch.cuda.device_count()})); print(torch.ones(1,device="cuda").cpu().item()) if available else None; raise SystemExit(0 if available else 2)'
    configurations = [
        ('current', set(), False),
        ('ld_cache', set(), True),
        ('proc_private_writable', {'/proc'}, False),
        ('dev_private_writable', {'/dev'}, False),
        ('root_private_writable', {'/'}, False),
        ('legacy_mount_semantics', {'/', '/proc', '/dev'}, True),
    ]
    summaries = []
    for name, removed, cache in configurations:
        directory = output / name
        for relative in ['', 'home', 'tmp', 'shm', 'cache']:
            (directory / relative).mkdir(parents=True, exist_ok=True)
        command = variant_command(prefix, old_directory, directory, removed, cache)
        command += [sys.executable, '-I', '-B', '-c', code]
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        summary = {'variant': name, 'command': command, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr, 'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'purpose': 'CUDA namespace diagnostic only; no benchmark result'}
        (directory / 'result.json').write_text(json.dumps(summary, indent=2) + '\n')
        summaries.append(summary)
        print(json.dumps({key: value for key, value in summary.items() if key != 'command'}), flush=True)
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')


if __name__ == '__main__':
    main()
