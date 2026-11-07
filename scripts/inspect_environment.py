import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request


PROJECT = Path('/data/weiruiyang2024/yjx_kernel')
TEAM = Path('/data/weiruiyang2024/starmind')


def command(arguments, timeout=20):
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=timeout, cwd=PROJECT)
        return {'command': arguments, 'returncode': result.returncode, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'command': arguments, 'error_type': type(error).__name__, 'error': str(error)}


def reachable(url):
    try:
        request = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'yjx-kernel-environment-check'})
        with urllib.request.urlopen(request, timeout=15) as response:
            return {'url': url, 'status': response.status}
    except Exception as error:
        return {'url': url, 'error_type': type(error).__name__, 'error': str(error)}


def main():
    output = {
        'observed_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'project': str(PROJECT),
        'commands': {},
        'environment_keys_present': {name: bool(os.environ.get(name)) for name in ['OPENAI_API_KEY', 'DEEPSEEK_API_KEY', 'SILICONFLOW_API_KEY', 'ANTHROPIC_API_KEY']},
        'executables': {name: shutil.which(name) for name in ['python3', 'python', 'uv', 'node', 'codex', 'nvcc', 'nvidia-smi']},
    }
    requested = {
        'gpu': ['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv'],
        'gpu_processes': ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory', '--format=csv'],
        'gpu_full': ['nvidia-smi'],
        'yjx_commit': ['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'],
        'team_commit': ['git', '-C', str(TEAM), 'rev-parse', 'HEAD'],
        'listening_ports': ['ss', '-ltn'],
    }
    for label, arguments in requested.items():
        output['commands'][label] = command(arguments)
    interpreters = [Path('/usr/bin/python3'), TEAM / '.venv/bin/python', PROJECT / '.venv/bin/python']
    output['python_environments'] = []
    code = "import sys,json,importlib.metadata; out={'python':sys.version,'executable':sys.executable};\nfor name in ['torch','triton','openai','tiktoken']:\n try: out[name]=importlib.metadata.version(name)\n except importlib.metadata.PackageNotFoundError: out[name]=None\nprint(json.dumps(out))"
    for interpreter in interpreters:
        if interpreter.exists():
            output['python_environments'].append(command([str(interpreter), '-B', '-c', code]))
    output['connectivity'] = [reachable(url) for url in ['https://github.com', 'https://pypi.org/simple/']]
    for relative in ['configs/baseline1/experiment.json', 'configs/atrex/upstream.json']:
        path = TEAM / relative
        if path.exists():
            output[relative] = json.loads(path.read_text(encoding='utf-8'))
    output['team_runtime_files'] = [str(path.relative_to(TEAM)) for path in sorted((TEAM / 'baseline').rglob('*.py')) if '__pycache__' not in path.parts]
    output['team_top_level_vendor'] = [str(path.relative_to(TEAM)) for path in sorted((TEAM / 'third_party').iterdir())]
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
