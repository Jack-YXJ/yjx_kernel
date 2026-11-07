import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.codex_backend import BackendConfig, CodexBackend, probe_cli


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--codex-bin', required=True, type=Path)
    arguments = parser.parse_args()
    output = arguments.output_dir.resolve()
    if not output.is_relative_to(ROOT / 'runs'):
        raise ValueError('Output must stay in the project runs directory')
    output.mkdir(parents=True, exist_ok=False)
    reference = arguments.reference.read_bytes()
    (output / 'reference.py').write_bytes(reference)
    config = BackendConfig(model='gpt-6.1-sol', codex_bin=arguments.codex_bin)
    backend = CodexBackend(config, cli_version=probe_cli(config))
    instructions = (
        'Generate one complete Python/Triton ModelNew implementation of the supplied KernelBench task. '
        'This is a pipeline preflight, not an experiment result. Return it only with write_candidate. '
        'Use PyTorch only for tensor allocation and metadata; do not call torch math, reductions, '
        'functional operators, cuBLAS, cuDNN, compiled torch, or the reference implementation. '
        'Support all positive contiguous float32 rank-three CUDA inputs with dimension 1 reduction, '
        'including singleton axes and non-tile-aligned axes. Preserve the exact output shape, dtype, '
        'and arithmetic semantics. Do not recognize benchmark shapes, cache output, use other streams, '
        'lower precision, inspect inputs on CPU, load extensions, access files, or modify the harness. '
        'Use accurate float32 arithmetic and masked tails. Runtime target is NVIDIA A30 sm80, '
        'PyTorch 2.9.1+cu128 and Triton 3.5.1. The main input is about 8 GiB: do not make a full-size copy. '
        'The class initializer must accept the original get_init_inputs. Do not include a benchmark, '
        'main entry or tests; only imports, Triton kernels and ModelNew. No speculative performance claims. '
        'Reference source follows:\n\n' + reference.decode('utf-8')
    )
    request = {
        'model': config.model,
        'messages': [{'role': 'user', 'content': instructions}],
        'tools': [{'type': 'function', 'function': {'name': 'write_candidate', 'description': 'Return the complete proposed candidate source, without executing it.', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}, 'reason': {'type': 'string'}}, 'required': ['code', 'reason'], 'additionalProperties': False}}}],
        'tool_choice': {'type': 'function', 'function': {'name': 'write_candidate'}},
        'parallel_tool_calls': False,
        'max_tokens': 8192,
    }
    completion = backend.complete(request)
    calls = completion.output['tool_calls']
    if len(calls) != 1 or calls[0]['name'] != 'write_candidate':
        raise ValueError('Expected exactly one candidate submission')
    payload = json.loads(calls[0]['arguments'])
    if set(payload) != {'code', 'reason'} or not all(isinstance(value, str) for value in payload.values()):
        raise ValueError('Invalid candidate payload')
    candidate = payload['code'].encode('utf-8')
    (output / 'candidate.py').write_bytes(candidate)
    metadata = {
        'purpose': 'model and harness integration preflight; excluded from formal pilot and comparisons',
        'task_id': arguments.task_id,
        'condition': 'preflight',
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'model': config.model,
        'model_parameters': {'reasoning_effort': 'high', 'channel': 'official_codex_chatgpt', 'max_output_tokens_advisory': 8192},
        'source_sha256': hashlib.sha256(candidate).hexdigest(),
        'reference_sha256': hashlib.sha256(reference).hexdigest(),
        'model_request_id': completion.request_id,
        'model_evidence_dir': str(completion.evidence_dir),
        'usage': completion.usage,
        'reason': payload['reason'],
        'executed': False,
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'generated': str(output / 'candidate.py'), 'request_id': completion.request_id, 'executed': False}))


if __name__ == '__main__':
    main()
