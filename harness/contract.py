"""Immutable protocol and source-bound legal inputs; unknown tasks fail closed."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
DEFAULT_CONTRACT = Path(__file__).with_name('contract.json')
FROZEN_CONTRACT_SHA256 = '18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df'

class EvidenceError(ValueError):
    """Required evidence is absent, inconsistent, or unsupported."""

def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def load_contract(path=DEFAULT_CONTRACT):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    frozen = json.loads(DEFAULT_CONTRACT.read_text(encoding='utf-8'))
    if canonical_hash(frozen) != FROZEN_CONTRACT_SHA256:
        raise EvidenceError('Config differs from the installed frozen contract; a reviewed revision is required')
    if value != frozen:
        from .task_registry import build_contract
        try:
            registered = build_contract(value.get('task_id'), value.get('eval_tier', 'final'))
        except (ValueError, KeyError) as error:
            raise EvidenceError('Unknown registered task contract') from error
        if value != registered:
            raise EvidenceError('Config differs from the registered task contract')
    minimum = (5, 25, 2) if value.get('eval_tier') == 'inner' else (10, 100, 5)
    if any(value[key] < count for key, count in zip(('warmup', 'measure', 'random_trials'), minimum)):
        raise EvidenceError('Contract violates required trial counts')
    return value

def make_plan(contract, reference_hash, seed, repeat):
    rule = contract['input_rule']
    if reference_hash not in rule['references']:
        raise EvidenceError('No source-bound legal input rule for this reference; do not guess shapes')
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise EvidenceError('seed must be an integer in [0, 2**63)')
    if repeat not in (0, 1):
        raise EvidenceError('Only the two frozen fresh-process repetitions are supported')
    shapes = [rule['original_shape']] * contract['random_trials'] + rule['boundary_shapes']
    cases = []
    for case_index, shape in enumerate(shapes):
        if len(shape) != len(rule['original_shape']) or any((type(dimension) is not int or dimension < 1 for dimension in shape)):
            raise EvidenceError('Input rule requires positive shapes with registered rank')
        derived = int.from_bytes(hashlib.sha256(f'{seed}:{repeat}:{case_index}'.encode()).digest()[:8], 'big') % 2 ** 63
        cases.append({'id': f'r{repeat}_case{case_index}', 'seed': derived, 'shape': shape, 'kind': 'random_original' if case_index < contract['random_trials'] else 'boundary', 'dtype': rule['dtype']})
    return cases

def trace_audit(trace):
    """Inspect a real Kineto Chrome trace. Missing GPU evidence is a failure."""
    events = trace.get('traceEvents', [])
    kernels = [trace_event for trace_event in events if trace_event.get('cat') == 'kernel']
    if not kernels:
        raise EvidenceError('CUDA trace has no kernels; audit unavailable or cached/no-op output')
    streams = {str(trace_event.get('args', {}).get('stream')) for trace_event in kernels}
    if 'None' in streams or len(streams) != 1:
        raise EvidenceError('Missing stream evidence or multiple CUDA execution streams')
    names = [str(trace_event.get('name', '')) for trace_event in events]
    if any((token in name.lower() for name in names for token in ('cublas', 'cudnn', 'aten::sum', 'aten::mean', 'aten::max'))):
        raise EvidenceError('Runtime trace contains forbidden library fallback')
    return {'kernel_count': len(kernels), 'streams': sorted(streams), 'kernel_names': sorted({str(trace_event.get('name', '')) for trace_event in kernels})}

def validate_samples(samples, count):
    import math
    import statistics
    if len(samples) != count or any((type(sample) not in (int, float) or not math.isfinite(sample) or sample <= 0 for sample in samples)):
        raise EvidenceError('Timing samples missing, nonfinite, nonpositive, or wrong count')
    return statistics.median(samples)

def primary_candidate_median(workers):
    """Predeclared independent retest, never min/max across search and retest."""
    for name in ('candidate_0', 'candidate_1'):
        timing = workers[name]['timing']
        if validate_samples(timing['samples_ms'], 100) != timing['median_ms']:
            raise EvidenceError('Candidate median does not match raw samples')
    return workers['candidate_1']['timing']['median_ms']
