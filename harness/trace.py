import math

from .contract import EvidenceError


class TraceCaptureError(EvidenceError):
    """The collector cannot establish the requested GPU execution evidence."""


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def case_trace(trace, label):
    events = trace.get('traceEvents')
    if not isinstance(events, list):
        raise TraceCaptureError('Trace event array is missing')
    ranges = [event for event in events if event.get('name') == label
              and event.get('ph') == 'X' and event.get('cat') == 'user_annotation']
    if len(ranges) != 1:
        raise TraceCaptureError('Expected one unique trusted case range')
    scope = ranges[0]
    if not _number(scope.get('ts')) or not _number(scope.get('dur')) or scope['dur'] <= 0:
        raise TraceCaptureError('Invalid case range timestamps')
    if type(scope.get('pid')) is not int or type(scope.get('tid')) is not int:
        raise TraceCaptureError('CPU range process/thread identity is missing')
    begin, end = scope['ts'], scope['ts'] + scope['dur']
    host_events = [event for event in events
                   if event.get('cat') != 'kernel' and _number(event.get('ts'))
                   and begin <= event['ts'] < end
                   and event.get('pid') == scope['pid'] and event.get('tid') == scope['tid']]
    launches = [event for event in host_events
                if event.get('cat') in ('cuda_driver', 'cuda_runtime')
                and 'LaunchKernel' in str(event.get('name', ''))]
    correlations = {str(event.get('args', {}).get('correlation')) for event in launches}
    if not correlations or 'None' in correlations:
        raise TraceCaptureError('Case has no attributable CUDA kernel launch evidence')
    if len(correlations) != len(launches):
        raise TraceCaptureError('Duplicate launch correlation has no unique causal mapping')
    for event in events:
        if event.get('cat') not in ('cuda_driver', 'cuda_runtime') or 'LaunchKernel' not in str(event.get('name', '')):
            continue
        if str(event.get('args', {}).get('correlation')) in correlations and event not in launches:
            raise TraceCaptureError('Launch correlation is reused outside the trusted case scope')
    kernels = [event for event in events if event.get('cat') == 'kernel'
               and str(event.get('args', {}).get('correlation')) in correlations]
    if not kernels:
        raise TraceCaptureError('CUDA launches exist but correlated GPU activities are absent')
    observed = {str(event.get('args', {}).get('correlation')) for event in kernels}
    if not correlations.issubset(observed):
        raise TraceCaptureError('Some CUDA launches lack correlated GPU activity')
    identities = set()
    for event in kernels:
        if not _number(event.get('ts')) or not _number(event.get('dur')) or event['dur'] < 0:
            raise TraceCaptureError('Invalid kernel activity timestamps')
        if event['ts'] < begin or event['ts'] + event['dur'] > end:
            raise TraceCaptureError('Correlated kernel lies outside the synchronized case range')
        arguments = event.get('args', {})
        if arguments.get('device') is None or arguments.get('context') is None:
            raise TraceCaptureError('Kernel device/context evidence is missing')
        identities.add((str(arguments['device']), str(arguments['context'])))
    if len(identities) != 1:
        raise TraceCaptureError('Case contains multiple GPU device/context identities')
    metadata = [event for event in events if event.get('ph') == 'M']
    sliced = {key: value for key, value in trace.items() if key != 'traceEvents'}
    sliced['traceEvents'] = [*metadata, *host_events, *kernels]
    sliced['yjx_case'] = {'label': label, 'range_ts': begin, 'range_end': end,
                          'launch_correlations': sorted(correlations),
                          'kernel_correlations': sorted(observed),
                          'capture_protocol': 'single_session_correlated_case_ranges_v1'}
    return sliced


def case_traces(trace, labels):
    if len(set(labels)) != len(labels):
        raise TraceCaptureError('Requested case labels are not unique')
    results = {}
    used = set()
    previous_end = None
    for label in labels:
        selected = case_trace(trace, label)
        identity = selected['yjx_case']
        correlations = set(identity['launch_correlations'])
        if correlations & used:
            raise TraceCaptureError('Different cases reuse CUDA launch correlations')
        if previous_end is not None and identity['range_ts'] < previous_end:
            raise TraceCaptureError('Trusted sequential case ranges overlap or run out of order')
        previous_end = identity['range_end']
        used.update(correlations)
        results[label] = selected
    return results
