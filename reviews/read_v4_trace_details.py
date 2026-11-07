"""Inspect existing traces using stdlib only; do not start profiling."""
import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/yjx_kernel/runs/preflight-sum-20261108-a1/harness-result-v4.evidence/candidate_0')
traces = []
for path in sorted(root.glob('*.trace.json')):
    data = path.read_bytes()
    trace = json.loads(data)
    events = trace.get('traceEvents', [])
    categories = collections.Counter(str(event.get('cat', '')) for event in events)
    runtime = [event for event in events if event.get('cat') in ('cuda_runtime', 'cuda_driver', 'kernel', 'gpu_memcpy', 'gpu_memset')]
    related = [event for event in events if any(word in str(event.get('name', '')).lower()
               for word in ('launch', 'synchronize', 'sum', 'cupti', 'profiler'))]
    traces.append({'file': path.name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                   'metadata': {key: value for key, value in trace.items() if key != 'traceEvents'},
                   'categories': dict(categories), 'runtime_and_kernel_events': runtime,
                   'related_events': related, 'all_event_name_counts': dict(collections.Counter(str(event.get('name', '')) for event in events))})
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'traces': traces}, indent=2))
