"""Read-only search and timing source collection; no imports of inspected code."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

root = Path('/data/weiruiyang2024/starmind')
pattern = re.compile(r'set_default_device|set_default_tensor_type|with\s+torch\.device|default_device')
files = set()
for relative in ('baseline/kernelbench', 'third_party/KernelBench/src/kernelbench', 'third_party/KernelBench/scripts'):
    files.update((root / relative).rglob('*.py'))
files.add(root / 'baseline/execution.py')
hits = []
hashes = {}
for path in sorted(files):
    if path.name == 'pass.txt' or any(part in ('.obsidian', '.claudian') for part in path.parts):
        continue
    data = path.read_bytes()
    name = str(path.relative_to(root))
    hashes[name] = hashlib.sha256(data).hexdigest()
    for number, line in enumerate(data.decode('utf-8').splitlines(), 1):
        if pattern.search(line):
            hits.append({'path': name, 'line': number, 'text': line})
path = root / 'third_party/KernelBench/src/kernelbench/timing.py'
data = path.read_bytes()
print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(),
                  'search_pattern': pattern.pattern, 'searched_sha256': hashes, 'matches': hits,
                  'timing_source': {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(),
                                    'text': data.decode('utf-8')}}, indent=2))
