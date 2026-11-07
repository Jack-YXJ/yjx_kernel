"""Read pinned NCU scope implementation and source hashes, no execution."""
import hashlib
import json
from pathlib import Path
root = Path('/data/weiruiyang2024/yjx_kernel')
base = 'runs/profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1/'
names = [base+'inputs/ncu_profile.py', base+'inputs/profile_driver.py',
         'vendor/starmind/baseline/kernelbench/profile_wrapper.py',
         'vendor/starmind/baseline/kernelbench/profile_driver.py']
files = {}
for name in names:
    data = (root/name).read_bytes()
    files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'text': data.decode('utf-8')}
print(json.dumps(files, indent=2))
