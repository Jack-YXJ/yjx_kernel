#!/usr/bin/env python3
"""Forwarding shim to canonical `starmind_v22_hg32/hardgate/strict_universal_final_eval.py` (eliminates split-brain)."""
from __future__ import annotations

import runpy
from pathlib import Path
import sys

_SELF = Path(__file__).resolve()
_CANDS = (
    _SELF.parent.parent.parent / "starmind_v22_hg32/hardgate/strict_universal_final_eval.py",
    Path("/data/weiruiyang2024/yjx_kernel/starmind_v22_hg32/hardgate/strict_universal_final_eval.py"),
)
CANONICAL = next(p for p in _CANDS if p.is_file() and p.resolve() != _SELF)
if str(CANONICAL.parent) not in sys.path:
    sys.path.insert(0, str(CANONICAL.parent))

from strict_universal_final_eval import *  # noqa: F401,F403

if __name__ == "__main__":
    runpy.run_path(str(CANONICAL), run_name="__main__")
