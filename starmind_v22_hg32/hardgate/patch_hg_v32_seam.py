#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Atomic seam patcher adding strictly opt-in `STARMIND_HG_V32_ANTI_QUANT=1` to `baseline/execution.py`.

Leaves frozen `baseline/kernelbench/hard_gate.py` and `baseline/kernelbench/evaluate.py` 100% untouched.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import py_compile
import shutil

ROOT = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
EXPECTED_HG_SHA256 = "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f"
EXPECTED_EVAL_SHA256 = "4f299c5db60a7e6009c4989d7789a0275b6313a6899dc6d1520d67255e264b5f"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patch_execution_py() -> None:
    p = ROOT / "baseline/execution.py"
    bak = p.with_name(p.name + ".pre_hg32.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
    src = p.read_text(encoding="utf-8")
    if "STARMIND_HG_V32_ANTI_QUANT" in src:
        print("[patch_hg32] baseline/execution.py already patched.")
        return

    old_block = (
        "        # Layer 1: Zero-GPU Pre-Eval AST Hard Gate (runs in <10ms before GPU lock/bwrap)\n"
        "        if gate_enabled and not effective_allow_v0:\n"
        "            rejects = hard_gate_rejects(source)\n"
        "            if rejects:"
    )
    new_block = (
        "        # Layer 1: Zero-GPU Pre-Eval AST Hard Gate (runs in <10ms before GPU lock/bwrap)\n"
        "        if gate_enabled and not effective_allow_v0:\n"
        "            rejects = hard_gate_rejects(source)\n"
        "            if os.environ.get(\"STARMIND_HG_V32_ANTI_QUANT\", \"\").strip() == \"1\":\n"
        "                from scripts.hard_gate_v32 import hard_gate_v32_extra_rejects\n"
        "                rejects = list(rejects) + hard_gate_v32_extra_rejects(source)\n"
        "            if rejects:"
    )
    if old_block not in src:
        raise RuntimeError("Could not find Layer-1 AST hard_gate_rejects(source) block in baseline/execution.py")
    src = src.replace(old_block, new_block, 1)

    tmp = p.with_name(p.name + f".tmp.{os.getpid()}.py")
    tmp.write_text(src, encoding="utf-8", newline="\n")
    try:
        py_compile.compile(str(tmp), doraise=True)
        os.replace(tmp, p)
        print("[patch_hg32] Patched baseline/execution.py cleanly with opt-in STARMIND_HG_V32_ANTI_QUANT.")
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    patch_execution_py()
    hg = sha256_file(ROOT / "baseline/kernelbench/hard_gate.py")
    ev = sha256_file(ROOT / "baseline/kernelbench/evaluate.py")
    assert hg == EXPECTED_HG_SHA256, f"hard_gate.py SHA mismatch: {hg}"
    assert ev == EXPECTED_EVAL_SHA256, f"evaluate.py SHA mismatch: {ev}"
    print(f"[patch_hg32] VERIFIED frozen hard_gate.py ({hg[:12]}) & evaluate.py ({ev[:12]}) UNTOUCHED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
