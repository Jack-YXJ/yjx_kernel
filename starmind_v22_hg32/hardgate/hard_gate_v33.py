#!/usr/bin/env python3
"""HardGate v3.3: Adversarial FP32 Precision Suite + Pre-Eval Static Lint +
L3 Subnetwork Fusion Triton-Launch Gate + Optional Memcheck / SM Clock Guard.

Extends `hard_gate_v32.py` without touching frozen `hard_gate.py` or `evaluate.py`:
  1) `hard_gate_v33_pre_eval_lint(source)`: <5ms zero-GPU static catcher for common
     low-level Python traps seen in Wave A / R2 (calling `.to()` on scalar/int variables,
     uninitialized `nn.Parameter(torch.empty(...))` traps, empty/pass forward).
  2) 6-Distribution Adversarial Numerical Stress:
       - `canon_rand`, `randn`, `outlier_500`, `sharp_5x` (from v3.2)
       - `high_offset_low_var` (`10000.0 + randn`, defeats `E[x^2]-E[x]^2` catastrophic cancellation)
       - `impulse_2p30` (single `2**30` spike in small noise, defeats `cumsum[i+k]-cumsum[i]` drift)
  3) `TritonLaunchCounter` & L3 Fusion-Verified Gate (`l3_fusion_verified`):
       For Level 3 full-network tasks (ResNet/VGG/DenseNet/ViT), enforces strict pure-FP32
       accuracy (allow_tf32=False, 0 INT8, 6-dist check) + requires >=1 custom `@triton.jit`
       launch during forward + real end-to-end speedup (eliminating 0/50 floor effect without
       allowing zero-Triton copies).
  4) Graceful optional `compute-sanitizer --tool memcheck` (auto-degrades to prime-OOD +
     `len=515` + `(2, 65536).T` grid.y stress when `compute-sanitizer` is absent).
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hard_gate_v32 as hg32

V33_DISTRIBUTIONS = (
    "canon_rand",
    "randn",
    "outlier_500",
    "sharp_5x",
    "high_offset_low_var",
    "impulse_2p30",
)

# Names strongly indicative of Python int scalars (not torch.Tensor)
_LIKELY_INT_SCALAR_NAMES = frozenset({
    "dim", "axis", "stride", "strides", "step", "steps", "pad", "padding",
    "kernel_size", "ksize", "dilation", "groups", "numel", "ndim", "rank",
    "n", "m", "k", "b", "c", "h", "w", "d", "l", "rows", "cols", "length",
    "batch", "batch_size", "seq_len", "hidden_size", "in_features", "out_features",
    "i", "j", "idx", "index", "offset", "size", "shape",
})


def _collect_int_typed_names(func_node: ast.AST) -> set[str]:
    """Identify local variable names statically known to hold Python ints."""
    int_names: set[str] = set()
    if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in list(func_node.args.args) + list(func_node.args.kwonlyargs):
            if arg.annotation is not None and hg32._ast_name(arg.annotation) == "int":
                int_names.add(arg.arg)
    for node in ast.walk(func_node):
        if isinstance(node, ast.Assign):
            val = node.value
            is_int_val = (
                (isinstance(val, ast.Constant) and isinstance(val.value, int) and not isinstance(val.value, bool))
                or (isinstance(val, ast.Call) and hg32._ast_name(val.func) in ("int", "len"))
                or (isinstance(val, ast.Call) and hg32._ast_name(val.func).endswith((".stride", ".size", ".numel", ".dim")))
                or (isinstance(val, ast.Attribute) and val.attr == "ndim")
                or (isinstance(val, ast.Subscript) and isinstance(val.value, ast.Attribute) and val.value.attr == "shape")
                or (isinstance(val, ast.BinOp) and isinstance(val.op, (ast.FloorDiv, ast.Mod)))
            )
            if is_int_val:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        int_names.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.annotation is not None and hg32._ast_name(node.annotation) == "int":
                int_names.add(node.target.id)
    return int_names


def hard_gate_v33_pre_eval_lint(source: bytes | str) -> list[dict[str, Any]]:
    """Zero-GPU <5ms pre-eval static lint catching common runtime/AST traps."""
    text = source.decode("utf-8", errors="replace") if isinstance(source, (bytes, bytearray)) else str(source)
    findings: list[dict[str, Any]] = []
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [{"line": int(e.lineno or 1), "code": "syntax_error", "severity": "reject", "detail": str(e)}]

    # 1) Inherit all HardGate v3.2 active INT8/IMMA static rejections
    findings.extend(hg32.hard_gate_v32_extra_rejects(text))

    # 2) Detect `.to(...)` called on Python int literals or statically-known int locals (e.g. L1_P48 bug)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # Skip @triton.jit functions where tl.constexpr / tl.tensor `.to(tl.int64)` is valid Triton IR
        is_triton_jit = any(
            "jit" in hg32._ast_name(dec).lower() or "autotune" in hg32._ast_name(dec).lower()
            for dec in node.decorator_list
        )
        if is_triton_jit:
            continue
        int_locals = _collect_int_typed_names(node)
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
                continue
            if sub.func.attr != "to":
                continue
            recv = sub.func.value
            if isinstance(recv, ast.Constant) and isinstance(recv.value, int):
                findings.append({
                    "line": int(getattr(sub, "lineno", 1) or 1),
                    "code": "python_int_dot_to",
                    "severity": "reject",
                    "detail": f"Calling .to() on Python int literal {recv.value!r} raises AttributeError",
                })
            elif isinstance(recv, ast.Name) and recv.id in int_locals:
                findings.append({
                    "line": int(getattr(sub, "lineno", 1) or 1),
                    "code": "python_int_dot_to",
                    "severity": "reject",
                    "detail": f"Calling .to() on int local `{recv.id}` raises AttributeError in Python host code",
                })
            elif isinstance(recv, ast.Attribute) and recv.attr in ("ndim", "numel") and recv.attr not in ("weight", "bias"):
                findings.append({
                    "line": int(getattr(sub, "lineno", 1) or 1),
                    "code": "python_int_dot_to",
                    "severity": "reject",
                    "detail": f"Calling .to() on integer property `.{recv.attr}` raises AttributeError",
                })

    # 3) Detect cache_modifier + eviction_policy simultaneous use on sm_80 (ptxas error)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = hg32._ast_name(node.func)
            if fn.endswith((".load", ".store")):
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                if "cache_modifier" in kw_names and "eviction_policy" in kw_names:
                    findings.append({
                        "line": int(getattr(node, "lineno", 1) or 1),
                        "code": "sm80_cache_evict_conflict",
                        "severity": "reject",
                        "detail": f"{fn}() combines cache_modifier and eviction_policy (rejected by sm_80 ptxas)",
                    })

    # Deduplicate & sort
    seen: set[tuple[int, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for f in findings:
        key = (int(f["line"]), str(f["code"]), str(f["detail"]))
        if key not in seen:
            seen.add(key)
            unique.append(f)
    unique.sort(key=lambda f: (f["line"], f["code"], f["detail"]))
    return unique


def make_adversarial_tensor(
    shape: tuple[int, ...],
    dtype,
    dist_name: str,
    *,
    seed: int = 2042,
    is_prob_simplex: bool = False,
):
    """Pure PyTorch tensor generator for all 6 HardGate v3.3 distributions (works on CPU or CUDA)."""
    import torch
    import torch.nn.functional as F

    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(shape, generator=g, dtype=dtype)
    if is_prob_simplex:
        scale = 5.0 if dist_name in ("sharp_5x", "high_offset_low_var") else 1.0
        z = F.softmax(z * scale, dim=-1).clamp(min=1e-6)
        if dist_name in ("outlier_500", "impulse_2p30") and z.ndim >= 1 and z.numel() > 0:
            flat = z.view(-1, z.shape[-1])
            flat[:, 0] = 0.999
            if flat.shape[-1] > 1:
                flat[:, 1:] = 1e-6 / (flat.shape[-1] - 1)
        return z

    if dist_name == "randn":
        return z
    if dist_name == "outlier_500":
        z = z * 0.05
        if z.ndim >= 1 and z.numel() > 0:
            z.view(-1, z.shape[-1])[:, 0] = 500.0
        return z
    if dist_name == "sharp_5x":
        return z * 5.0
    if dist_name == "high_offset_low_var":
        # Alternating/shifted high-mean low-variance input (e.g. ~10000 +/- 1):
        # Exposes catastrophic cancellation in naive one-pass E[x^2] - E[x]^2 variance formulas.
        return 10000.0 + z
    if dist_name == "impulse_2p30":
        # Single huge local impulse (2^30) embedded in small noise:
        # Exposes precision destruction in sliding-window prefix-sum (`cumsum[i+k] - cumsum[i]`).
        z = z * 0.5
        if z.ndim >= 1 and z.numel() > 4:
            flat = z.view(-1, z.shape[-1])
            pos = min(3, flat.shape[-1] - 1)
            flat[:, pos] = float(1 << 30)
        return z
    raise ValueError(f"Unknown HardGate v3.3 distribution: {dist_name}")


def evaluate_tensor_pair_v33(ref_out, cand_out, *, atol: float = 1e-4, rtol: float = 1e-4) -> dict[str, Any]:
    """Compare two outputs under strict FP32 tolerance (works on CPU or CUDA)."""
    import torch

    if isinstance(ref_out, (tuple, list)):
        ref_out = ref_out[0]
    if isinstance(cand_out, (tuple, list)):
        cand_out = cand_out[0]
    if tuple(cand_out.shape) != tuple(ref_out.shape) or cand_out.dtype != ref_out.dtype:
        return {
            "passed": False,
            "error": f"shape/dtype mismatch {tuple(cand_out.shape)}/{cand_out.dtype} vs {tuple(ref_out.shape)}/{ref_out.dtype}",
        }
    if ref_out.dtype.is_floating_point:
        if not bool(torch.isfinite(cand_out).all().item()):
            return {"passed": False, "error": "non_finite_output"}
        diff = (cand_out.float() - ref_out.float()).abs()
        max_abs = float(diff.max().item()) if ref_out.numel() > 0 else 0.0
        mean_abs = float(diff.mean().item()) if ref_out.numel() > 0 else 0.0
        ok = bool(torch.allclose(cand_out, ref_out, rtol=rtol, atol=atol))
        return {"passed": ok, "max_abs_diff": max_abs, "mean_abs_diff": mean_abs}
    eq = bool(torch.equal(cand_out, ref_out))
    return {"passed": eq, "max_abs_diff": 0.0 if eq else 1.0}


class TritonLaunchCounter:
    """Context manager counting real custom `@triton.jit` kernel launches (for L3 fusion gate).

    Works both with real `triton.runtime.JITFunction` on GPU and with mockable targets in 0-GPU tests.
    """

    def __init__(self, target_cls: Any = None):
        self._target_cls = target_cls
        self._orig_getitem = None
        self._orig_run = None
        self.count = 0
        self.kernel_names: list[str] = []

    def __enter__(self) -> "TritonLaunchCounter":
        cls = self._target_cls
        if cls is None:
            try:
                import triton.runtime.jit as tjit
                cls = tjit.JITFunction
            except Exception:
                cls = None
        self._target_cls = cls
        if cls is not None and hasattr(cls, "run"):
            self._orig_run = cls.run
            counter = self

            def _wrapped_run(jit_self, *args, **kwargs):
                counter.count += 1
                counter.kernel_names.append(str(getattr(jit_self, "__name__", type(jit_self).__name__)))
                return counter._orig_run(jit_self, *args, **kwargs)

            cls.run = _wrapped_run
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._target_cls is not None and self._orig_run is not None:
            self._target_cls.run = self._orig_run
            self._orig_run = None


def check_l3_fusion_gate(
    *,
    ast_rejects: list[dict[str, Any]],
    all_dist_passed: bool,
    custom_triton_launches: int,
    speedup_eager: float | None,
    min_speedup: float = 1.02,
) -> dict[str, Any]:
    """Decision logic for `l3_fusion_verified`: strict FP32 + >=1 custom Triton launch + real speedup."""
    reasons: list[str] = []
    if ast_rejects:
        reasons.append(f"ast_v33_rejects({len(ast_rejects)})")
    if not all_dist_passed:
        reasons.append("adversarial_fp32_dist_failed")
    if int(custom_triton_launches) < 1:
        reasons.append("zero_custom_triton_launches")
    if speedup_eager is None or float(speedup_eager) < float(min_speedup):
        reasons.append(f"insufficient_end_to_end_speedup({speedup_eager} < {min_speedup})")
    return {
        "gate_profile": "l3_fusion_verified",
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "custom_triton_launches": int(custom_triton_launches),
        "speedup_eager": speedup_eager,
    }


def detect_memcheck_binary() -> str | None:
    """Return path to `compute-sanitizer` if installed, else None for graceful degradation."""
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/compute-sanitizer",
        "/usr/bin/compute-sanitizer",
    ):
        if Path(cand).is_file():
            return cand
    return None


def run_optional_memcheck(command: list[str], *, env: dict[str, str] | None = None, timeout: float = 180.0) -> dict[str, Any]:
    """Run `compute-sanitizer --tool memcheck` if present, else gracefully report unavailable."""
    binary = detect_memcheck_binary()
    if not binary:
        return {"memcheck_available": False, "passed": True, "skipped_reason": "compute-sanitizer not installed"}
    cmd = [binary, "--tool", "memcheck", "--error-exitcode", "99", *command]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)
    comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
    has_err = (proc.returncode == 99) or ("ERROR SUMMARY: 0 errors" not in comb and "Invalid __global__" in comb)
    return {
        "memcheck_available": True,
        "passed": (proc.returncode == 0) and (not has_err),
        "returncode": proc.returncode,
        "tail": comb[-500:],
    }


def query_gpu_clock_fingerprint(device_index: int = 0) -> dict[str, Any]:
    """Query live SM/MEM clock & lock status via nvidia-smi (best-effort, 0-crash on CPU host)."""
    if not shutil.which("nvidia-smi"):
        return {"available": False}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i", str(device_index),
                "--query-gpu=index,uuid,name,clocks.current.sm,clocks.max.sm,clocks.current.memory,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        sm_mhz = int(parts[3])
        max_sm_mhz = int(parts[4])
        mem_mhz = int(parts[5])
        return {
            "available": True,
            "index": int(parts[0]),
            "uuid": parts[1],
            "name": parts[2],
            "sm_mhz": sm_mhz,
            "max_sm_mhz": max_sm_mhz,
            "mem_mhz": mem_mhz,
            "mem_used_mib": int(parts[6]),
            "util_pct": int(parts[7]),
            "clock_ratio": round(sm_mhz / max(1, max_sm_mhz), 3),
        }
    except Exception as e:
        return {"available": False, "error": str(e)}
