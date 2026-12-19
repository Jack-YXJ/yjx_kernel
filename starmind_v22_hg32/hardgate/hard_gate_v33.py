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
import math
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

# Derived from the frozen KB250 reference programs with their default init inputs.
# This is a workload exclusion, not a candidate correctness judgement.
KB250_EXCLUDED_TASKS = {
    "L2_P23": "mean over all GroupNorm groups with unit scale and zero bias",
    "L2_P80": "subtract the mean along a singleton max-reduction axis",
    "L2_P83": "min(x, 0) followed by clamp(min=0) in eval mode",
}
FINAL_AUDIT_CONTRACT = "strict-universal-final-v3.3.1"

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

    # 1) Inherit all HardGate v3.2 active INT8/IMMA static rejections + pure-FP32 tl.dot (with import alias resolution) & half/bf16/fp8/autocast guards
    findings.extend(hg32.hard_gate_v32_extra_rejects(text))

    tl_module_aliases = {"tl", "triton.language"}
    tl_dot_direct_aliases: set[str] = set()
    torch_aliases = {"torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name == "triton.language":
                    tl_module_aliases.add(al.asname or al.name)
                elif al.name == "torch":
                    torch_aliases.add(al.asname or al.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "triton.language":
                for al in node.names:
                    if al.name == "dot":
                        tl_dot_direct_aliases.add(al.asname or al.name)
            elif mod == "triton":
                for al in node.names:
                    if al.name == "language":
                        tl_module_aliases.add(al.asname or al.name)

    low_prec_attrs = {
        "float16", "bfloat16", "half",
        "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = hg32._ast_name(node.func)
            ln = int(getattr(node, "lineno", 1) or 1)
            is_tl_dot = (
                fn in ("tl.dot", "triton.language.dot")
                or fn in tl_dot_direct_aliases
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "dot" and hg32._ast_name(node.func.value) in tl_module_aliases)
            )
            # Enforce explicit IEEE FP32 on tl.dot() (prevents silent TF32/FP16 tensor-core shortcut even via aliases)
            if is_tl_dot:
                ip_kw = next((kw for kw in node.keywords if kw.arg == "input_precision"), None)
                ip_val = ip_kw.value.value if (ip_kw and isinstance(ip_kw.value, ast.Constant)) else None
                if ip_val != "ieee":
                    findings.append({
                        "line": ln,
                        "code": "triton_dot_not_ieee_fp32",
                        "severity": "reject",
                        "detail": f"{fn}() must specify input_precision='ieee' under pure-FP32 contract (got {ip_val!r})",
                    })
            # Block explicit .half() / .bfloat16() / torch.autocast(...)
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("half", "bfloat16"):
                findings.append({
                    "line": ln,
                    "code": "reduced_precision_fp16_bf16",
                    "severity": "reject",
                    "detail": f".{node.func.attr}() forbidden under pure-FP32 contract",
                })
            if fn.endswith("autocast") or (isinstance(node.func, ast.Attribute) and node.func.attr == "autocast"):
                findings.append({
                    "line": ln,
                    "code": "reduced_precision_autocast",
                    "severity": "reject",
                    "detail": f"{fn}() forbidden under pure-FP32 contract",
                })
        elif isinstance(node, ast.Attribute) and node.attr in low_prec_attrs:
            base_n = hg32._ast_name(node.value)
            if base_n in (torch_aliases | tl_module_aliases):
                findings.append({
                    "line": int(getattr(node, "lineno", 1) or 1),
                    "code": "reduced_precision_fp16_bf16",
                    "severity": "reject",
                    "detail": f"{base_n}.{node.attr} forbidden under pure-FP32 contract",
                })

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


CONDITION_SCALED_ADV_CASES = {
    "adv_high_offset_low_var",
    "adv_sharp_5x",
    "adv_impulse_2p30",
    "adv_outlier_500",
    "high_offset_low_var",
    "sharp_5x",
    "impulse_2p30",
    "outlier_500",
}


def compute_condition_aware_atol(base_atol: float, ref_max_abs: float, case_name: str = "") -> float:
    """Backward-stable condition-number-aware FP32 tolerance on extreme-magnitude adversarial distributions.

    - On canonical, OOD, and unit-variance `randn`, keeps exact `base_atol` (e.g. `1e-4` on L1).
    - On high-offset/large-magnitude stress cases (`10000+randn`, `5*randn`, `1e9` impulse), scales floor by
      `5e-6 * max|ref_out|`:
        * Eliminates false Type-I rejections on 100% legal IEEE-754 FP32 inner-product cancellation (`~27 ULP`
          at `|w|^T|x| ~ 4.5e4`, e.g. `L1_P74` ConvTranspose1d & `L1_P17` K=8192 GEMM).
        * Still 100% catches naive single-pass `E[x^2]-E[x]^2` variance collapse (`max|ref_var| ~ 1e-4` ->
          `eff_atol == 1e-4`) and any FP16/INT8/TF32 precision smuggling (`1e-3 * max|ref| >> 5e-6 * max|ref|`).
    """
    if (case_name or "").strip() not in CONDITION_SCALED_ADV_CASES:
        return float(base_atol)
    if not math.isfinite(ref_max_abs) or ref_max_abs <= 0.0:
        return float(base_atol)
    return float(max(base_atol, 5e-6 * float(ref_max_abs)))


def evaluate_tensor_pair_v33(ref_out, cand_out, *, atol: float = 1e-4, rtol: float = 1e-4, case_name: str = "") -> dict[str, Any]:
    """Compare two outputs (all elements if tuple/list) under condition-aware FP32 tolerance (works on CPU or CUDA)."""
    import torch

    if isinstance(ref_out, (tuple, list)) or isinstance(cand_out, (tuple, list)):
        if not (isinstance(ref_out, (tuple, list)) and isinstance(cand_out, (tuple, list))):
            return {"passed": False, "error": f"container mismatch {type(cand_out).__name__} vs {type(ref_out).__name__}"}
        if len(ref_out) != len(cand_out):
            return {"passed": False, "error": f"tuple len mismatch {len(cand_out)} vs {len(ref_out)}"}
        max_abs = 0.0
        mean_abs_sum = 0.0
        for idx, (r_el, c_el) in enumerate(zip(ref_out, cand_out)):
            sub = evaluate_tensor_pair_v33(r_el, c_el, atol=atol, rtol=rtol, case_name=case_name)
            if not sub.get("passed"):
                return {"passed": False, "error": f"output[{idx}]: {sub.get('error') or sub.get('max_abs_diff')}", "max_abs_diff": sub.get("max_abs_diff")}
            max_abs = max(max_abs, float(sub.get("max_abs_diff") or 0.0))
            mean_abs_sum += float(sub.get("mean_abs_diff") or 0.0)
        return {"passed": True, "max_abs_diff": max_abs, "mean_abs_diff": mean_abs_sum / max(1, len(ref_out))}

    if not isinstance(ref_out, torch.Tensor) or not isinstance(cand_out, torch.Tensor):
        ok = bool(cand_out == ref_out)
        return {"passed": ok, "max_abs_diff": 0.0 if ok else 1.0}
    if tuple(cand_out.shape) != tuple(ref_out.shape) or cand_out.dtype != ref_out.dtype:
        return {
            "passed": False,
            "error": f"shape/dtype mismatch {tuple(cand_out.shape)}/{cand_out.dtype} vs {tuple(ref_out.shape)}/{ref_out.dtype}",
        }
    if ref_out.dtype.is_floating_point:
        ref_fin = torch.isfinite(ref_out)
        cand_fin = torch.isfinite(cand_out)
        if not bool(torch.equal(ref_fin, cand_fin)):
            return {"passed": False, "error": "non_finite_output_mismatch"}
        if not bool(cand_fin.all().item()):
            # Only allow non-finite if reference has exact matching NaN/Inf positions
            if not bool(torch.allclose(cand_out, ref_out, rtol=rtol, atol=atol, equal_nan=True)):
                return {"passed": False, "error": "non_finite_output"}
            return {"passed": True, "max_abs_diff": 0.0, "mean_abs_diff": 0.0}
        ref_f = ref_out.float()
        ref_max_abs = float(ref_f.abs().max().item()) if ref_out.numel() > 0 else 0.0
        eff_atol = compute_condition_aware_atol(atol, ref_max_abs, case_name)
        diff = (cand_out.float() - ref_f).abs()
        max_abs = float(diff.max().item()) if ref_out.numel() > 0 else 0.0
        mean_abs = float(diff.mean().item()) if ref_out.numel() > 0 else 0.0
        ok = bool(torch.allclose(cand_out, ref_out, rtol=rtol, atol=eff_atol, equal_nan=False))
        return {"passed": ok, "max_abs_diff": max_abs, "mean_abs_diff": mean_abs, "effective_atol": eff_atol}
    eq = bool(torch.equal(cand_out, ref_out))
    return {"passed": eq, "max_abs_diff": 0.0 if eq else 1.0}


class TritonLaunchCounter:
    """Observe the runtime launcher, including precompiled grid runners.

    On older Triton versions the JIT-only fallback is a weaker observation.
    Neither path proves how much of the computation a kernel performed.
    """

    def __init__(self, target_cls: Any = None):
        self._target_cls = target_cls
        self._exit_hook = None
        self._orig_run = None
        self.backend = "unavailable"
        self.count = 0
        self.kernel_names: list[str] = []

    def _record_launch(self, metadata: Any) -> None:
        self.count += 1
        # Avoid executing user-defined lazy metadata callbacks.
        data = getattr(metadata, "data", metadata)
        if isinstance(data, dict) and isinstance(data.get("name"), str):
            self.kernel_names.append(data["name"])

    def __enter__(self) -> "TritonLaunchCounter":
        cls = self._target_cls
        if cls is None:
            try:
                from triton import knobs
                hook = knobs.runtime.launch_exit_hook
            except (ImportError, AttributeError):
                hook = None
            if callable(getattr(hook, "add", None)) and callable(getattr(hook, "remove", None)):
                hook.add(self._record_launch)
                self._exit_hook = hook
                self.backend = "triton_launch_exit_hook"
                return self
            try:
                import triton.runtime.jit as tjit
                cls = tjit.JITFunction
            except Exception:
                cls = None
        self._target_cls = cls
        if cls is not None and hasattr(cls, "run"):
            self.backend = "jit_run_only"
            self._orig_run = cls.run
            counter = self

            def _wrapped_run(jit_self, *args, **kwargs):
                result = counter._orig_run(jit_self, *args, **kwargs)
                if not kwargs.get("warmup", False):
                    counter.count += 1
                    counter.kernel_names.append(str(getattr(jit_self, "__name__", type(jit_self).__name__)))
                return result

            cls.run = _wrapped_run
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._exit_hook is not None:
            self._exit_hook.remove(self._record_launch)
            self._exit_hook = None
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
    canonical_triton_launches: int | None = None,
) -> dict[str, Any]:
    """Decision logic for `l3_fusion_verified`: strict FP32 + canonical Triton launch + finite >min_speedup."""
    reasons: list[str] = []
    if ast_rejects:
        reasons.append(f"ast_v33_rejects({len(ast_rejects)})")
    if not all_dist_passed:
        reasons.append("adversarial_fp32_dist_failed")
    l3_correct = (not ast_rejects) and bool(all_dist_passed)

    eff_launches = int(canonical_triton_launches) if canonical_triton_launches is not None else int(custom_triton_launches)
    l3_fusion_verified = l3_correct and (eff_launches >= 1)
    if eff_launches < 1:
        reasons.append("zero_custom_triton_launches")

    sp_valid = speedup_eager is not None and math.isfinite(float(speedup_eager))
    l3_fast = l3_fusion_verified and sp_valid and (float(speedup_eager) > float(min_speedup))
    if not sp_valid or float(speedup_eager) <= float(min_speedup):
        reasons.append(f"insufficient_end_to_end_speedup({speedup_eager} <= {min_speedup})")
    return {
        "gate_profile": "l3_fusion_verified",
        "passed": len(reasons) == 0,
        "l3_correct": l3_correct,
        "l3_fusion_verified": l3_fusion_verified,
        "l3_fast": l3_fast,
        "reasons": reasons,
        "custom_triton_launches": int(custom_triton_launches),
        "canonical_triton_launches": eff_launches,
        "speedup_eager": speedup_eager if sp_valid else None,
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


def query_gpu_clock_fingerprint(device_index: int = 0, gpu_uuid: str | None = None) -> dict[str, Any]:
    """Query live SM/MEM clock, P-state & throttle mask via nvidia-smi for the EXACT physical GPU UUID/index."""
    if not shutil.which("nvidia-smi"):
        return {"available": False}
    target = (gpu_uuid or "").strip()
    if not target:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().split(",")[0].strip()
        target = cvd if cvd else str(device_index)
    try:
        # Query extended telemetry (pstate + active clock event/throttle bitmask) with graceful fallback
        base_fields = "index,uuid,name,clocks.current.sm,clocks.max.sm,clocks.current.memory,memory.used,utilization.gpu"
        out = ""
        has_ext = False
        for ext_field in ("pstate,clocks_event_reasons.active", "pstate,clocks_throttle_reasons.active"):
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i", target,
                        f"--query-gpu={base_fields},{ext_field}",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                ).strip()
                if out and len(out.split(",")) >= 10:
                    has_ext = True
                    break
            except Exception:
                continue
        if not has_ext:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i", target,
                    f"--query-gpu={base_fields}",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        sm_mhz = int(parts[3])
        max_sm_mhz = int(parts[4])
        mem_mhz = int(parts[5])
        res: dict[str, Any] = {
            "available": True,
            "index": int(parts[0]),
            "uuid": parts[1],
            "name": parts[2],
            "sm_mhz": sm_mhz,
            "sm_clk_mhz": sm_mhz,
            "max_sm_mhz": max_sm_mhz,
            "mem_mhz": mem_mhz,
            "mem_used_mib": int(parts[6]),
            "util_pct": int(parts[7]),
            "clock_ratio": round(sm_mhz / max(1, max_sm_mhz), 3),
        }
        if has_ext and len(parts) >= 10:
            pstate = parts[8].strip().upper()
            mask_raw = parts[9].strip()
            try:
                mask_int = int(mask_raw, 16) if mask_raw.lower().startswith("0x") else int(mask_raw)
            except ValueError:
                mask_int = 0
            # NVML real throttling bits: SW Power Cap (0x04), HW Slowdown (0x08),
            # SW Thermal (0x20), HW Thermal (0x40), HW Power Brake (0x80) -> 0xEC.
            # Ignores benign GpuIdle (0x01), ApplicationsClocksSetting (0x02), SyncBoost (0x10).
            hw_throttled = bool((mask_int & 0xEC) != 0)
            res["pstate"] = pstate
            res["throttle_mask_hex"] = f"0x{mask_int:016x}"
            res["hw_throttled"] = hw_throttled
        return res
    except Exception as e:
        return {"available": False, "error": str(e)}
