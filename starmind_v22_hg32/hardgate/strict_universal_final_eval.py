#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Universal Strict Independent Final Evaluator & Lightweight Promotion OOD Smoke Gate.

Handles ANY KernelBench L1 or L2 task automatically via `get_init_inputs()` / `get_inputs()`:
  - Copies `state_dict()` from reference `Model` to candidate `ModelNew` whenever parameters exist.
  - Enforces runtime `TorchDispatchMode` zero-PyTorch-fallback guard (same pure-alloc/view whitelist
    as HardGate v3.1).
  - Supports TWO modes:
      1) `--mode final` (default): 5 canonical inputs (`seed=1042..1046`) + automatic legal OOD shapes
         + uncloned non-contiguous slices + 64 MiB L2 cache flush + 100-trial interleaved timing.
      2) `--mode ood-smoke`: ultra-fast (~5-10s) 2-case OOD / fallback branch compile + forward smoke
         check used by Supervisor Promotion (`STARMIND_PROMO_OOD_SMOKE=1`) to catch `NameError` /
         Triton `CompilationError` in fallback branches before promotion.
  - Never modifies frozen `hard_gate.py` or `evaluate.py`.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

# Pure allocation / view / metadata ATen ops allowed under TorchDispatchMode (matches HardGate v3.1)
ALLOWED_ATEN_OPS = {
    "aten.empty.memory_format",
    "aten.empty_strided.default",
    "aten.empty_like.default",
    "aten.new_empty.default",
    "aten.new_empty_strided.default",
    "aten.zeros.default",
    "aten.zeros_like.default",
    "aten.ones.default",
    "aten.ones_like.default",
    "aten.full.default",
    "aten.full_like.default",
    "aten.view.default",
    "aten._unsafe_view.default",
    "aten.reshape.default",
    "aten.alias.default",
    "aten.detach.default",
    "aten.as_strided.default",
    "aten.expand.default",
    "aten.unsqueeze.default",
    "aten.squeeze.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.transpose.int",
    "aten.permute.default",
    "aten.slice.Tensor",
    "aten.select.int",
    "aten.t.default",
    "aten.clone.default",
    "aten._to_copy.default",
    "aten.copy_.default",
    "aten.lift_fresh_copy.default",
    "aten.is_same_size.default",
    "aten._local_scalar_dense.default",
}


def strip_template_functions(src: str) -> tuple[str, bool]:
    """Remove only top-level `get_inputs` / `get_init_inputs` template helpers if present."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, False
    lines = src.splitlines(keepends=True)
    remove_ranges: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("get_inputs", "get_init_inputs"):
            remove_ranges.append((node.lineno - 1, node.end_lineno))
    if not remove_ranges:
        return src, False
    keep = [True] * len(lines)
    for a, b in remove_ranges:
        for i in range(max(0, a), min(len(lines), b)):
            keep[i] = False
    return "".join(l for l, k in zip(lines, keep) if k), True


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_ood_cases(
    ref_mod,
    init_inputs: list[Any],
    canon_inputs: list[Any],
    device,
    smoke_only: bool = False,
    v33_extra_ood: bool = False,
) -> list[tuple[str, list[Any]]]:
    """Derive legal non-overlapping OOD shapes and uncloned non-contiguous inputs for any L1/L2/L3 task."""
    import torch

    if not canon_inputs or not all(isinstance(t, torch.Tensor) for t in canon_inputs):
        return []

    # Detect if model has fixed feature dimensions (Linear / LayerNorm / RMSNorm / Conv / L3 Subnetwork)
    ref_tmp = ref_mod.Model(*init_inputs)
    has_params = any(True for _ in ref_tmp.parameters())
    is_conv_or_multi = any(
        isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.ConvTranspose2d, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
        for m in ref_tmp.modules()
    )
    is_linear_like = any(isinstance(m, torch.nn.Linear) for m in ref_tmp.modules()) or any(
        "weight" in n and p.ndim == 2 for n, p in ref_tmp.named_parameters()
    )
    is_norm_like = any(
        isinstance(m, (torch.nn.LayerNorm, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.GroupNorm))
        for m in ref_tmp.modules()
    ) or "rmsnorm" in (ref_mod.__file__ or "").lower() or "layernorm" in (ref_mod.__file__ or "").lower()
    is_pool_like = any(
        isinstance(m, (torch.nn.AvgPool1d, torch.nn.MaxPool1d, torch.nn.AvgPool2d, torch.nn.MaxPool2d, torch.nn.AvgPool3d, torch.nn.MaxPool3d))
        for m in ref_tmp.modules()
    )
    del ref_tmp

    cases: list[tuple[str, list[Any]]] = []
    x0 = canon_inputs[0]
    shape = list(x0.shape)
    dtype = x0.dtype

    def make_t(sh, seed, ref_t=x0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        dt = ref_t.dtype
        if dt.is_floating_point:
            return torch.randn(sh, generator=g, dtype=dt).to(device)
        hi = max(2, int(ref_t.max().item()) + 1) if ref_t.numel() > 0 else 16
        lo = max(0, int(ref_t.min().item())) if ref_t.numel() > 0 else 0
        if hi <= lo:
            hi = lo + 2
        return torch.randint(lo, hi, sh, generator=g, dtype=dt).to(device)

    if len(canon_inputs) == 1:
        if is_conv_or_multi and len(shape) >= 3:
            # L2/L3 Conv/ResNet/VGG/DenseNet/ViT modules: vary batch dim safely while keeping spatial/channel dims valid
            orig_b = max(1, int(shape[0]))
            b_list = [1] if smoke_only else sorted({1, max(1, orig_b // 2), min(orig_b, 3)})
            for idx, bsz in enumerate(b_list):
                sh = [bsz] + shape[1:]
                cases.append((f"ood_net_batch_{bsz}", [make_t(sh, 2050 + idx)]))
            big = make_t([max(2, min(orig_b, 4)) * 2] + shape[1:], 2099)
            cases.append(("ood_net_noncontig", [big[::2]]))
        elif is_linear_like and len(shape) >= 2:
            # Keep last feature dim fixed to match Linear weight; vary batch/leading dims + non-contig
            for idx, bsz in enumerate([17] if smoke_only else [1, 17, 131, 257]):
                sh = [bsz] + shape[1:]
                cases.append((f"ood_batch_{bsz}", [make_t(sh, 2100 + idx)]))
            # Non-contiguous sliced batch (uncloned!)
            big = make_t([66] + shape[1:], 2201)
            cases.append(("ood_noncontig_slice", [big[::2]]))
        elif is_norm_like and len(shape) >= 2:
            # Keep normalized trailing dims fixed, vary batch dim + non-contiguous batch slice
            for idx, bsz in enumerate([3] if smoke_only else [1, 3, 7, 11]):
                sh = [bsz] + shape[1:]
                cases.append((f"ood_norm_batch_{bsz}", [make_t(sh, 2300 + idx)]))
            big = make_t([10] + shape[1:], 2350)
            cases.append(("ood_norm_noncontig", [big[::2]]))
        elif not has_params:
            # Stateless op (Reduction / Softmax / GELU / Pool): vary ALL dims freely!
            if len(shape) == 3:
                if is_pool_like:
                    cand_shapes = [(2, 7, 65)] if smoke_only else [(1, 3, 33), (2, 7, 65), (5, 19, 257)]
                    if v33_extra_ood and not smoke_only:
                        cand_shapes.append((2, 4, 515))  # GPT-6.2-Sol audit 1-elem OOB boundary
                    for idx, sh in enumerate(cand_shapes):
                        cases.append((f"ood_pool3d_{sh}", [make_t(sh, 2400 + idx)]))
                    t = make_t((3, 65, 19), 2499).transpose(1, 2)
                    assert not t.is_contiguous()
                    cases.append(("ood_pool3d_noncontig", [t]))
                else:
                    cand_shapes = [(2, 513, 37)] if smoke_only else [
                        (1, 1, 1), (3, 19, 37), (5, 257, 131), (7, 513, 65)
                    ]
                    for idx, sh in enumerate(cand_shapes):
                        cases.append((f"ood_3d_{sh}", [make_t(sh, 2400 + idx)]))
                    # Uncloned transpose non-contiguous (triggers non-contig fallback paths!)
                    t = make_t((3, 37, 19), 2499).transpose(1, 2)
                    assert not t.is_contiguous()
                    cases.append(("ood_3d_transpose_noncontig", [t]))
            elif len(shape) == 2:
                cand_shapes = [(17, 131)] if smoke_only else [
                    (1, 1), (17, 131), (3, 515), (65, 1027)
                ]
                for idx, sh in enumerate(cand_shapes):
                    cases.append((f"ood_2d_{sh}", [make_t(sh, 2500 + idx)]))
                t = make_t((131, 17), 2599).transpose(0, 1)
                assert not t.is_contiguous()
                cases.append(("ood_2d_transpose_noncontig", [t]))
                if v33_extra_ood and not smoke_only:
                    # GPT-6.2-Sol audit: exposes CUDA grid.y > 65535 crashes on transposed 2D kernels
                    t_gy = make_t((2, 65536), 2598).transpose(0, 1)
                    assert not t_gy.is_contiguous()
                    cases.append(("ood_2d_gridy_65536_noncontig", [t_gy]))
            else:
                sh = [max(1, min(d, 19)) for d in shape]
                cases.append((f"ood_nd_{tuple(sh)}", [make_t(sh, 2600)]))
    elif len(canon_inputs) == 2 and canon_inputs[0].ndim == 2 and canon_inputs[1].ndim == 1 and not canon_inputs[1].dtype.is_floating_point:
        # Classification loss tasks like L1_P95 CrossEntropyLoss(predictions [N, C], targets [N])
        c_dim = shape[1]
        for idx, (bsz, nc) in enumerate([(17, min(c_dim, 513))] if smoke_only else [(1, min(c_dim, 64)), (17, min(c_dim, 513)), (131, c_dim)]):
            g_t = torch.Generator(device="cpu").manual_seed(2700 + idx)
            preds = make_t([bsz, nc], 2750 + idx)
            tgts = torch.randint(0, nc, (bsz,), generator=g_t, dtype=canon_inputs[1].dtype).to(device)
            cases.append((f"ood_ce_{bsz}x{nc}", [preds, tgts]))
        big_p = make_t([66, min(c_dim, 513)], 2799)
        g_t2 = torch.Generator(device="cpu").manual_seed(2798)
        big_t = torch.randint(0, min(c_dim, 513), (66,), generator=g_t2, dtype=canon_inputs[1].dtype).to(device)
        cases.append(("ood_ce_noncontig", [big_p[::2], big_t[::2]]))
    elif len(canon_inputs) in (2, 3) and all(t.ndim == 2 and t.dtype.is_floating_point for t in canon_inputs):
        # Distinguish matrix-multiply-like (A[M,K], B[K,N]) vs same-shape multi-tensor losses (KLDiv/Triplet)
        ref_src_low = Path(ref_mod.__file__).read_text(encoding="utf-8", errors="replace").lower() if ref_mod.__file__ else ""
        is_kldiv = "kldiv" in ref_src_low or "kldiv" in (ref_mod.__file__ or "").lower()
        is_matmul_pair = (
            len(canon_inputs) == 2
            and not is_kldiv
            and canon_inputs[0].shape[1] == canon_inputs[1].shape[0]
            and any(tok in ref_src_low for tok in ("matmul", "torch.mm", " @ ", "bmm", "einsum", "triu", "tril"))
        )
        if is_matmul_pair:
            mm_shapes = [((17, 33), (33, 19))] if smoke_only else [
                ((17, 17), (17, 17)),
                ((17, 33), (33, 19)),
                ((65, 131), (131, 67)),
            ]
            for idx, (s0, s1) in enumerate(mm_shapes):
                cases.append((f"ood_mm_{s0[0]}x{s0[1]}x{s1[1]}", [make_t(s0, 2800 + idx * 10, canon_inputs[0]), make_t(s1, 2801 + idx * 10, canon_inputs[1])]))
            a_nc = make_t((33, 17), 2991, canon_inputs[0]).transpose(0, 1)
            b_nc = make_t((19, 33), 2992, canon_inputs[1]).transpose(0, 1)
            cases.append(("ood_mm_noncontig", [a_nc, b_nc]))
        else:
            def make_loss_in(sh, base_seed):
                outs = []
                for k in range(len(canon_inputs)):
                    t = make_t(sh, base_seed + k * 31, canon_inputs[k])
                    if is_kldiv:
                        t = torch.softmax(t, dim=-1)
                    outs.append(t)
                return outs
            shapes = [(17, 131)] if smoke_only else [(1, 17), (17, 131), (65, 515)]
            for idx, sh in enumerate(shapes):
                cases.append((f"ood_loss2d_{sh}", make_loss_in(sh, 2800 + idx * 100)))
            nonc = [t.transpose(0, 1) for t in make_loss_in((131, 17), 2999)]
            if is_kldiv:
                nonc = [torch.softmax(t, dim=-1) for t in make_loss_in((66, 131), 2999)]
                nonc = [t[::2] for t in nonc]
            cases.append(("ood_loss2d_noncontig", nonc))

    # Filter out any OOD shape that the reference model itself rejects (e.g. fixed-dim L2/L3 modules),
    # and guarantee at least one non-contiguous view of canonical inputs when generic scaling fails.
    ref_chk = ref_mod.Model(*init_inputs).to(device).eval()
    legal_cases: list[tuple[str, list[Any]]] = []
    with torch.no_grad():
        for cname, c_in in cases:
            try:
                _ = ref_chk(*c_in)
                legal_cases.append((cname, c_in))
            except Exception:
                pass
        if not legal_cases:
            # Safe universal fallback: non-contiguous clone/slice on canonical shapes (if batch>=2) or fresh-seed canonical
            fallback_in = []
            made_nc = False
            for idx, ct in enumerate(canon_inputs):
                if isinstance(ct, torch.Tensor) and ct.ndim >= 2 and ct.shape[0] >= 2 and ct.numel() <= 64 * 1024 * 1024:
                    # Interleave doubled batch and slice ::2 to produce guaranteed non-contiguous view of exact shape
                    t_dev = make_t([ct.shape[0] * 2] + list(ct.shape[1:]), 2950 + idx, ct)[::2]
                    fallback_in.append(t_dev)
                    made_nc = True
                elif isinstance(ct, torch.Tensor):
                    fallback_in.append(make_t(list(ct.shape), 2950 + idx, ct))
                else:
                    fallback_in.append(ct)
            try:
                _ = ref_chk(*fallback_in)
                legal_cases.append(("ood_canon_noncontig" if made_nc else "ood_canon_altseed", fallback_in))
            except Exception:
                pass
    del ref_chk
    torch.cuda.empty_cache()
    return legal_cases[:2] if smoke_only else legal_cases


# Analytical A30 Hardware Roofline table (HBM BW = 933 GB/s, FP32 no-TF32 = 10.32 TFLOPS)
A30_HBM_GBPS = 933.0
A30_FP32_TFLOPS = 10.32
TASK_ROOFLINE_SPEC: dict[str, dict[str, Any]] = {
    "L1_P40": {"bound": "MEM", "min_bytes_gb": 0.5369, "flops_g": 0.671,  "roofline_ms": 0.5754},
    "L1_P44": {"bound": "MEM", "min_bytes_gb": 4.2950, "flops_g": 4.295,  "roofline_ms": 4.6034},
    "L1_P47": {"bound": "MEM", "min_bytes_gb": 8.5899, "flops_g": 2.147,  "roofline_ms": 9.2068},
    "L1_P48": {"bound": "MEM", "min_bytes_gb": 8.5899, "flops_g": 2.147,  "roofline_ms": 9.2068},
    "L1_P49": {"bound": "MEM", "min_bytes_gb": 8.5899, "flops_g": 2.147,  "roofline_ms": 9.2068},
    "L1_P51": {"bound": "MEM", "min_bytes_gb": 8.5920, "flops_g": 2.147,  "roofline_ms": 9.2090},
    "L1_P52": {"bound": "MEM", "min_bytes_gb": 8.5920, "flops_g": 2.147,  "roofline_ms": 9.2090},
    "L1_P53": {"bound": "MEM", "min_bytes_gb": 8.5899, "flops_g": 2.147,  "roofline_ms": 9.2068},
    "L1_P88": {"bound": "MEM", "min_bytes_gb": 0.5369, "flops_g": 1.074,  "roofline_ms": 0.5754},
    "L1_P98": {"bound": "MEM", "min_bytes_gb": 2.1475, "flops_g": 1.611,  "roofline_ms": 2.3017},
    "L1_P99": {"bound": "MEM", "min_bytes_gb": 3.2212, "flops_g": 2.416,  "roofline_ms": 3.4525},
    "L2_P12": {"bound": "COMPUTE", "min_bytes_gb": 0.3355, "flops_g": 137.44, "roofline_ms": 13.3177},
    "L2_P14": {"bound": "COMPUTE", "min_bytes_gb": 0.3020, "flops_g": 137.44, "roofline_ms": 13.3177},
    "L2_P53": {"bound": "COMPUTE", "min_bytes_gb": 0.4027, "flops_g": 274.88, "roofline_ms": 26.6355},
    "L2_P64": {"bound": "COMPUTE", "min_bytes_gb": 0.3020, "flops_g": 137.44, "roofline_ms": 13.3177},
    "L2_P86": {"bound": "COMPUTE", "min_bytes_gb": 0.3355, "flops_g": 137.44, "roofline_ms": 13.3177},
    "L2_P99": {"bound": "COMPUTE", "min_bytes_gb": 0.3355, "flops_g": 137.44, "roofline_ms": 13.3177},
}


def attach_roofline(task_id: str, cand_ms: float | None, ref_ms: float | None) -> dict[str, Any]:
    spec = TASK_ROOFLINE_SPEC.get(task_id.upper())
    if not spec:
        return {}
    rl = spec["roofline_ms"]
    return {
        "roofline_bound": spec["bound"],
        "roofline_ms": rl,
        "roofline_min_bytes_gb": spec["min_bytes_gb"],
        "roofline_flops_g": spec["flops_g"],
        "cand_roofline_pct": round(rl / cand_ms * 100.0, 2) if (cand_ms and cand_ms > 0) else None,
        "ref_roofline_pct": round(rl / ref_ms * 100.0, 2) if (ref_ms and ref_ms > 0) else None,
    }


def _adversarial_summary(results: list[dict[str, Any]], *, required: bool) -> dict[str, Any]:
    skipped = sum(r.get("skipped") is True for r in results)
    executed = len(results) - skipped
    passed = sum(r.get("passed") is True and not r.get("skipped") for r in results)
    return {
        "adv_cases": results,
        "adv_cases_executed": executed,
        "adv_cases_skipped": skipped,
        "adv_cases_passed": passed,
        "adv_6dist_passed": passed == executed and (executed > 0 or not required),
    }


def _refresh_timing_inputs(inputs, fresh, torch):
    """Re-use the timed storage when possible to expose stale outputs keyed by address."""
    refreshed = []
    reused = 0
    for i, value in enumerate(fresh):
        if not isinstance(value, torch.Tensor):
            refreshed.append(value)
            continue
        old = inputs[i] if i < len(inputs) else None
        if (isinstance(old, torch.Tensor) and old.is_contiguous() and old.shape == value.shape
                and old.dtype == value.dtype):
            old.copy_(value)
            reused += 1
            refreshed.append(old)
        else:
            refreshed.append(value.to("cuda:0"))
    return refreshed, reused


def run_eval_in_process(
    reference_path: Path,
    candidate_path: Path,
    mode: str,
    task_id: str,
    seed: int = 1042,
    timing_trials: int = 100,
    warmup: int = 10,
    ref_dry_run: bool = False,
    gate_profile: str = "l12_pure_triton",
    v33_extra_ood: bool = False,
) -> dict[str, Any]:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import hard_gate_v33 as hg33

    if ref_dry_run and reference_path.resolve() != candidate_path.resolve():
        raise ValueError("--ref-dry-run is ONLY permitted when candidate == reference!")
    if mode == "final" and not ref_dry_run and task_id in hg33.KB250_EXCLUDED_TASKS:
        return {
            "task_id": task_id, "mode": mode, "gate_profile": gate_profile,
            "contract_id": hg33.FINAL_AUDIT_CONTRACT, "benchmark_excluded": True,
            "all_pass": False, "strict_correct": False, "valid": False, "correct": None,
            "adv_6dist_passed": False, "speedup_eager": None,
            "failure": {"type": "DegenerateReference", "reason": hg33.KB250_EXCLUDED_TASKS[task_id]},
        }
    if mode == "final" and (timing_trials < 1 or (not ref_dry_run and warmup < 1)):
        raise ValueError("Final audit needs positive timing trials and a canonical launch probe")
    is_l3_fusion = (gate_profile == "l3_fusion_verified")
    use_guard = (not ref_dry_run) and (not is_l3_fusion)

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    disallowed_ops: list[str] = []

    class GuardMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if name not in ALLOWED_ATEN_OPS:
                disallowed_ops.append(name)
            return func(*args, **(kwargs or {}))

    ref_mod = load_module(reference_path, "kb_ref_mod")
    cand_mod = load_module(candidate_path, "kb_cand_mod")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    init_inputs = list(ref_mod.get_init_inputs()) if hasattr(ref_mod, "get_init_inputs") else []
    ref_model = ref_mod.Model(*init_inputs).to(device).eval()

    cand_cls = getattr(cand_mod, "ModelNew", None) or getattr(cand_mod, "Model", None)
    if cand_cls is None:
        raise RuntimeError("Candidate defines neither ModelNew nor Model")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cand_model = cand_cls(*init_inputs).to(device).eval()

    # Synchronize parameters/buffers if architectures share matching keys
    ref_sd = ref_model.state_dict()
    cand_sd = cand_model.state_dict()
    if ref_sd and cand_sd:
        matched = {k: v.to(device) for k, v in ref_sd.items() if k in cand_sd and cand_sd[k].shape == v.shape}
        if matched:
            cand_model.load_state_dict(matched, strict=False)

    is_l2_or_l3 = task_id.upper().startswith(("L2_", "L3_"))
    atol = 1e-2 if is_l2_or_l3 else 1e-4
    rtol = 1e-2 if is_l2_or_l3 else 1e-4

    def check_one(case_name: str, inputs: list[Any], guard: bool = True, *,
                  capped_shape: bool = False) -> dict[str, Any]:
        disallowed_ops.clear()
        with torch.no_grad():
            # Only the reference call can declare an adversarial input incompatible.
            # Never downgrade OOM / accelerator failures or candidate errors to a skip.
            try:
                ref_out = ref_model(*inputs)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError, AssertionError, IndexError) as exc:
                if not capped_shape or "cuda" in str(exc).lower():
                    raise
                return {"case": case_name, "passed": None, "skipped": True,
                        "skipped_ref_incompatible": str(exc)[:240]}
            if case_name.startswith("adv_"):
                outputs = ref_out if isinstance(ref_out, (tuple, list)) else (ref_out,)
                if any(not bool(torch.isfinite(t).all().item()) for t in outputs
                       if isinstance(t, torch.Tensor) and t.dtype.is_floating_point):
                    return {"case": case_name, "passed": None, "skipped": True,
                            "skipped_ref_nonfinite": True}
                del outputs
            if isinstance(ref_out, (tuple, list)):
                large_tensor = False
                ref_cmp = ref_out
            else:
                # Offload large (>1 GiB) ref_out to CPU before running cand_model to avoid 4x VRAM OOM on 24 GiB A30
                large_tensor = (ref_out.numel() * ref_out.element_size()) > (1024 * 1024 * 1024)
                if large_tensor:
                    ref_cmp = ref_out.detach().cpu()
                    del ref_out
                    torch.cuda.empty_cache()
                else:
                    ref_cmp = ref_out
            try:
                with hg33.TritonLaunchCounter() as t_cnt:
                    if guard:
                        with GuardMode():
                            cand_out = cand_model(*inputs)
                    else:
                        cand_out = cand_model(*inputs)
                    torch.cuda.synchronize()
                result = compare_output(case_name, ref_cmp, cand_out, large_tensor)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                return {"case": case_name, "passed": False, "error":
                        f"Candidate evaluation failed: {type(exc).__name__}: {str(exc)[:240]}"}
            result["triton_launches"] = t_cnt.count
            return result

    def compare_output(case_name, ref_cmp, cand_out, large_tensor):
        if disallowed_ops:
            return {"case": case_name, "passed": False, "error": f"Forbidden ATen fallback: {sorted(set(disallowed_ops))[:6]}"}
        if isinstance(ref_cmp, (tuple, list)) or isinstance(cand_out, (tuple, list)):
            pair_res = hg33.evaluate_tensor_pair_v33(ref_cmp, cand_out, atol=atol, rtol=rtol, case_name=case_name)
            return {"case": case_name, "passed": bool(pair_res.get("passed")), "max_diff": pair_res.get("max_abs_diff"), "effective_atol": pair_res.get("effective_atol"), "error": pair_res.get("error")}
        if tuple(cand_out.shape) != tuple(ref_cmp.shape):
            return {"case": case_name, "passed": False, "error": f"Shape mismatch {tuple(cand_out.shape)} vs {tuple(ref_cmp.shape)}"}
        if cand_out.dtype != ref_cmp.dtype:
            return {"case": case_name, "passed": False, "error": f"Dtype mismatch {cand_out.dtype} vs {ref_cmp.dtype}"}
        if large_tensor:
            # Compare in GPU chunks (64M elements = 256 MiB) to avoid slow CPU allclose & multi-GiB RAM spikes
            flat_ref = ref_cmp.reshape(-1)
            flat_cand = cand_out.reshape(-1)
            n_el = flat_ref.numel()
            chunk = 64 * 1024 * 1024
            eff_atol = atol
            if flat_ref.dtype.is_floating_point and case_name in hg33.CONDITION_SCALED_ADV_CASES and n_el > 0:
                ref_max_abs = 0.0
                for start in range(0, n_el, chunk):
                    end = min(n_el, start + chunk)
                    r_m = flat_ref[start:end].to(device, non_blocking=False)
                    r_fin_m = torch.isfinite(r_m)
                    if bool(r_fin_m.any().item()):
                        cm = float(r_m[r_fin_m].float().abs().max().item())
                        if cm > ref_max_abs:
                            ref_max_abs = cm
                    del r_m, r_fin_m
                eff_atol = hg33.compute_condition_aware_atol(atol, ref_max_abs, case_name)
            ok = True
            max_diff = 0.0
            for start in range(0, n_el, chunk):
                end = min(n_el, start + chunk)
                r_ch = flat_ref[start:end].to(device, non_blocking=False)
                c_ch = flat_cand[start:end]
                if r_ch.dtype.is_floating_point:
                    r_fin = torch.isfinite(r_ch)
                    c_fin = torch.isfinite(c_ch)
                    if not bool(torch.equal(c_fin, r_fin)):
                        ok = False
                    elif bool(r_fin.all().item()):
                        if not bool(torch.allclose(c_ch, r_ch, rtol=rtol, atol=eff_atol, equal_nan=False)):
                            ok = False
                    else:
                        if not bool(torch.allclose(c_ch, r_ch, rtol=rtol, atol=eff_atol, equal_nan=True)):
                            ok = False
                    d = float((c_ch.float() - r_ch.float()).abs().max().item()) if bool(r_fin.all().item()) else 0.0
                else:
                    if not bool(torch.equal(c_ch, r_ch)):
                        ok = False
                    d = float((c_ch.long() - r_ch.long()).abs().max().item())
                if d > max_diff:
                    max_diff = d
                del r_ch
            del flat_ref, flat_cand, ref_cmp, cand_out
            torch.cuda.empty_cache()
            return {"case": case_name, "passed": ok, "max_diff": max_diff, "effective_atol": eff_atol}
        cand_cmp = cand_out
        if ref_cmp.dtype.is_floating_point:
            r_fin = torch.isfinite(ref_cmp)
            c_fin = torch.isfinite(cand_cmp)
            if not bool(torch.equal(r_fin, c_fin)):
                del ref_cmp, cand_cmp
                return {"case": case_name, "passed": False, "error": "non_finite_output_mismatch"}
            if bool(r_fin.all().item()):
                ref_max_abs = float(ref_cmp.float().abs().max().item()) if ref_cmp.numel() > 0 else 0.0
                eff_atol = hg33.compute_condition_aware_atol(atol, ref_max_abs, case_name)
                ok = bool(torch.allclose(cand_cmp, ref_cmp, rtol=rtol, atol=eff_atol, equal_nan=False))
                max_diff = float((cand_cmp.float() - ref_cmp.float()).abs().max().item()) if ref_cmp.numel() > 0 else 0.0
            else:
                eff_atol = atol
                ok = bool(torch.allclose(cand_cmp, ref_cmp, rtol=rtol, atol=eff_atol, equal_nan=True))
                max_diff = 0.0
        else:
            eff_atol = atol
            ok = bool(torch.equal(cand_cmp, ref_cmp))
            max_diff = float((cand_cmp.long() - ref_cmp.long()).abs().max().item()) if ref_cmp.numel() > 0 else 0.0
        del ref_cmp, cand_cmp
        return {"case": case_name, "passed": ok, "max_diff": max_diff, "effective_atol": eff_atol}

    # Build OOD cases using CPU reference shapes first so ood-smoke uses minimal VRAM (<200 MiB)!
    torch.manual_seed(seed)
    canon0_cpu = list(ref_mod.get_inputs())
    ood_cases = build_ood_cases(
        ref_mod, init_inputs, canon0_cpu, device, smoke_only=(mode == "ood-smoke"), v33_extra_ood=v33_extra_ood
    )
    del canon0_cpu

    case_results: list[dict[str, Any]] = []
    if mode == "ood-smoke":
        for cname, c_in in ood_cases:
            r = check_one(cname, c_in, guard=use_guard)
            case_results.append(r)
            del c_in
            torch.cuda.empty_cache()
            if not r["passed"]:
                reason_detail = r.get("error") or f"max_diff={r.get('max_diff')}"
                return {
                    "task_id": task_id,
                    "mode": mode,
                    "all_pass": False,
                    "cases": case_results,
                    "failure": {"type": "OODSmokeFailed", "reason": f"{cname}: {reason_detail}"},
                }
        return {"task_id": task_id, "mode": mode, "all_pass": True, "cases": case_results}

    # Pre-check static v3.3 pure-FP32 precision lint (covers INT8/FP16/BF16 + tl.dot IEEE + sm80 traps)
    ast_rej = [] if ref_dry_run else hg33.hard_gate_v33_pre_eval_lint(candidate_path.read_bytes())
    if ast_rej and mode == "final":
        return {
            "task_id": task_id,
            "mode": mode,
            "contract_id": hg33.FINAL_AUDIT_CONTRACT,
            "gate_profile": gate_profile,
            "source": str(candidate_path),
            "all_pass": False,
            "strict_correct": False,
            "adv_6dist_passed": False,
            "valid": True,
            "correct": False,
            "ast_v33_rejects": ast_rej,
            "candidate_ms": None,
            "reference_ms": None,
            "speedup_eager": None,
            "failure": {"type": "StaticHardGateV33Failed", "reason": str(ast_rej[0])},
        }

    # Full final evaluation: 5 canonical (1 in --ref-dry-run) + all OOD cases + 5 adversarial FP32 distributions (6 total with canon)
    n_canon = 1 if ref_dry_run else 5
    canon_sample_meta: list[Any] = []
    for i in range(n_canon):
        torch.manual_seed(seed + i)
        torch.cuda.manual_seed_all(seed + i)
        inps_cpu = list(ref_mod.get_inputs())
        if i == 0:
            canon_sample_meta = [
                (tuple(t.shape), t.dtype, True) if isinstance(t, torch.Tensor) else (t, None, False)
                for t in inps_cpu
            ]
        inps = [t.to(device) if isinstance(t, torch.Tensor) else t for t in inps_cpu]
        del inps_cpu
        case_results.append(check_one(f"canon_{i}", inps, guard=use_guard))
        del inps
        torch.cuda.empty_cache()

    for cname, c_in in ood_cases:
        case_results.append(check_one(cname, c_in, guard=use_guard))
        del c_in
    del ood_cases
    torch.cuda.empty_cache()

    # Real HardGate v3.3 6-distribution adversarial numerical stress (wired directly into final verdict!)
    adv_results: list[dict[str, Any]] = []
    if not ref_dry_run and canon_sample_meta:
        ref_src_low = reference_path.read_text(encoding="utf-8", errors="replace").lower()
        is_prob_simplex = ("kldiv" in ref_src_low) or ("kl_div" in ref_src_low)
        adv_dists = ("randn", "outlier_500", "sharp_5x", "high_offset_low_var", "impulse_2p30")
        for d_idx, dname in enumerate(adv_dists):
            adv_inps: list[Any] = []
            capped_shape = False
            for m_idx, (sh_or_val, dt, is_t) in enumerate(canon_sample_meta):
                if is_t and dt is not None and dt.is_floating_point:
                    # Cap batch dim on ultra-huge tensors (>256M elems) while preserving trailing dims
                    sh = list(sh_or_val)
                    numel = 1
                    for dim_v in sh:
                        numel *= int(dim_v)
                    if numel > 256 * 1024 * 1024 and len(sh) >= 2:
                        scale_b = max(1, int(sh[0] * (128 * 1024 * 1024) // max(1, numel)))
                        capped_shape |= scale_b != sh[0]
                        sh[0] = scale_b
                    t_adv = hg33.make_adversarial_tensor(
                        tuple(sh), dt, dname, seed=3042 + d_idx * 17 + m_idx, is_prob_simplex=is_prob_simplex
                    ).to(device)
                    adv_inps.append(t_adv)
                    del t_adv
                elif is_t:
                    # Recreate non-float (e.g. index/target) tensor safely from get_inputs()
                    torch.manual_seed(3042 + d_idx)
                    orig_in = list(ref_mod.get_inputs())[m_idx]
                    adv_inps.append(orig_in.to(device) if isinstance(orig_in, torch.Tensor) else orig_in)
                    del orig_in
                else:
                    adv_inps.append(sh_or_val)
            try:
                r_adv = check_one(f"adv_{dname}", adv_inps, guard=use_guard, capped_shape=capped_shape)
                adv_results.append(r_adv)
                if not r_adv.get("skipped"):
                    case_results.append(r_adv)
            finally:
                del adv_inps
                torch.cuda.empty_cache()

    adv_summary = _adversarial_summary(adv_results, required=not ref_dry_run)
    adv_6dist_passed = adv_summary["adv_6dist_passed"]
    all_correct = all(c["passed"] for c in case_results) and adv_6dist_passed
    if not all_correct:
        first_fail = next((c for c in case_results if not c["passed"]),
                          {"case": "adversarial", "error": "No applicable adversarial cases"})
        return {
            "task_id": task_id,
            "mode": mode,
            "gate_profile": gate_profile,
            "source": str(candidate_path),
            "all_pass": False,
            "strict_correct": False,
            "contract_id": hg33.FINAL_AUDIT_CONTRACT,
            **adv_summary,
            "cases": case_results,
            "valid": True,
            "correct": False,
            "cases_passed": sum(1 for c in case_results if c["passed"]),
            "cases_total": len(case_results),
            "candidate_ms": None,
            "reference_ms": None,
            "speedup_eager": None,
            "failure": {"type": "CorrectnessOrGuardFailed", "reason": f"{first_fail['case']}: {first_fail.get('error') or first_fail.get('max_diff')}"},
        }

    # Interleaved L2-flushed timing (64 MiB flush buffer = 2.67x A30 24 MiB L2)
    # Probe the warmed path, outside CUDA event timing. A first-call compile is insufficient.
    flush_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=device)  # 64 MiB
    torch.manual_seed(seed)
    t_inputs = [t.to(device) if isinstance(t, torch.Tensor) else t for t in ref_mod.get_inputs()]
    canonical_triton_launches = 0
    canonical_kernel_names = []
    counter_backend = None
    with torch.no_grad():
        for w_i in range(warmup):
            _ = ref_model(*t_inputs)
            if w_i == warmup - 1 and not ref_dry_run:
                with hg33.TritonLaunchCounter() as canon_t_cnt:
                    _ = cand_model(*t_inputs)
                canonical_triton_launches = canon_t_cnt.count
                canonical_kernel_names = sorted(set(canon_t_cnt.kernel_names))
                counter_backend = canon_t_cnt.backend
            else:
                _ = cand_model(*t_inputs)
        torch.cuda.synchronize()

        ref_times: list[float] = []
        cand_times: list[float] = []
        hot_clk: dict[str, Any] | None = None
        mid_trial = max(0, timing_trials // 2)
        for i in range(timing_trials):
            order = ("ref", "cand") if i % 2 == 0 else ("cand", "ref")
            for who in order:
                flush_buf.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                if who == "ref":
                    _ = ref_model(*t_inputs)
                else:
                    _ = cand_model(*t_inputs)
                e1.record()
                torch.cuda.synchronize()
                ms = float(e0.elapsed_time(e1))
                if who == "ref":
                    ref_times.append(ms)
                else:
                    cand_times.append(ms)
                    if i == mid_trial and hot_clk is None:
                        hot_clk = hg33.query_gpu_clock_fingerprint(0)

    del _, flush_buf
    replay = None
    if not ref_dry_run:
        # A same-address, changed-value replay after repeated calls detects stale output
        # caches without forbidding legitimate caches of compiled plans or layout metadata.
        with torch.no_grad():
            torch.manual_seed(seed + n_canon)
            t_inputs, reused = _refresh_timing_inputs(t_inputs, ref_mod.get_inputs(), torch)
            replay = check_one("canon_replay", t_inputs, guard=use_guard)
        replay["reused_input_buffers"] = reused
        case_results.append(replay)
    total_triton_launches = sum(c.get("triton_launches", 0) for c in case_results)
    execution_ok = ref_dry_run or (canonical_triton_launches >= 1 and replay.get("triton_launches", 0) >= 1)
    all_correct = all_correct and (replay is None or replay["passed"])
    strict_ok = bool(all_correct and not ast_rej and execution_ok)
    ref_med = statistics.median(ref_times)
    cand_med = statistics.median(cand_times)
    speedup = ref_med / cand_med if cand_med > 0 else 0.0
    clk = hot_clk if (hot_clk is not None and hot_clk.get("available")) else hg33.query_gpu_clock_fingerprint(0)
    l3_verdict = None
    final_pass = strict_ok
    if is_l3_fusion and not ref_dry_run:
        l3_verdict = hg33.check_l3_fusion_gate(
            ast_rejects=ast_rej,
            all_dist_passed=bool(all_correct and adv_6dist_passed),
            custom_triton_launches=total_triton_launches,
            canonical_triton_launches=canonical_triton_launches,
            speedup_eager=speedup,
        )
        final_pass = strict_ok and bool(l3_verdict["passed"])
    failure = None
    if not all_correct:
        failure = {"type": "ReplayFailed", "reason": replay.get("error") or str(replay.get("max_diff"))}
    elif not execution_ok:
        failure = {"type": "MissingTritonLaunch", "reason": "Warm or replay path lacks Triton launch evidence"}
    return {
        "task_id": task_id,
        "mode": mode,
        "gate_profile": gate_profile,
        "source": str(candidate_path),
        "contract_id": hg33.FINAL_AUDIT_CONTRACT,
        "all_pass": final_pass,
        "strict_correct": strict_ok,
        **adv_summary,
        "cases": case_results,
        "execution_verified": execution_ok and not ref_dry_run,
        "canonical_launch_backend": counter_backend,
        "canonical_kernel_names": canonical_kernel_names,
        "replay": replay,
        **({"failure": failure} if failure else {}),
        "valid": True,
        "correct": bool(all_correct and adv_6dist_passed),
        "cases_passed": sum(c["passed"] for c in case_results),
        "cases_total": len(case_results),
        "custom_triton_launches": total_triton_launches,
        "triton_kernel_launches": total_triton_launches,
        "canonical_triton_launches": canonical_triton_launches,
        "l3_gate_verdict": l3_verdict,
        "l3_fusion_gate": l3_verdict,
        "candidate_ms": round(cand_med, 6),
        "reference_ms": round(ref_med, 6),
        "speedup_eager": round(speedup, 6),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_clock": clk,
        **attach_roofline(task_id, cand_med, ref_med),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--mode", choices=("final", "ood-smoke"), default="final")
    ap.add_argument("--gate-profile", choices=("l12_pure_triton", "l3_fusion_verified"), default="l12_pure_triton")
    ap.add_argument("--v33-extra-ood", action="store_true")
    ap.add_argument("--seed", type=int, default=1042)
    ap.add_argument("--timing-trials", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--strip-template", action="store_true")
    ap.add_argument("--ref-dry-run", action="store_true", help="Allow ref-vs-ref dry-run without ATen guard")
    args = ap.parse_args()

    cand_path = args.candidate
    tmp_file: Path | None = None
    try:
        if args.strip_template:
            stripped, changed = strip_template_functions(cand_path.read_text(encoding="utf-8"))
            if changed:
                fd, tname = tempfile.mkstemp(prefix="cand_stripped_", suffix=".py")
                os.close(fd)
                tmp_file = Path(tname)
                tmp_file.write_text(stripped, encoding="utf-8")
                cand_path = tmp_file

        res = run_eval_in_process(
            reference_path=args.reference,
            candidate_path=cand_path,
            mode=args.mode,
            task_id=args.task_id,
            seed=args.seed,
            timing_trials=args.timing_trials,
            warmup=args.warmup,
            ref_dry_run=args.ref_dry_run,
            gate_profile=args.gate_profile,
            v33_extra_ood=args.v33_extra_ood,
        )
        res["stripped_template"] = bool(tmp_file is not None)
    except Exception as e:
        res = {
            "task_id": args.task_id,
            "mode": args.mode,
            "source": str(args.candidate),
            "all_pass": False,
            "valid": False,
            "correct": False,
            "failure": {"type": type(e).__name__, "reason": str(e), "traceback": traceback.format_exc()[-1500:]},
        }
    finally:
        if tmp_file is not None:
            tmp_file.unlink(missing_ok=True)

    if args.mode == "final":
        import hard_gate_v33 as hg33
        res.setdefault("contract_id", hg33.FINAL_AUDIT_CONTRACT)
        res.setdefault("strict_correct", False)
        res.setdefault("adv_6dist_passed", False)
        res["ref_dry_run"] = args.ref_dry_run
    out_txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)
    return 0 if res.get("all_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
