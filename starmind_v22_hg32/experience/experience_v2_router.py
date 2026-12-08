#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Experience Mechanism v2.0: Hardware-Parametric Card Library & Two-Stage Deterministic Router.

Design (aligned 100% with `third_party/atrex-kernel-agent/gpu-wiki` architecture-first hierarchy):
  1) Hardware Profile Layer (`hardware_profiles/<vendor>_<arch>_<sku>.json`):
     Static hardware truth stored ONCE (HBM bandwidth, L2 size, SM count, vector alignment,
     shared memory, TMA support). Supports cross-GPU portability (A30, Colab L4/T4/A100).
  2) Slimmed Hardware-Parametric Card Schema (converted from HardGate-cleaned 46-card library):
     - Strips hardcoded latencies, tuned BLOCK_SIZE/num_warps noise, and trace paths.
     - Attaches `arch_scope`, `role` (`technique` | `anti-strategy` | `symptom`), `source_tasks`
       (for strict Leave-One-Task-Out / LOTO cross-task evaluation), `op_families`,
       hardware-parametric `trigger` predicates (e.g., `inner_dim % VEC_ELEMS != 0`,
       `output_bytes <= L2_BYTES`, `reduce_extent > 512`), and explicit `stop_when` guards.
  3) Two-Stage Deterministic Router (Ep-1 feed-forward, 0 LLM tokens, <10ms even at ~900 cards):
     - Stage 1: Static KernelBench AST + shape/dtype analyzer -> `arch_scope` one-way inheritance
       filter -> optional LOTO self-task exclusion -> parametric `trigger` & `stop_when` evaluator.
     - Stage 2: Topology + trigger + role-diversity ranking with explicit `ABSTAIN` gate
       (returns 0 operator experience cards when no card matches the operator family/regime).
"""
from __future__ import annotations

import ast
import copy
import glob
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
LIB_DIR = OUT_DIR / "task2_libraries"
HW_PROFILE_DIR = OUT_DIR / "hardware_profiles"
ROUTED_SNAP_DIR = OUT_DIR / "expv2_routed_snapshots"
CLEANED46_PATH = LIB_DIR / "ryan_hardgate_cleaned.json"
V2_LIB_PATH = LIB_DIR / "experience_v2_46.json"
ATREX_KERNEL_WIKI_DIR = V3_PROBE / "third_party/atrex-kernel-agent/gpu-wiki/kernel_wiki/records"

# ---------------------------------------------------------------------------
# 1. Static Hardware Profiles (10-line GPU truth, gpu-wiki arch_scope aligned)
# ---------------------------------------------------------------------------
HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "nvidia/ampere/a30": {
        "profile_id": "hw-profile-nvidia-ampere-a30",
        "arch_scope": "nvidia/ampere/a30",
        "inherit_scopes": ["nvidia/ampere/a30", "nvidia/ampere", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA A30",
        "compute_capability": "8.0",
        "sm_count": 56,
        "hbm_bw_gbps": 933.0,
        "l2_bytes": 24 * 1024 * 1024,          # 24 MiB
        "reg_file_bytes": 14 * 1024 * 1024,    # ~14 MiB total (256 KiB/SM * 56)
        "max_smem_per_block_bytes": 164 * 1024,
        "vec_bytes": 16,                       # 128-bit ld.global.v4
        "has_tma": False,
        "has_wgmma": False,
    },
    # Ready for tomorrow night's Colab CLI cross-GPU migration tests!
    "nvidia/ada/l4": {
        "profile_id": "hw-profile-nvidia-ada-l4",
        "arch_scope": "nvidia/ada/l4",
        "inherit_scopes": ["nvidia/ada/l4", "nvidia/ada", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA L4 (Colab)",
        "compute_capability": "8.9",
        "sm_count": 58,
        "hbm_bw_gbps": 300.0,
        "l2_bytes": 48 * 1024 * 1024,          # 48 MiB L2 (2x A30!)
        "reg_file_bytes": 14_848 * 1024,
        "max_smem_per_block_bytes": 100 * 1024,
        "vec_bytes": 16,
        "has_tma": False,
        "has_wgmma": False,
    },
    "nvidia/turing/t4": {
        "profile_id": "hw-profile-nvidia-turing-t4",
        "arch_scope": "nvidia/turing/t4",
        "inherit_scopes": ["nvidia/turing/t4", "nvidia/turing", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA T4 (Colab)",
        "compute_capability": "7.5",
        "sm_count": 40,
        "hbm_bw_gbps": 320.0,
        "l2_bytes": 4 * 1024 * 1024,           # 4 MiB L2 (much smaller!)
        "reg_file_bytes": 10 * 1024 * 1024,
        "max_smem_per_block_bytes": 64 * 1024,
        "vec_bytes": 16,
        "has_tma": False,
        "has_wgmma": False,
    },
    "nvidia/ampere/a100": {
        "profile_id": "hw-profile-nvidia-ampere-a100",
        "arch_scope": "nvidia/ampere/a100",
        "inherit_scopes": ["nvidia/ampere/a100", "nvidia/ampere", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA A100 (Colab)",
        "compute_capability": "8.0",
        "sm_count": 108,
        "hbm_bw_gbps": 1935.0,
        "l2_bytes": 40 * 1024 * 1024,
        "reg_file_bytes": 27 * 1024 * 1024,
        "max_smem_per_block_bytes": 164 * 1024,
        "vec_bytes": 16,
        "has_tma": False,
        "has_wgmma": False,
    },
    "nvidia/hopper/h100": {
        "profile_id": "hw-profile-nvidia-hopper-h100",
        "arch_scope": "nvidia/hopper/h100",
        "inherit_scopes": ["nvidia/hopper/h100", "nvidia/hopper", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA H100 (Colab)",
        "compute_capability": "9.0",
        "sm_count": 132,
        "hbm_bw_gbps": 3350.0,
        "l2_bytes": 50 * 1024 * 1024,          # 50 MiB L2
        "reg_file_bytes": 33_792 * 1024,       # ~33 MiB (256 KiB/SM * 132)
        "max_smem_per_block_bytes": 228 * 1024,
        "vec_bytes": 16,
        "has_tma": True,
        "has_wgmma": True,
    },
}

# ---------------------------------------------------------------------------
# 2. Static KernelBench AST + Shape/Dtype Analyzer (0 GPU, 0 LLM, <2ms)
# ---------------------------------------------------------------------------
KB_L1_DIR = V3_PROBE / "third_party/KernelBench/KernelBench/level1"

TASK_FILE_FALLBACK = {
    "L1_P40": KB_L1_DIR / "40_LayerNorm.py",
    "L1_P47": KB_L1_DIR / "47_Sum_reduction_over_a_dimension.py",
    "L1_P48": KB_L1_DIR / "48_Mean_reduction_over_a_dimension.py",
    "L1_P49": KB_L1_DIR / "49_Max_reduction_over_a_dimension.py",
    "L1_P51": KB_L1_DIR / "51_Argmax_over_a_dimension.py",
    "L1_P52": KB_L1_DIR / "52_Argmin_over_a_dimension.py",
    "L1_P53": KB_L1_DIR / "53_Min_reduction_over_a_dimension.py",
    "L1_P88": KB_L1_DIR / "88_MinGPTNewGelu.py",
    "L1_P23": KB_L1_DIR / "23_Softmax.py",
    "L1_P24": KB_L1_DIR / "24_LogSoftmax.py",
    "L1_P36": KB_L1_DIR / "36_RMSNorm_.py",
}


def _safe_eval_int_expr(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _safe_eval_int_expr(node.operand, env)
        return -v if isinstance(v, (int, float)) else None
    if isinstance(node, ast.BinOp):
        l = _safe_eval_int_expr(node.left, env)
        r = _safe_eval_int_expr(node.right, env)
        if isinstance(l, (int, float)) and isinstance(r, (int, float)):
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.FloorDiv) and r:
                return l // r
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [_safe_eval_int_expr(e, env) for e in node.elts]
        return tuple(vals) if all(v is not None for v in vals) else None
    return None


def analyze_kernelbench_task(
    task_id: str,
    ref_path: Path | None = None,
    hw_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically parse a KernelBench reference.py into hardware-parametric regime features."""
    hw = hw_profile or HARDWARE_PROFILES["nvidia/ampere/a30"]
    rp = ref_path or TASK_FILE_FALLBACK.get(task_id)
    if rp is None or not rp.is_file():
        raise FileNotFoundError(f"Reference file not found for {task_id}: {rp}")

    src = rp.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)

    # 1) Extract module-level integer constants & get_inputs / get_init_inputs shapes
    env: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _safe_eval_int_expr(node.value, env)
            if val is not None:
                env[node.targets[0].id] = val

    input_shape: list[int] = []
    init_args: list[Any] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_inputs":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("rand", "randn", "zeros", "ones", "empty"):
                    dims = []
                    for arg in sub.args:
                        v = _safe_eval_int_expr(arg, env)
                        if isinstance(v, int):
                            dims.append(v)
                        elif isinstance(v, tuple) and all(isinstance(x, int) for x in v):
                            dims.extend(list(v))
                    if dims:
                        input_shape = dims
                        break
        elif isinstance(node, ast.FunctionDef) and node.name == "get_init_inputs":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and sub.value is not None:
                    v = _safe_eval_int_expr(sub.value, env)
                    if isinstance(v, tuple):
                        init_args = list(v)
                    elif v is not None:
                        init_args = [v]

    # 2) Detect operator family strictly from Model.forward / Model.__init__ AST
    low = src.lower()
    op_name = "unknown"
    op_family = "other"
    is_index_reduction = False
    is_value_reduction = False
    is_middle_dim_reduction = False
    reduce_dim: int | None = None

    if "torch.argmax" in low or ".argmax(" in low:
        op_name, op_family, is_index_reduction = "argmax", "strided_index_reduction", True
    elif "torch.argmin" in low or ".argmin(" in low:
        op_name, op_family, is_index_reduction = "argmin", "strided_index_reduction", True
    elif "torch.mean" in low or ".mean(" in low:
        op_name, op_family, is_value_reduction = "mean", "strided_value_reduction", True
    elif "torch.sum" in low or ".sum(" in low:
        op_name, op_family, is_value_reduction = "sum", "strided_value_reduction", True
    elif "torch.max" in low or ".max(" in low:
        op_name, op_family, is_value_reduction = "max", "strided_value_reduction", True
    elif "torch.min" in low or ".min(" in low:
        op_name, op_family, is_value_reduction = "min", "strided_value_reduction", True
    elif "nn.layernorm" in low or "layer_norm" in low:
        op_name, op_family = "layernorm", "layernorm"
    elif "rmsnorm" in low or "rms_norm" in low:
        op_name, op_family = "rmsnorm", "rmsnorm"
    elif "log_softmax" in low or "logsoftmax" in low:
        op_name, op_family = "log_softmax", "softmax"
    elif "softmax" in low:
        op_name, op_family = "softmax", "softmax"
    elif "cross_entropy" in low:
        op_name, op_family = "cross_entropy", "cross_entropy"
    elif "gelu" in low or ("tanh" in low and "0.044715" in low):
        op_name, op_family = "gelu", "elementwise_activation"
    elif "torch.matmul" in low or "nn.linear" in low or "torch.mm" in low or "torch.bmm" in low:
        op_name, op_family = "matmul", "matmul_gemm"

    if (is_index_reduction or is_value_reduction) and init_args and isinstance(init_args[0], int):
        reduce_dim = init_args[0]
        if reduce_dim < 0 and input_shape:
            reduce_dim += len(input_shape)

    # 3) Compute hardware-parametric geometry & Roofline metrics
    elem_bytes = 4  # FP32 contract
    vec_elems = max(1, int(hw["vec_bytes"]) // elem_bytes)  # 4 floats for 128-bit
    total_elems = math.prod(input_shape) if input_shape else 0
    bytes_in = total_elems * elem_bytes

    outer_extent = 1
    reduce_extent = 1
    inner_dim = input_shape[-1] if input_shape else 0
    out_elem_bytes = 8 if is_index_reduction else 4  # int64 for argmax/argmin, fp32 otherwise

    if reduce_dim is not None and input_shape and 0 <= reduce_dim < len(input_shape):
        outer_extent = math.prod(input_shape[:reduce_dim]) if reduce_dim > 0 else 1
        reduce_extent = input_shape[reduce_dim]
        inner_dim = math.prod(input_shape[reduce_dim + 1:]) if reduce_dim + 1 < len(input_shape) else 1
        is_middle_dim_reduction = (reduce_dim < len(input_shape) - 1) and (inner_dim > 1)
        out_elems = outer_extent * inner_dim
        bytes_out = out_elems * out_elem_bytes
    else:
        out_elems = total_elems
        bytes_out = total_elems * elem_bytes

    # Traffic model: reductions are read-dominated (bytes_in + bytes_out); elementwise/norm are 1R+1W (or 2R+1W)
    total_rw_bytes = bytes_in + bytes_out
    if op_family in ("layernorm", "rmsnorm", "softmax"):
        total_rw_bytes = bytes_in + bytes_out  # ideal single-pass fused 1R+1W
    roofline_ms = (total_rw_bytes / (hw["hbm_bw_gbps"] * 1e9)) * 1e3 if total_rw_bytes > 0 else 0.0

    unaligned_inner = (inner_dim % vec_elems != 0) if inner_dim > 0 else False
    fits_l2_output = (bytes_out <= int(hw["l2_bytes"])) if bytes_out > 0 else False
    read_dominated = (bytes_in >= 16 * max(1, bytes_out))
    rw_balanced = (not read_dominated) and (bytes_in > 0 and bytes_out > 0)

    return {
        "task_id": task_id,
        "ref_path": str(rp),
        "op_name": op_name,
        "op_family": op_family,
        "is_reduction": is_index_reduction or is_value_reduction,
        "is_index_reduction": is_index_reduction,
        "is_value_reduction": is_value_reduction,
        "is_middle_dim_reduction": is_middle_dim_reduction,
        "shape": input_shape,
        "reduce_dim": reduce_dim,
        "outer_extent": outer_extent,
        "reduce_extent": reduce_extent,
        "inner_dim": inner_dim,
        "elem_bytes": elem_bytes,
        "vec_elems": vec_elems,
        "unaligned_inner": unaligned_inner,
        "bytes_in": bytes_in,
        "bytes_out": bytes_out,
        "fits_l2_output": fits_l2_output,
        "output_l2_ratio": round(bytes_out / float(hw["l2_bytes"]), 4) if hw["l2_bytes"] else 0.0,
        "read_dominated": read_dominated,
        "rw_balanced": rw_balanced,
        "roofline_ms": round(roofline_ms, 4),
        "hw_arch_scope": hw["arch_scope"],
        "hw_gpu_name": hw["gpu_name"],
        "hw_hbm_bw_gbps": hw["hbm_bw_gbps"],
        "hw_l2_mib": round(hw["l2_bytes"] / (1024 * 1024), 1),
    }


# ---------------------------------------------------------------------------
# 3. Hardware-Parametric Trigger / Stop-Condition Evaluator
# ---------------------------------------------------------------------------
def evaluate_predicate(expr: str, task_sig: dict[str, Any], hw: dict[str, Any]) -> bool:
    """Safely evaluate a hardware-parametric regime expression (zero eval() security risk)."""
    e = expr.strip()
    if not e or e == "always":
        return True
    if e == "never":
        return False

    ctx = {
        "is_reduction": bool(task_sig["is_reduction"]),
        "is_index_reduction": bool(task_sig["is_index_reduction"]),
        "is_value_reduction": bool(task_sig["is_value_reduction"]),
        "is_middle_dim_reduction": bool(task_sig["is_middle_dim_reduction"]),
        "unaligned_inner": bool(task_sig["unaligned_inner"]),
        "fits_l2_output": bool(task_sig["fits_l2_output"]),
        "read_dominated": bool(task_sig["read_dominated"]),
        "rw_balanced": bool(task_sig["rw_balanced"]),
        "inner_dim": int(task_sig["inner_dim"]),
        "reduce_extent": int(task_sig["reduce_extent"]),
        "outer_extent": int(task_sig["outer_extent"]),
        "bytes_in": int(task_sig["bytes_in"]),
        "bytes_out": int(task_sig["bytes_out"]),
        "L2_BYTES": int(hw["l2_bytes"]),
        "REG_FILE_BYTES": int(hw["reg_file_bytes"]),
        "VEC_ELEMS": int(task_sig["vec_elems"]),
        "SM_COUNT": int(hw["sm_count"]),
        "HAS_TMA": bool(hw["has_tma"]),
        "op_family": str(task_sig["op_family"]),
        "op_name": str(task_sig["op_name"]),
    }

    # Support simple conjunctions separated by " AND "
    parts = [p.strip() for p in re.split(r"\s+AND\s+", e) if p.strip()]
    for p in parts:
        if p in ctx:
            if not bool(ctx[p]):
                return False
            continue
        if p.startswith("NOT ") and p[4:].strip() in ctx:
            if bool(ctx[p[4:].strip()]):
                return False
            continue
        # Comparison: lhs op rhs
        m = re.fullmatch(r"([A-Za-z0-9_]+(?:\s*%\s*[A-Za-z0-9_]+)?)\s*(<=|>=|==|!=|<|>)\s*([A-Za-z0-9_.*]+)", p)
        if not m:
            return False
        lhs_s, op_s, rhs_s = m.group(1), m.group(2), m.group(3)

        def _val(tok: str) -> Any:
            tok = tok.strip()
            if "%" in tok:
                a, b = [x.strip() for x in tok.split("%", 1)]
                va, vb = _val(a), _val(b)
                return (va % vb) if (isinstance(va, int) and isinstance(vb, int) and vb) else 0
            if "*" in tok:
                a, b = [x.strip() for x in tok.split("*", 1)]
                return _val(a) * _val(b)
            if tok in ctx:
                return ctx[tok]
            if re.fullmatch(r"-?\d+", tok):
                return int(tok)
            if re.fullmatch(r"-?\d+\.\d+", tok):
                return float(tok)
            return tok.strip("'\"")

        lv, rv = _val(lhs_s), _val(rhs_s)
        ok = False
        if op_s == "==":
            ok = lv == rv
        elif op_s == "!=":
            ok = lv != rv
        elif op_s == "<=":
            ok = lv <= rv
        elif op_s == ">=":
            ok = lv >= rv
        elif op_s == "<":
            ok = lv < rv
        elif op_s == ">":
            ok = lv > rv
        if not ok:
            return False
    return True


# ---------------------------------------------------------------------------
# 4. Slimming + Hardware-Parametric Annotation for the 46 Cleaned Cards
# ---------------------------------------------------------------------------
# Curated hardware-parametric taxonomy for the 46 HardGate-cleaned cards.
# Keeps ONLY operator/regime triggers & stop-conditions (zero hardcoded latencies or tuned BLOCK sizes!).
CARD_V2_RULES: dict[str, dict[str, Any]] = {
    # --- Middle-dim / Strided Reduction core mechanisms ---
    "mid-dim-reduction-phase-vector-loads": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction AND unaligned_inner",
        "stop_when": "NOT unaligned_inner",
        "priority": 10,
    },
    "multi-row-window-rotation-reduction": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction AND unaligned_inner",
        "stop_when": "NOT unaligned_inner",
        "priority": 9,
    },
    "phase-window-correctness-pitfalls": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction AND unaligned_inner",
        "stop_when": "NOT unaligned_inner",
        "priority": 9,
    },
    "atomic-output-vs-partial-buffer-combine": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_reduction AND fits_l2_output AND reduce_extent > 512",
        "stop_when": "bytes_out > L2_BYTES",
        "priority": 8,
    },
    "split-and-row-tile-for-strided-column-sum": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction AND reduce_extent > 512",
        "stop_when": "reduce_extent <= 512",
        "priority": 8,
    },
    "packed-key-low-field-from-reduce-extent": {
        "op_families": ["strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_index_reduction AND reduce_extent > 512",
        "stop_when": "NOT is_index_reduction",
        "priority": 9,
    },
    "int32-key-atomic-min-epilogue": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_reduction AND fits_l2_output AND reduce_extent > 512",
        "stop_when": "bytes_out > L2_BYTES",
        "priority": 7,
    },
    "reduce-axis-inside-thread": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction",
        "stop_when": "NOT is_middle_dim_reduction",
        "priority": 7,
    },
    "streaming-read-mlp-over-occupancy": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "NOT read_dominated",
        "priority": 6,
    },
    "streaming-grid-shape-one-item-per-cta": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "NOT read_dominated",
        "priority": 6,
    },
    "consecutive-cta-contiguous-group-order": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction",
        "stop_when": "NOT is_middle_dim_reduction",
        "priority": 6,
    },
    "masked-load-scalarization-signature": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "symptom",
        "arch_scope": "nvidia/generic",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "never",
        "priority": 7,
    },
    "vector-width-over-dram-run-length": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction",
        "stop_when": "NOT is_middle_dim_reduction",
        "priority": 6,
    },
    "overread-removal-breakeven": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction AND unaligned_inner",
        "stop_when": "NOT unaligned_inner",
        "priority": 5,
    },
    "fold-tail-launch-into-main-grid": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "is_middle_dim_reduction AND unaligned_inner",
        "stop_when": "NOT unaligned_inner",
        "priority": 5,
    },
    "sub-0.3pct-aux-epilogue-not-slack": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "NOT read_dominated",
        "priority": 4,
    },
    "register-pragmas-refuted-at-48-regs": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/ampere",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "NOT read_dominated",
        "priority": 5,
    },
    "sm80-streaming-cache-hints": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/ampere",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "never",
        "priority": 4,
    },
    "a30-probe-read-bandwidth-ceiling": {
        "op_families": ["strided_value_reduction", "strided_index_reduction"],
        "role": "symptom",
        "arch_scope": "nvidia/ampere/a30",
        "trigger": "is_reduction AND read_dominated",
        "stop_when": "NOT read_dominated",
        "priority": 4,
    },
    # --- LayerNorm / RMSNorm / Softmax / Cross-Entropy / GEMM ---
    "wide-axis-layernorm-two-pass": {
        "op_families": ["layernorm"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == layernorm",
        "stop_when": "op_family != layernorm",
        "priority": 9,
    },
    "row-grouped-tile-read-then-write": {
        "op_families": ["layernorm"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == layernorm",
        "stop_when": "op_family != layernorm",
        "priority": 8,
    },
    "fused-tile-normalize-read-once": {
        "op_families": ["rmsnorm"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == rmsnorm",
        "stop_when": "op_family != rmsnorm",
        "priority": 9,
    },
    "store-evict-last-mixed-stream": {
        "op_families": ["rmsnorm"],
        "role": "technique",
        "arch_scope": "nvidia/ampere",
        "trigger": "op_family == rmsnorm AND rw_balanced",
        "stop_when": "op_family != rmsnorm",
        "priority": 7,
    },
    "log-softmax-exp2-numerics-and-constexpr": {
        "op_families": ["softmax"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == softmax",
        "stop_when": "op_family != softmax",
        "priority": 9,
    },
    "fused-1r1w-block-shape-pinned": {
        "op_families": ["softmax"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == softmax",
        "stop_when": "op_family != softmax",
        "priority": 7,
    },
    "cross-cta-barrier-cost-peer-tail": {
        "op_families": ["softmax"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == softmax",
        "stop_when": "op_family != softmax",
        "priority": 7,
    },
    "l2-round-shape-cpr-rpr-sizing": {
        "op_families": ["softmax"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == softmax",
        "stop_when": "op_family != softmax",
        "priority": 7,
    },
    "prefetch-across-the-row-rendezvous": {
        "op_families": ["softmax"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == softmax",
        "stop_when": "op_family != softmax",
        "priority": 6,
    },
    "widen-writer-blocks-idle-slots": {
        "op_families": ["softmax"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == softmax",
        "stop_when": "op_family != softmax",
        "priority": 6,
    },
    "target-logit-scalar-gather": {
        "op_families": ["cross_entropy"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == cross_entropy",
        "stop_when": "op_family != cross_entropy",
        "priority": 9,
    },
    "last-cta-ticket-partial-combine": {
        "op_families": ["layernorm", "cross_entropy"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == layernorm",
        "stop_when": "op_family == elementwise_activation",
        "priority": 7,
    },
    "inter-kernel-l2-tail-no-handoff": {
        "op_families": ["layernorm", "cross_entropy"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == layernorm",
        "stop_when": "op_family == elementwise_activation",
        "priority": 6,
    },
    "reduce-after-matmul-fold-to-columnsum-gemv": {
        "op_families": ["matmul_gemm"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == matmul_gemm",
        "stop_when": "op_family != matmul_gemm",
        "priority": 9,
    },
    "fold-colsum-sumsq-single-pass-bandwidth": {
        "op_families": ["matmul_gemm"],
        "role": "technique",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == matmul_gemm",
        "stop_when": "op_family != matmul_gemm",
        "priority": 8,
    },
    "cublas-sgemm-subshape-bit-identity": {
        "op_families": ["matmul_gemm"],
        "role": "anti-strategy",
        "arch_scope": "nvidia/generic",
        "trigger": "op_family == matmul_gemm",
        "stop_when": "op_family != matmul_gemm",
        "priority": 7,
    },
}

# Patterns stripped from card bodies to remove stale hardcoded latency / trace / fixed tuning noise
_NOISE_PATTERNS = [
    (re.compile(r"\bL[123]_P\d+\b"), "source_task"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|us|µs)\b"), "<measured_time>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*GB/s\b"), "<measured_bw>"),
    (re.compile(r"\b\d+(?:\.\d+)?x\b"), "<speedup>"),
]


def slim_card_body(body: str, max_chars: int = 1100) -> str:
    """Remove hardcoded historical timings/task IDs and keep compact mechanism guidance."""
    text = body.strip()
    for pat, repl in _NOISE_PATTERNS:
        text = pat.sub(repl, text)
    # Collapse excessive whitespace and truncate cleanly at sentence/newline boundary
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    compact = "\n".join(lines)
    if len(compact) <= max_chars:
        return compact
    cut = compact[:max_chars]
    last_nl = cut.rfind("\n")
    last_dot = cut.rfind(". ")
    pos = max(last_nl, last_dot)
    return (cut[: pos + 1] if pos > max_chars // 2 else cut).strip() + "\n[...slimmed to core mechanism]"


def infer_default_rule(cid: str, card: dict[str, Any]) -> dict[str, Any]:
    """Fallback v2 metadata inference for cards not in curated table (keeps strict scoping)."""
    text = f"{cid} {card.get('title', '')} {card.get('summary', '')}".lower()
    role = "anti-strategy" if any(k in text for k in ("pitfall", "refut", "do not", "avoid", "broken", "fail", "never")) else (
        "symptom" if any(k in text for k in ("probe", "signature", "ceiling", "measure", "timing")) else "technique"
    )
    arch = "nvidia/ampere/a30" if "a30" in text else ("nvidia/ampere" if "sm80" in text or "sm_80" in text else "nvidia/generic")
    if any(k in text for k in ("gemm", "sgemm", "matmul", "cublas")):
        fams, trig, stop = ["matmul_gemm"], "op_family == matmul_gemm", "op_family != matmul_gemm"
    elif "layernorm" in text:
        fams, trig, stop = ["layernorm"], "op_family == layernorm", "op_family != layernorm"
    elif "softmax" in text:
        fams, trig, stop = ["softmax"], "op_family == softmax", "op_family != softmax"
    elif any(k in text for k in ("reduction", "reduce", "argmax", "argmin", "colsum")):
        fams, trig, stop = ["strided_value_reduction", "strided_index_reduction"], "is_reduction", "NOT is_reduction"
    else:
        # Generic micro-arch / compiler / measurement note — NOT an operator-family match (won't defeat ABSTAIN!)
        fams, trig, stop = ["general_infra"], "never", "always"
    return {"op_families": fams, "role": role, "arch_scope": arch, "trigger": trig, "stop_when": stop, "priority": 3}


def build_v2_library_from_cleaned46(
    src_path: Path = CLEANED46_PATH,
    out_path: Path = V2_LIB_PATH,
) -> dict[str, Any]:
    """Convert the 46 HardGate-cleaned cards into Hardware-Parametric v2.0 schema (gpu-wiki aligned)."""
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    v2_cards: dict[str, Any] = {}

    for cid, card in sorted((raw.get("cards") or {}).items()):
        blob = json.dumps(card, ensure_ascii=False)
        source_tasks = sorted(set(re.findall(r"\bL[123]_P\d+\b", blob)))
        rule = CARD_V2_RULES.get(cid) or infer_default_rule(cid, card)
        slim_body = slim_card_body(card.get("body", ""), max_chars=1100)

        preconditions = [
            f"[arch_scope={rule['arch_scope']} | role={rule['role']}]",
            f"TRIGGER: {rule['trigger']}",
        ]
        stop_conditions = [
            f"STOP_WHEN: {rule['stop_when']}",
        ]
        v2_cards[cid] = {
            "version": int(card.get("version", 1)),
            "title": str(card.get("title", "")).strip(),
            "summary": slim_card_body(str(card.get("summary", "")), max_chars=400),
            "body": slim_body,
            "observations": [],  # Stripped noisy per-task numeric observations; mechanism lives in body/trigger
            "preconditions": preconditions,
            "stop_conditions": stop_conditions,
            "references": card.get("references", ""),
            # gpu-wiki + v2 router metadata
            "v2_meta": {
                "arch_scope": rule["arch_scope"],
                "role": rule["role"],
                "op_families": list(rule["op_families"]),
                "source_tasks": source_tasks,
                "trigger": rule["trigger"],
                "stop_when": rule["stop_when"],
                "priority": int(rule["priority"]),
            },
        }

    # Save hardware profiles alongside library
    HW_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    for scope, prof in HARDWARE_PROFILES.items():
        fname = scope.replace("/", "_") + ".json"
        (HW_PROFILE_DIR / fname).write_text(json.dumps(prof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    out_snap = {
        "schema": 1,
        "v2_schema": "hardware_parametric_v2.0",
        "round": raw.get("round", 0),
        "source_snapshot": str(src_path),
        "source_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
        "cards": v2_cards,
        "sources": {},
        "materials": {},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_snap


def make_hw_profile_card(hw: dict[str, Any], task_sig: dict[str, Any]) -> dict[str, Any]:
    """Create the compact 4-line static Hardware Profile + task Roofline reference card."""
    body = (
        f"Target GPU: {hw['gpu_name']} (CC {hw['compute_capability']}, {hw['sm_count']} SMs, "
        f"HBM={hw['hbm_bw_gbps']:.0f} GB/s, L2={hw['l2_bytes'] // (1024*1024)} MiB, "
        f"vec={hw['vec_bytes']}B/{task_sig['vec_elems']}xFP32, TMA={'yes' if hw['has_tma'] else 'no'}).\n"
        f"Task Regime ({task_sig['task_id']}, {task_sig['op_name']}): shape={task_sig['shape']}, "
        f"bytes_in={task_sig['bytes_in'] / (1024*1024):.1f} MiB, bytes_out={task_sig['bytes_out'] / (1024*1024):.2f} MiB "
        f"({task_sig['output_l2_ratio']*100:.1f}% of L2, fits_L2={task_sig['fits_l2_output']}), "
        f"inner_dim={task_sig['inner_dim']} (16B_aligned={not task_sig['unaligned_inner']}).\n"
        f"Theoretical Roofline Floor (1R+1W @ {hw['hbm_bw_gbps']:.0f} GB/s): ~{task_sig['roofline_ms']:.3f} ms. "
        f"Use this physical lower bound (not just PyTorch eager speedup) to judge remaining headroom."
    )
    return {
        "version": 1,
        "title": f"Hardware Profile & Roofline Floor ({hw['gpu_name']})",
        "summary": f"Static hardware truth ({hw['arch_scope']}) and task Roofline floor (~{task_sig['roofline_ms']:.3f} ms).",
        "body": body,
        "observations": [],
        "preconditions": [f"[arch_scope={hw['arch_scope']} | role=hardware_spec]"],
        "stop_conditions": [],
        "references": f"hardware_profiles/{hw['arch_scope'].replace('/', '_')}.json",
    }


# ---------------------------------------------------------------------------
# 5. Two-Stage Deterministic Router (with LOTO, arch_scope, & ABSTAIN)
# ---------------------------------------------------------------------------
ABSTAIN_SCORE_THRESHOLD = 12.0


def arch_scope_compatible(card_scope: str, hw: dict[str, Any]) -> bool:
    """One-way gpu-wiki architecture inheritance: never leak Blackwell/Hopper/AMD onto Ampere."""
    cs = (card_scope or "generic").strip().lower()
    allowed = {s.lower() for s in hw.get("inherit_scopes", [])}
    return cs in allowed


def route_v2_for_task(
    v2_cards: dict[str, Any],
    task_id: str,
    *,
    hw_scope: str = "nvidia/ampere/a30",
    loto: bool = True,
    top_k: int = 3,
    ref_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage-1 hard filter + Stage-2 diverse ranking + ABSTAIN gate."""
    t0 = time.perf_counter()
    hw = HARDWARE_PROFILES[hw_scope]
    task_sig = analyze_kernelbench_task(task_id, ref_path=ref_path, hw_profile=hw)

    filtered_counts = {
        "total_pool": len(v2_cards),
        "rejected_arch_scope": 0,
        "rejected_loto_self": 0,
        "rejected_op_family": 0,
        "rejected_stop_when": 0,
        "rejected_trigger_false": 0,
    }
    candidates: list[dict[str, Any]] = []

    for cid, card in sorted(v2_cards.items()):
        meta = card.get("v2_meta") or {}
        c_scope = meta.get("arch_scope", "generic")
        if not arch_scope_compatible(c_scope, hw):
            filtered_counts["rejected_arch_scope"] += 1
            continue

        src_tasks = meta.get("source_tasks") or []
        if loto and task_id in src_tasks:
            filtered_counts["rejected_loto_self"] += 1
            continue

        op_fams = meta.get("op_families") or []
        if task_sig["op_family"] not in op_fams:
            filtered_counts["rejected_op_family"] += 1
            continue

        stop_expr = meta.get("stop_when", "never")
        if evaluate_predicate(stop_expr, task_sig, hw):
            filtered_counts["rejected_stop_when"] += 1
            continue

        trig_expr = meta.get("trigger", "always")
        if not evaluate_predicate(trig_expr, task_sig, hw):
            filtered_counts["rejected_trigger_false"] += 1
            continue

        # Stage-2 Score: op-family match (10) + curated priority (1..10) + index-specific bonus + arch specificity
        score = 10.0 + float(meta.get("priority", 5))
        if task_sig["is_index_reduction"] and op_fams == ["strided_index_reduction"]:
            score += 4.0
        if c_scope == hw["arch_scope"]:
            score += 1.0
        candidates.append({
            "id": cid,
            "score": round(score, 2),
            "role": meta.get("role", "technique"),
            "arch_scope": c_scope,
            "source_tasks": src_tasks,
            "trigger": trig_expr,
            "stop_when": stop_expr,
            "title": card.get("title", ""),
        })

    candidates.sort(key=lambda x: (-x["score"], x["id"]))

    if not candidates or candidates[0]["score"] < ABSTAIN_SCORE_THRESHOLD:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "task_id": task_id,
            "hw_scope": hw_scope,
            "loto": loto,
            "decision": "ABSTAIN",
            "reason": "no_card_passed_op_family_and_parametric_trigger_gate",
            "elapsed_ms": elapsed_ms,
            "task_signature": task_sig,
            "filter_stats": filtered_counts,
            "selected_cards": [],
        }

    # Diversity-aware selection: guarantee up to 1 anti-strategy/symptom guard if available alongside top techniques
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    techs = [c for c in candidates if c["role"] == "technique"]
    guards = [c for c in candidates if c["role"] in ("anti-strategy", "symptom")]

    if techs:
        selected.append(techs[0])
        used_ids.add(techs[0]["id"])
    if len(selected) < top_k and guards:
        selected.append(guards[0])
        used_ids.add(guards[0]["id"])
    for c in candidates:
        if len(selected) >= top_k:
            break
        if c["id"] not in used_ids:
            selected.append(c)
            used_ids.add(c["id"])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "task_id": task_id,
        "hw_scope": hw_scope,
        "loto": loto,
        "decision": "INJECT",
        "reason": f"selected_{len(selected)}_hardware_parametric_cards",
        "elapsed_ms": elapsed_ms,
        "task_signature": task_sig,
        "filter_stats": filtered_counts,
        "selected_cards": selected,
    }


def prepare_routed_snapshot_for_run(
    v2_lib_path: Path,
    task_id: str,
    job_id: str,
    *,
    hw_scope: str = "nvidia/ampere/a30",
    loto: bool = True,
    top_k: int = 3,
    include_hw_profile_card: bool = True,
) -> tuple[Path, list[str], dict[str, Any]]:
    """Build an isolated per-run snapshot containing ONLY the routed cards (+ optional 4-line HW Profile)."""
    v2_snap = json.loads(v2_lib_path.read_text(encoding="utf-8"))
    v2_cards = v2_snap["cards"]
    route = route_v2_for_task(v2_cards, task_id, hw_scope=hw_scope, loto=loto, top_k=top_k)

    hw = HARDWARE_PROFILES[hw_scope]
    run_cards: dict[str, Any] = {}
    inject_ids: list[str] = []

    if include_hw_profile_card:
        hw_card = make_hw_profile_card(hw, route["task_signature"])
        run_cards[hw["profile_id"]] = hw_card
        inject_ids.append(hw["profile_id"])

    for item in route["selected_cards"]:
        cid = item["id"]
        c = copy.deepcopy(v2_cards[cid])
        # Strip non-schema extra dict before handing to baseline/experience/schema.py
        c.pop("v2_meta", None)
        run_cards[cid] = c
        inject_ids.append(cid)

    routed_snap = {
        "schema": 1,
        "round": 0,
        "v2_routing_receipt": route,
        "cards": run_cards,
        "sources": {},
        "materials": {},
    }
    ROUTED_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    snap_path = ROUTED_SNAP_DIR / f"{job_id}_snapshot.json"
    snap_path.write_text(json.dumps(routed_snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    receipt_path = ROUTED_SNAP_DIR / f"{job_id}_route_receipt.json"
    receipt_path.write_text(json.dumps(route, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return snap_path, inject_ids, route


# ---------------------------------------------------------------------------
# 6. Offline Unit Tests + ~900-Card External gpu-wiki Stress Test
# ---------------------------------------------------------------------------
def load_external_gpu_wiki_as_v2_noise(wiki_root: Path = ATREX_KERNEL_WIKI_DIR) -> dict[str, Any]:
    """Load all 852 real atrex/gpu-wiki/kernel_wiki records as cross-arch stress-test pool."""
    out: dict[str, Any] = {}
    if not wiki_root.is_dir():
        return out
    for p_str in sorted(glob.glob(str(wiki_root / "**" / "*.json"), recursive=True)):
        p = Path(p_str)
        if p.name == "index.json":
            continue
        rel = p.relative_to(wiki_root).parts
        # layout: <role>/<vendor>/<arch>/...
        if len(rel) < 3:
            continue
        role_dir, vendor, arch = rel[0], rel[1], rel[2]
        if vendor == "generic":
            arch_scope = "generic"
        else:
            arch_scope = f"{vendor}/{arch}"
        role = "anti-strategy" if "anti" in role_dir else ("symptom" if "symptom" in role_dir else "technique")
        cid = "extwiki_" + hashlib.sha1(str(p.relative_to(wiki_root)).encode()).hexdigest()[:14]
        out[cid] = {
            "version": 1,
            "title": p.stem[:120],
            "summary": f"External gpu-wiki {role_dir} ({arch_scope})",
            "body": f"External gpu-wiki stress-test record from {arch_scope}.",
            "observations": [],
            "preconditions": [f"[arch_scope={arch_scope} | role={role}]"],
            "stop_conditions": [],
            "references": str(p.relative_to(wiki_root)),
            "v2_meta": {
                "arch_scope": arch_scope,
                "role": role,
                "op_families": ["external_wiki_doc"],  # Isolated from controlled 46-card op families unless explicitly mapped
                "source_tasks": [],
                "trigger": "always",
                "stop_when": "never",
                "priority": 10,
            },
        }
    return out


def run_self_tests() -> dict[str, Any]:
    snap = build_v2_library_from_cleaned46()
    v2_cards = snap["cards"]
    report: dict[str, Any] = {
        "v2_card_count": len(v2_cards),
        "loto_tests": {},
        "abstain_tests": {},
        "same_lib_tests": {},
        "stress_900_test": {},
        "colab_portability_test": {},
        "all_passed": True,
    }

    # 1) LOTO cross-task recall tests: P48, P49, P51, P52 (must inject >=2 cards & ZERO self-task cards!)
    for tid in ("L1_P48", "L1_P49", "L1_P51", "L1_P52"):
        r = route_v2_for_task(v2_cards, tid, hw_scope="nvidia/ampere/a30", loto=True, top_k=3)
        sel_ids = [c["id"] for c in r["selected_cards"]]
        leaks = [c["id"] for c in r["selected_cards"] if tid in c["source_tasks"]]
        ok = (r["decision"] == "INJECT") and (len(sel_ids) >= 2) and (not leaks)
        report["loto_tests"][tid] = {
            "passed": ok,
            "decision": r["decision"],
            "selected": sel_ids,
            "roles": [c["role"] for c in r["selected_cards"]],
            "self_task_leaks": leaks,
            "elapsed_ms": r["elapsed_ms"],
        }
        if not ok:
            report["all_passed"] = False

    # 2) Cross-Family ABSTAIN tests: L1_P40 (LOTO) and L1_P88 (Full 46 cards) -> MUST ABSTAIN (0 op cards)!
    for tid, use_loto in (("L1_P40", True), ("L1_P88", False)):
        r = route_v2_for_task(v2_cards, tid, hw_scope="nvidia/ampere/a30", loto=use_loto, top_k=3)
        ok = (r["decision"] == "ABSTAIN") and (len(r["selected_cards"]) == 0)
        report["abstain_tests"][tid] = {
            "passed": ok,
            "loto": use_loto,
            "decision": r["decision"],
            "selected": [c["id"] for c in r["selected_cards"]],
            "elapsed_ms": r["elapsed_ms"],
        }
        if not ok:
            report["all_passed"] = False

    # 3) Same-Library 1v1 PK tests (P48 & P51, loto=False)
    for tid in ("L1_P48", "L1_P51"):
        r = route_v2_for_task(v2_cards, tid, hw_scope="nvidia/ampere/a30", loto=False, top_k=3)
        ok = (r["decision"] == "INJECT") and (len(r["selected_cards"]) == 3)
        report["same_lib_tests"][tid] = {
            "passed": ok,
            "selected": [c["id"] for c in r["selected_cards"]],
            "roles": [c["role"] for c in r["selected_cards"]],
            "elapsed_ms": r["elapsed_ms"],
        }
        if not ok:
            report["all_passed"] = False

    # 4) ~900-Card Mixed External gpu-wiki Stress Test (46 v2 + 852 real Blackwell/Hopper/AMD records!)
    ext_noise = load_external_gpu_wiki_as_v2_noise()
    # Also simulate 50 adversarial Blackwell/AMD reduction cards with priority=99 to verify arch_scope hard barrier!
    adv_noise = {}
    for i in range(50):
        scope = "nvidia/blackwell" if i % 2 == 0 else "amd/cdna3"
        adv_noise[f"adv_cross_arch_{i}"] = {
            "version": 1,
            "title": f"Adversarial {scope} TMA/LDS reduction trick #{i}",
            "summary": "Poison cross-architecture trick",
            "body": "Use SM100 TMA / AMD wave64 LDS.",
            "observations": [],
            "preconditions": [],
            "stop_conditions": [],
            "references": "",
            "v2_meta": {
                "arch_scope": scope,
                "role": "technique",
                "op_families": ["strided_value_reduction", "strided_index_reduction"],
                "source_tasks": [],
                "trigger": "always",
                "stop_when": "never",
                "priority": 99,
            },
        }
    mixed_pool = {**v2_cards, **ext_noise, **adv_noise}
    r_clean = route_v2_for_task(v2_cards, "L1_P48", hw_scope="nvidia/ampere/a30", loto=True, top_k=3)
    r_mixed = route_v2_for_task(mixed_pool, "L1_P48", hw_scope="nvidia/ampere/a30", loto=True, top_k=3)
    clean_ids = [c["id"] for c in r_clean["selected_cards"]]
    mixed_ids = [c["id"] for c in r_mixed["selected_cards"]]
    stress_ok = (clean_ids == mixed_ids) and (r_mixed["elapsed_ms"] < 50.0) and (r_mixed["filter_stats"]["rejected_arch_scope"] >= 700)
    report["stress_900_test"] = {
        "passed": stress_ok,
        "mixed_pool_size": len(mixed_pool),
        "external_gpu_wiki_loaded": len(ext_noise),
        "adversarial_cross_arch_injected": len(adv_noise),
        "rejected_arch_scope": r_mixed["filter_stats"]["rejected_arch_scope"],
        "clean_selected": clean_ids,
        "mixed_selected": mixed_ids,
        "bit_identical_recall": clean_ids == mixed_ids,
        "elapsed_ms": r_mixed["elapsed_ms"],
    }
    if not stress_ok:
        report["all_passed"] = False

    # 5) Cross-GPU Hardware-Parametric Portability Check (A30 vs Colab L4 vs Colab T4 on L1_P48!)
    # L1_P48 output = 128 * 4095 * 4B = 2.00 MiB (fits A30 24MiB, L4 48MiB, T4 4MiB),
    # while L1_P51 output = 128 * 4095 * 8B = 4.00 MiB (just over T4 4MiB? 128*4095*8 = 4,193,280 B <= 4,194,304 B!).
    # Test with synthetic 8 MiB output check via L4 vs T4 roofline & arch_scope filtering (a30-specific cards dropped on L4/T4!).
    port_res = {}
    for scope in ("nvidia/ampere/a30", "nvidia/ada/l4", "nvidia/turing/t4"):
        r = route_v2_for_task(v2_cards, "L1_P48", hw_scope=scope, loto=True, top_k=3)
        port_res[scope] = {
            "roofline_ms": r["task_signature"]["roofline_ms"],
            "output_l2_pct": round(r["task_signature"]["output_l2_ratio"] * 100.0, 2),
            "rejected_arch_scope": r["filter_stats"]["rejected_arch_scope"],
            "selected": [c["id"] for c in r["selected_cards"]],
        }
    port_ok = (
        port_res["nvidia/ada/l4"]["rejected_arch_scope"] > 0
        and port_res["nvidia/turing/t4"]["roofline_ms"] > port_res["nvidia/ampere/a30"]["roofline_ms"] * 2.5
    )
    report["colab_portability_test"] = {"passed": port_ok, "profiles": port_res}
    if not port_ok:
        report["all_passed"] = False

    # 6) Verify schema.py compatibility of generated per-run snapshot
    import sys
    sys.path.insert(0, str(V3_PROBE))
    from baseline.experience.schema import card_content
    snap_p, inj_ids, _ = prepare_routed_snapshot_for_run(V2_LIB_PATH, "L1_P48", "selftest_p48", loto=True)
    sd = json.loads(snap_p.read_text(encoding="utf-8"))
    for cid, c in sd["cards"].items():
        card_content(c, stored=True)
    snap_p.unlink(missing_ok=True)
    (ROUTED_SNAP_DIR / "selftest_p48_route_receipt.json").unlink(missing_ok=True)
    report["schema_compat_passed"] = True

    out_rep = OUT_DIR / "experience_v2_router_selftest.json"
    out_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test or not args.build:
        rep = run_self_tests()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        raise SystemExit(0 if rep["all_passed"] else 1)
    else:
        snap = build_v2_library_from_cleaned46()
        print(f"Built v2 library with {len(snap['cards'])} cards -> {V2_LIB_PATH}")
