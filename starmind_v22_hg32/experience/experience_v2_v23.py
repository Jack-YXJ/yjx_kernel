#!/usr/bin/env python3
"""Experience Mechanism v2.3: Hard-Throttled Dynamic Rescue + Deduplication +
Universal 250-Task AST Op-Family Classifier + Layered Algorithmic/Microarch Memory +
Unified 4-Arm Switch (`EXP_OFF` / `HUMAN_WIKI` / `V23_SELF_EVO` / `V23_HYBRID`).

Built cleanly on top of `experience_v2_v22.py` without touching frozen baseline files.
Key v2.3 upgrades (directly fixing Wave A 18/18 findings):
  1) Hard Dynamic Rescue Cap & Deduplication:
       - `max_dynamic_injections = 2` (eliminates L2_P99 5-injection / 9-card context dilution)
       - `max_total_cards = 4` (Ep1 initial + dynamic rescue total cap)
       - Fingerprint deduplication by `(bucket_name, card_id)`
       Includes `V23ThrottleController` (mirroring `baseline_pi_extension_v23.patch`) for
       exact offline unit-testing and deterministic replay.
  2) Complete 5-GPU Hardware Matrix (`V23_HW_SPECS`):
       Adds `nvidia/volta/v100s` (80 SM, 1134 GB/s, 16.4 TFLOPS, 6 MiB L2, has_cp_async=False)
       and explicit `has_cp_async` flag across all GPUs so L2 microarch cards annotate
       portability risk automatically.
  3) Universal AST Op-Family Classifier (`classify_task_ast`):
       Automatically infers `(level_tag, op_families, roofline_bound)` for ALL 250 KernelBench
       L1/L2/L3 tasks directly from `reference.py`, removing manual task-ID dictionary maintenance.
  4) Unified 4-Arm Preparation (`prepare_v23_arm_run`):
       Supports `EXP_OFF`, `HUMAN_WIKI`, `V23_SELF_EVO`, and `V23_HYBRID` under identical
       strict LOTO & pure-FP32 contracts.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import experience_v2_v21 as ev21
import experience_v2_v22 as ev22

# In the repository the modules live in siblings; on the probe they share scripts/.
_GATE_DIR = HERE.parent / "hardgate"
if _GATE_DIR.is_dir() and str(_GATE_DIR) not in sys.path:
    sys.path.append(str(_GATE_DIR))
from hard_gate_v33 import KB250_EXCLUDED_TASKS, FINAL_AUDIT_CONTRACT

DEFAULT_MAX_DYNAMIC_INJECTIONS = 2
DEFAULT_MAX_TOTAL_CARDS = 4
DEFAULT_TOP_K = 2

VALID_ARMS = (
    "EXP_OFF",
    "HUMAN_WIKI",
    "V23_SELF_EVO",
    "V23_HYBRID",
    "WIKI_STATIC",
    "WIKI_PLUS_EVO",
)
V26_EXTENDED_ARMS = (*VALID_ARMS, "WIKI_PLUS_EVO_V25")

# v2.6 Compact card length caps (preserves complete rules without mid-word truncation while staying concise)
V26_MAX_TITLE_CHARS = 95
V26_MAX_SUMMARY_CHARS = 200
V26_MAX_BODY_RAW_CHARS = 520
V26_MAX_COND_ITEMS = 2
V26_MAX_COND_CHARS = 120
V26_MAX_RENDERED_TOTAL_CHARS = 850
V26_MIN_ADMIT_SPEEDUP = 1.03
V26_MIN_EVO_PRECISION = 0.67
V26_MIN_EVO_SCORE = 2.75
V26_HYBRID_DEDUP_STATIC = 0.52
V26_HYBRID_DEDUP_EVO = 0.55


def _clip_clean_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly on a sentence or word boundary instead of slicing mid-word."""
    s = str(text or "").strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    head = s[:max_chars]
    min_keep = max(1, int(max_chars * 0.65))
    for sep in (". ", "; ", "! ", "? ", "\n", ", "):
        idx = head.rfind(sep)
        if idx >= min_keep:
            return head[: idx + (1 if sep in (". ", "! ", "? ") else 0)].rstrip()
    sp = head.rfind(" ")
    if sp >= min_keep:
        return head[:sp].rstrip(" ,;:-")
    return head.rstrip()

# v2.4 Anti-boilerplate & substance regexes (NO fake Gate-2 auto-padding!)
LOW_PREC_SMUGGLE_RE = re.compile(
    r"(?i)(\bfloat16\b|\bfp16\b|\bbfloat16\b|\bbf16\b|\.half\s*\(|\.bfloat16\s*\(|@triton\.autotune|\btf32\b.*enable|allow_tf32\s*=\s*True)"
)
HARDGATE_BOILERPLATE_RE = re.compile(
    r"(?i)(allow_tf32|input_precision\s*=\s*['\"]ieee['\"]|hardgate|no\s+pytorch\s+fallback|no\s+@?triton\.autotune|pure[\s\-]fp32\s+contract|strict\s+fp32\s+gate)"
)
OPTIMIZATION_SUBSTANCE_RE = re.compile(
    r"(?i)(fus(?:e|ed|ing|ion)|epilogue|register|shared\s+memory|smem|coalesc|swizzl|group_size_m|"
    r"split[\-\s]?k|stream[\-\s]?k|persistent|warp|num_warps|num_stages|pipelin|tiling|tile\s+size|"
    r"block_m|block_n|block_k|online\s+(?:softmax|norm|variance|reduction)|welford|two[\-\s]?pass|single[\-\s]?pass|"
    r"vectoriz|stride|bank\s+conflict|occupancy|l2\s+(?:cache|reuse|locality|footprint)|im2col|implicit\s+gemm|"
    r"memory\s+traffic|intermediate\s+(?:write|buffer|tensor)|redundant\s+load|broadcast|precomput|unroll)"
)
# v2.5 Numerical anti-pattern filter: block uncentered single-pass sum-of-squares variance E[x^2] - E[x]^2
UNSTABLE_VARIANCE_RE = re.compile(
    r"(e\s*\[\s*[a-z0-9_]+\s*(?:\^|\*\*)\s*2\s*\]\s*-\s*e\s*\[\s*[a-z0-9_]+\s*\]|"
    r"\b(?:psq|sum_sq|sq_sum|sum_of_squares)\b[\s\S]{0,140}(?:-\s*(?:mean|mu)\s*(?:\^|\*\*|\*\s*(?:mean|mu))|e\[x\^2\])|"
    r"sum\s+of\s+squares[\s\S]{0,100}minus\s+(?:the\s+)?square\s+of\s+(?:the\s+)?mean)",
    flags=re.IGNORECASE,
)
STOPWORDS_V24 = {
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with", "by", "from", "into",
    "as", "is", "are", "be", "use", "using", "triton", "kernel", "kernels", "gpu", "cuda", "fp32",
    "via", "when", "that", "this", "it", "can", "avoid", "ensure", "during", "across", "within",
}

# Complete hardware profiles with explicit `has_cp_async` and Volta V100S (from 4-GPU 2x2 study)
V23_HW_SPECS: dict[str, dict[str, Any]] = {
    "nvidia/volta/v100s": {
        "profile_id": "hw-profile-nvidia-volta-v100s",
        "arch_scope": "nvidia/volta/v100s",
        "inherit_scopes": ["nvidia/volta/v100s", "nvidia/volta", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA Tesla V100S-PCIE-32GB",
        "compute_capability": "7.0",
        "sm_count": 80,
        "hbm_bw_gbps": 1134.0,
        "fp32_tflops": 16.4,
        "l2_bytes": 6 * 1024 * 1024,
        "reg_file_bytes": 20 * 1024 * 1024,
        "max_smem_per_block_bytes": 96 * 1024,
        "vec_bytes": 16,
        "has_cp_async": False,
        "has_tma": False,
    },
    "nvidia/turing/t4": {
        **ev22.V22_HW_SPECS["nvidia/turing/t4"],
        "has_cp_async": False,
        "has_tma": False,
    },
    "nvidia/ampere/a30": {
        **ev22.V22_HW_SPECS["nvidia/ampere/a30"],
        "has_cp_async": True,
        "has_tma": False,
    },
    "nvidia/ada/l4": {
        **ev22.V22_HW_SPECS["nvidia/ada/l4"],
        "has_cp_async": True,
        "has_tma": False,
    },
    "nvidia/ampere/a100": {
        **ev22.V22_HW_SPECS["nvidia/ampere/a100"],
        "has_cp_async": True,
        "has_tma": False,
    },
    "nvidia/hopper/h100": {
        **ev22.V22_HW_SPECS["nvidia/hopper/h100"],
        "has_cp_async": True,
        "has_tma": True,
    },
}


def get_hw_spec_v23(hw_scope: str) -> dict[str, Any]:
    return V23_HW_SPECS.get(hw_scope, V23_HW_SPECS["nvidia/ampere/a30"])


def hw_constants_summary_v23(hw_scope: str) -> dict[str, Any]:
    hw = get_hw_spec_v23(hw_scope)
    fp32 = float(hw.get("fp32_tflops", 10.32))
    hbm = float(hw.get("hbm_bw_gbps", 933.0))
    l2_mib = round(float(hw.get("l2_bytes", 24 * 1024 * 1024)) / (1024 * 1024), 1)
    smem_kib = round(float(hw.get("max_smem_per_block_bytes", 164 * 1024)) / 1024.0, 1)
    ai_ridge = round((fp32 * 1000.0) / max(1.0, hbm), 1)
    vec_fp32 = max(1, int(hw.get("vec_bytes", 16)) // 4)
    return {
        "gpu_name": hw["gpu_name"],
        "arch_scope": hw["arch_scope"],
        "SM": int(hw["sm_count"]),
        "L2_MIB": l2_mib,
        "HBM_GBPS": hbm,
        "FP32_TFLOPS": fp32,
        "AI_RIDGE": ai_ridge,
        "MAX_SMEM_KIB": smem_kib,
        "VEC_FP32": vec_fp32,
        "HAS_CP_ASYNC": bool(hw.get("has_cp_async", True)),
    }


def infer_card_layer(card: dict[str, Any]) -> str:
    """Distinguish cross-GPU algorithmic invariants from microarchitecture-sensitive schedules."""
    meta = card.get("v2_meta") or {}
    if meta.get("card_layer") in ("algorithmic_invariant", "microarch_schedule"):
        return str(meta["card_layer"])
    fams = set(meta.get("op_families") or [])
    if fams & {"matmul_fusion", "gemm_epilogue", "conv_fusion", "attention"}:
        return "microarch_schedule"
    body = str(card.get("body") or "").lower()
    if any(k in body for k in ("num_stages", "cp.async", "tl.dot", "swizzl", "group_size_m")):
        return "microarch_schedule"
    return "algorithmic_invariant"


def render_card_for_hw_v23(card: dict[str, Any], hw_scope: str, *, compact: bool = False) -> dict[str, Any]:
    """Attach hardware-parametric constants + explicit L1/L2 layer portability tag."""
    c = copy.deepcopy(card)
    hc = hw_constants_summary_v23(hw_scope)
    layer = infer_card_layer(c)
    body = str(c.get("body") or "").rstrip()
    if compact:
        footer = (
            f"\n[HW: {hc['gpu_name']} | {layer} | SM={hc['SM']} L2={hc['L2_MIB']}M "
            f"HBM={hc['HBM_GBPS']} AI={hc['AI_RIDGE']} CP_ASYNC={hc['HAS_CP_ASYNC']}]"
        )
        title_s = _clip_clean_text(c.get("title") or "", V26_MAX_TITLE_CHARS)
        sum_s = _clip_clean_text(c.get("summary") or "", V26_MAX_SUMMARY_CHARS)
        c["title"] = title_s
        c["summary"] = sum_s
        if "[HW:" not in body and "[Target GPU Parametric Instantiation" not in body:
            budget_body = max(80, V26_MAX_RENDERED_TOTAL_CHARS - len(title_s) - len(sum_s) - len(footer))
            c["body"] = _clip_clean_text(body, budget_body) + footer
        else:
            budget_body = max(80, V26_MAX_RENDERED_TOTAL_CHARS - len(title_s) - len(sum_s))
            c["body"] = _clip_clean_text(body, budget_body)
    else:
        port_note = (
            "Layer=algorithmic_invariant (portable across GPUs)"
            if layer == "algorithmic_invariant"
            else f"Layer=microarch_schedule (retune tiles/num_stages for target L2={hc['L2_MIB']} MiB, cp.async={hc['HAS_CP_ASYNC']})"
        )
        footer = (
            f"\n[Target GPU Parametric Instantiation — {hc['gpu_name']} ({hc['arch_scope']}) | {port_note}]\n"
            f"SM={hc['SM']}, L2={hc['L2_MIB']} MiB (half={round(hc['L2_MIB']*0.5, 1)} MiB), "
            f"HBM={hc['HBM_GBPS']} GB/s, FP32={hc['FP32_TFLOPS']} TFLOPS, AI_RIDGE={hc['AI_RIDGE']} FLOP/B, "
            f"MAX_SMEM={hc['MAX_SMEM_KIB']} KiB, VEC_FP32={hc['VEC_FP32']}, CP_ASYNC={hc['HAS_CP_ASYNC']}."
        )
        if "[Target GPU Parametric Instantiation" not in body:
            c["body"] = (body + footer)[:3800]
    meta = dict(c.get("v2_meta") or {})
    meta["card_layer"] = layer
    c["v2_meta"] = meta
    return c


NORM_SUBTYPE_FAMILIES = frozenset({"batchnorm", "layernorm", "groupnorm", "instancenorm", "rmsnorm"})
POOLING_SUBTYPE_FAMILIES = frozenset({
    "avgpool", "maxpool", "avgpool_1d", "avgpool_2d", "avgpool_3d",
    "maxpool_1d", "maxpool_2d", "maxpool_3d",
})


def classify_task_ast(task_id: str, ref_source: str) -> dict[str, Any]:
    """Universal AST classifier for ANY KernelBench L1/L2/L3 reference.py."""
    level_m = re.match(r"^(L[123])_", task_id.upper())
    level_tag = level_m.group(1) if level_m else "L1"
    fams: set[str] = set()
    topologies: set[str] = set()
    subtypes: set[str] = set()
    nn_modules = 0

    src_low = ref_source.lower()
    try:
        tree = ast.parse(ref_source)
    except SyntaxError:
        tree = None

    code_idents: set[str] = set()
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                code_idents.add(node.id.lower())
            elif isinstance(node, ast.Attribute):
                code_idents.add(node.attr.lower())
            elif isinstance(node, ast.ClassDef):
                code_idents.add(node.name.lower())
            elif isinstance(node, ast.FunctionDef):
                code_idents.add(node.name.lower())
            # P0 fix: detect Python matrix multiplication operator `A @ B` (`ast.MatMult`)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                fams.add("matmul_fusion")
                fams.add("gemm_epilogue")
                topologies.add("gemm_dense")
                continue
            if not isinstance(node, ast.Call):
                continue
            fn = ""
            cur = node.func
            parts: list[str] = []
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            fn = ".".join(reversed(parts)).lower()
            tail = fn.rsplit(".", 1)[-1]

            if "nn." in fn:
                nn_modules += 1
            if any(k in tail for k in ("conv1d", "conv2d", "conv3d", "convtranspose", "conv_transpose")):
                fams.add("conv_fusion")
                is_trans = "transpose" in tail
                dim = "1d" if "1d" in tail else ("3d" if "3d" in tail else "2d")
                topologies.add(f"conv_transpose_{dim}" if is_trans else f"conv_std_{dim}")
                for kw in node.keywords:
                    if kw.arg == "groups":
                        if not (isinstance(kw.value, ast.Constant) and kw.value.value == 1):
                            subtypes.add("conv_depthwise_grouped")
                    elif kw.arg == "kernel_size" and isinstance(kw.value, ast.Tuple):
                        elts = [e.value for e in kw.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, int)]
                        if len(elts) >= 2 and len(set(elts)) > 1:
                            subtypes.add("conv_asymmetric")
            if any(k in tail for k in ("linear", "matmul", "mm", "bmm", "einsum", "addmm", "baddbmm", "tensordot", "mv")):
                fams.add("matmul_fusion")
                fams.add("gemm_epilogue")
                if tail in ("bmm", "baddbmm", "einsum"):
                    topologies.add("gemm_batched")
                else:
                    topologies.add("gemm_dense")
            if any(k in tail for k in ("multiheadattention", "scaled_dot_product_attention")):
                fams.add("attention")
                topologies.add("attention")
            if any(k in tail for k in ("layernorm", "rmsnorm", "batchnorm", "groupnorm", "instancenorm", "layer_norm", "group_norm", "batch_norm", "instance_norm", "rms_norm")):
                fams.add("normalization")
                if "batchnorm" in tail or "batch_norm" in tail:
                    fams.add("batchnorm")
                    subtypes.add("batchnorm")
                if "layernorm" in tail or "layer_norm" in tail:
                    fams.add("layernorm")
                    subtypes.add("layernorm")
                if "groupnorm" in tail or "group_norm" in tail:
                    fams.add("groupnorm")
                    subtypes.add("groupnorm")
                if "instancenorm" in tail or "instance_norm" in tail:
                    fams.add("instancenorm")
                    subtypes.add("instancenorm")
                if "rmsnorm" in tail or "rms_norm" in tail:
                    fams.add("rmsnorm")
                    subtypes.add("rmsnorm")
            if any(k in tail for k in ("softmax", "log_softmax", "cross_entropy")):
                fams.add("softmax")
                fams.add("row_reduction")
                topologies.add("softmax_reduction")
            if any(k in tail for k in ("avgpool", "maxpool", "adaptiveavgpool", "adaptivemaxpool", "avg_pool", "max_pool")):
                fams.add("pooling")
                p_kind = "avgpool" if "avg" in tail else "maxpool"
                subtypes.add(p_kind)
                if "1d" in tail:
                    subtypes.add(f"{p_kind}_1d")
                elif "3d" in tail:
                    subtypes.add(f"{p_kind}_3d")
                elif "2d" in tail:
                    subtypes.add(f"{p_kind}_2d")
                if not (topologies & {"conv_std_1d", "conv_std_2d", "conv_std_3d", "conv_transpose_1d", "conv_transpose_2d", "conv_transpose_3d", "gemm_dense", "gemm_batched"}):
                    topologies.add(f"pool_{p_kind}")
            if tail in ("sum", "mean", "amax", "amin", "max", "min", "prod", "cumsum", "argmax", "argmin", "norm", "var", "std", "logsumexp"):
                fams.add("reduction")
                fams.add("row_reduction")
            if any(k in tail for k in ("gelu", "relu", "silu", "swish", "mish", "tanh", "sigmoid", "elu", "selu", "hardswish", "hardsigmoid", "softplus", "leaky_relu", "prelu", "elu")):
                fams.add("elementwise")
            if any(k in tail for k in ("mse_loss", "l1_loss", "kl_div", "nll_loss", "huber_loss", "smooth_l1_loss", "cosine_similarity", "triplet_margin", "hinge_embedding", "bce_with_logits")):
                fams.add("reduction")
                fams.add("elementwise")
            if tail in ("rnn", "lstm", "gru", "rnncell", "lstmcell", "grucell"):
                fams.add("matmul_fusion")
                fams.add("elementwise")
                topologies.add("recurrent_seq")

    ident_blob = " ".join(sorted(code_idents)) if code_idents else src_low
    if any(k in ident_blob for k in ("attention", "qkv", "self_attn", "mha")):
        fams.add("attention")
        topologies.add("attention")
    if "rmsnorm" in ident_blob or "rms_norm" in ident_blob:
        fams.add("normalization")
        fams.add("rmsnorm")
        subtypes.add("rmsnorm")
    if any(k in ident_blob for k in ("depthwise", "groups")):
        if "conv_fusion" in fams and re.search(r"\bgroups\s*=\s*(?!1\b)[a-z0-9_]+", src_low):
            subtypes.add("conv_depthwise_grouped")
    if "asymmetric" in ident_blob and "conv_fusion" in fams:
        subtypes.add("conv_asymmetric")
    if "triu" in ident_blob:
        subtypes.add("triu_matrix")
    if "tril" in ident_blob:
        subtypes.add("tril_matrix")
    if not fams:
        fams.add("general_triton")

    # Determine compute vs memory bound heuristically
    if fams & {"matmul_fusion", "conv_fusion", "attention"} or level_tag in ("L2", "L3"):
        bound = "COMPUTE"
    else:
        bound = "MEM"

    # Prevent cross-family leakage on pure pooling / normalization / pure elementwise tasks
    if fams & {"pooling"} and not (fams & {"matmul_fusion", "conv_fusion"}):
        fams = fams - {"reduction", "row_reduction"}

    if not topologies:
        if "normalization" in fams:
            topologies.add("norm_reduction")
        elif "reduction" in fams or "row_reduction" in fams:
            topologies.add("reduction")
        elif "elementwise" in fams:
            topologies.add("elementwise")
        else:
            topologies.add("general_triton")

    return {
        "task_id": task_id,
        "level": level_tag,
        "op_families": sorted(fams),
        "compute_topologies": sorted(topologies),
        "subtypes": sorted(subtypes),
        "bound": bound,
        "nn_module_calls": nn_modules,
    }


class V23ThrottleController:
    """Exact Python mirror of `baseline_pi_extension_v23.patch` dynamic injection throttle."""

    def __init__(
        self,
        playbook: dict[str, Any],
        initial_card_ids: list[str] | None = None,
        *,
        max_dynamic_injections: int | None = None,
        max_total_cards: int | None = None,
    ):
        limits = playbook.get("limits") or {}
        self.playbook = playbook
        self.max_dynamic_injections = int(
            max_dynamic_injections if max_dynamic_injections is not None else limits.get("max_dynamic_injections", DEFAULT_MAX_DYNAMIC_INJECTIONS)
        )
        self.max_total_cards = int(
            max_total_cards if max_total_cards is not None else limits.get("max_total_cards", DEFAULT_MAX_TOTAL_CARDS)
        )
        self.injected_buckets: set[str] = set()
        self.injected_card_ids: set[str] = set(initial_card_ids or [])
        self.dynamic_injection_count: int = 0
        self.throttled_events: list[dict[str, Any]] = []
        self.pending: list[dict[str, Any]] = []

    def trigger_bucket(self, bucket_name: str, trigger_label: str) -> list[dict[str, Any]]:
        if self.dynamic_injection_count >= self.max_dynamic_injections or len(self.injected_card_ids) >= self.max_total_cards:
            self.throttled_events.append({
                "bucket": bucket_name,
                "trigger": trigger_label,
                "reason": "cap_reached",
                "dyn_count": self.dynamic_injection_count,
                "total_cards": len(self.injected_card_ids),
            })
            return []
        if bucket_name in self.injected_buckets:
            self.throttled_events.append({
                "bucket": bucket_name,
                "trigger": trigger_label,
                "reason": "duplicate_bucket",
                "dyn_count": self.dynamic_injection_count,
                "total_cards": len(self.injected_card_ids),
            })
            return []
        raw_cards = (self.playbook.get("buckets") or {}).get(bucket_name) or []
        remaining_slots = max(0, self.max_total_cards - len(self.injected_card_ids))
        fresh = [c for c in raw_cards if str(c.get("id") or "") not in self.injected_card_ids][:remaining_slots]
        if not fresh:
            self.throttled_events.append({
                "bucket": bucket_name,
                "trigger": trigger_label,
                "reason": "duplicate_or_empty_cards",
                "dyn_count": self.dynamic_injection_count,
                "total_cards": len(self.injected_card_ids),
            })
            return []
        self.injected_buckets.add(bucket_name)
        self.dynamic_injection_count += 1
        emitted: list[dict[str, Any]] = []
        for c in fresh:
            cid = str(c.get("id") or "")
            self.injected_card_ids.add(cid)
            rec = {"trigger": trigger_label, "bucket": bucket_name, "card": c}
            self.pending.append(rec)
            emitted.append(rec)
        return emitted


def _merge_banks(paths: list[Path]) -> dict[str, Any]:
    merged_cards: dict[str, Any] = {}
    for p in paths:
        if p and p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            for cid, card in (obj.get("cards") or {}).items():
                if cid not in merged_cards:
                    merged_cards[cid] = card
    return merged_cards


def select_v23_cards(
    bank_cards: dict[str, Any],
    task_info: dict[str, Any],
    hw_scope: str,
    *,
    loto: bool = True,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[list[str], dict[str, Any]]:
    """Deterministic LOTO-clean, level-aware, op-family-gated Top-K selection (far-domain abstains)."""
    task_id = task_info["task_id"]
    level_tag = task_info["level"]
    t_fams = set(task_info["op_families"])
    hw = get_hw_spec_v23(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}

    scored: list[tuple[float, str]] = []
    for cid, card in bank_cards.items():
        if cid.startswith("hw-profile-"):
            continue
        meta = card.get("v2_meta") or {}
        if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
            continue
        if loto and task_id in set(meta.get("source_tasks") or []):
            continue
        c_levels = set(meta.get("level_scope") or [])
        if c_levels and level_tag not in c_levels:
            continue
        c_fams = set(meta.get("op_families") or [])
        # v2.5 Prerequisite-Subset Gate: prevent composite-to-primitive over-triggering (e.g., GEMM+BN hijacking plain GEMM+Act!)
        req_fams = set(meta.get("required_families") or []) - {"general_triton"}
        if req_fams and not req_fams.issubset(t_fams):
            continue
        # Do not match on catch-all `general_triton` alone in Ep1 (preserves Ep1 Zero-Prior Abstain!)
        # Exclude fine-grained norm subtypes from scoring denominator so 47-card static ranking stays 100% invariant.
        c_spec = c_fams - {"general_triton"} - NORM_SUBTYPE_FAMILIES
        t_spec = t_fams - {"general_triton"} - NORM_SUBTYPE_FAMILIES
        overlap = c_spec & t_spec
        if "pooling" in t_fams and not (t_fams & {"matmul_fusion", "conv_fusion"}):
            overlap = overlap - {"reduction", "row_reduction", "strided_reduction", "value_reduction", "index_reduction"}
        if not overlap:
            continue
        # v2.5 Specificity-Normalized Coverage Score (penalizes unmatched extra tags instead of pure additive len(overlap)*2.5)
        precision = float(len(overlap)) / float(max(1, len(c_spec)))
        recall = float(len(overlap)) / float(max(1, len(t_spec)))
        score = (
            3.2 * precision
            + 1.8 * recall
            + 0.4 * float(min(2, len(overlap)))
            + (0.5 if meta.get("role") == "technique" else 0.35 if meta.get("role") == "anti_strategy" else 0.2)
            + float(meta.get("priority") or 5) * 0.08
        )
        scored.append((score, cid))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = [cid for _, cid in scored[:top_k]]
    return chosen, {
        "task_info": task_info,
        "eligible_candidates": len(scored),
        "selected_ids": chosen,
        "abstain_ep1": len(chosen) == 0,
    }


def _bank_file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _betacf(a: float, b: float, x: float) -> float:
    max_it = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_quantile(alpha: float, beta_p: float, q: float = 0.10) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _betainc(alpha, beta_p, mid) < q:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 6)


def _v26_ngrams(text: str) -> set[str]:
    words = [w for w in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(w) >= 2 and w not in STOPWORDS_V24]
    grams = set(words)
    for i in range(len(words) - 1):
        grams.add(f"{words[i]}_{words[i + 1]}")
    return grams


def _infer_card_topologies_and_subtypes(
    cid: str,
    card: dict[str, Any],
    task_info: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Infer fine-grained compute topologies and required subtypes for both new v2.6 and legacy cards."""
    meta = card.get("v2_meta") or {}
    tops: set[str] = {str(x) for x in (meta.get("compute_topologies") or []) if str(x)}
    subs: set[str] = {str(x) for x in (meta.get("required_subtypes") or []) if str(x)}
    req_fams = set(meta.get("required_families") or [])
    op_fams = set(meta.get("op_families") or [])
    subs |= (req_fams & NORM_SUBTYPE_FAMILIES)

    pre_s = " ".join(str(x) for x in (card.get("preconditions") or []))
    blob = f"{cid}\n{card.get('title', '')}\n{card.get('summary', '')}\n{pre_s}\n{card.get('body', '')}".lower()
    head = f"{cid}\n{card.get('title', '')}\n{card.get('summary', '')}".lower()

    # Conv transpose vs standard conv (1d / 2d / 3d)
    if re.search(r"\b(convtranspose1d|conv_transpose1d|convt1d|transposed\s+1d\s+conv|1d\s+transposed\s+conv)\b", blob):
        tops.add("conv_transpose_1d")
    if re.search(r"\b(convtranspose2d|conv_transpose2d|convt2d|transposed\s+2d\s+conv|2d\s+transposed\s+conv)\b", blob):
        tops.add("conv_transpose_2d")
    if re.search(r"\b(convtranspose3d|conv_transpose3d|convt3d|transposed\s+3d\s+conv|3d\s+transposed\s+conv)\b", blob):
        tops.add("conv_transpose_3d")
    if not (tops & {"conv_transpose_1d", "conv_transpose_2d", "conv_transpose_3d"}) and re.search(
        r"\b(convtranspose|conv_transpose|convt|transposed\s+conv)\b", head
    ):
        if "3d" in blob:
            tops.add("conv_transpose_3d")
        elif "1d" in blob:
            tops.add("conv_transpose_1d")
        else:
            tops.add("conv_transpose_2d")

    if re.search(r"(?<!transpose)(?<!transpose_)\b(conv1d|conv_1d|1d\s+conv(?:olution)?)\b", blob):
        tops.add("conv_std_1d")
    if re.search(r"(?<!transpose)(?<!transpose_)\b(conv2d|conv_2d|2d\s+conv(?:olution)?)\b", blob):
        tops.add("conv_std_2d")
    if re.search(r"(?<!transpose)(?<!transpose_)\b(conv3d|conv_3d|3d\s+conv(?:olution)?)\b", blob):
        tops.add("conv_std_3d")
    # Generic `conv-avgpool-boxsum` style 2D conv cards that mention H/W or 2D box without `3d` or `transpose`
    if ("conv_fusion" in op_fams or re.search(r"\bconv\b", head)) and not (
        tops & {"conv_std_1d", "conv_std_2d", "conv_std_3d", "conv_transpose_1d", "conv_transpose_2d", "conv_transpose_3d"}
    ):
        if task_info and task_info.get("compute_topologies"):
            tops |= {t for t in task_info["compute_topologies"] if t.startswith("conv_")}
        elif "3d" in head:
            tops.add("conv_std_3d")
        elif "1d" in head:
            tops.add("conv_std_1d")
        elif re.search(r"\b(2d|boxsum|box[\-\s]?sum|im2col|h\s*\*\s*w)\b", blob):
            tops.add("conv_std_2d")

    if re.search(r"\b(depthwise|grouped\s+conv|group\s+conv)\b", blob):
        subs.add("conv_depthwise_grouped")
    if re.search(r"\basymmetric\b", head):
        subs.add("conv_asymmetric")

    # Pooling subtypes (AvgPool vs MaxPool + dimensionality)
    if re.search(r"\b(avgpool3d|avg_pool3d|adaptiveavgpool3d|3d\s+avg\s*pool|3d\s+average\s+pool)\b", blob):
        subs.update(("avgpool", "avgpool_3d"))
    elif re.search(r"\b(avgpool2d|avg_pool2d|adaptiveavgpool2d|2d\s+avg\s*pool|2d\s+average\s+pool)\b", blob):
        subs.update(("avgpool", "avgpool_2d"))
    elif re.search(r"\b(avgpool1d|avg_pool1d|adaptiveavgpool1d|1d\s+avg\s*pool)\b", blob):
        subs.update(("avgpool", "avgpool_1d"))
    elif re.search(r"\b(avgpool|avg_pool|average\s+pool|boxsum|box[\-\s]?sum)\b", blob):
        subs.add("avgpool")
        if "conv_std_2d" in tops or "2d" in blob:
            subs.add("avgpool_2d")
        elif "conv_std_3d" in tops or "3d" in blob:
            subs.add("avgpool_3d")

    if re.search(r"\b(maxpool3d|max_pool3d|adaptivemaxpool3d|3d\s+max\s*pool)\b", blob):
        subs.update(("maxpool", "maxpool_3d"))
    elif re.search(r"\b(maxpool2d|max_pool2d|adaptivemaxpool2d|2d\s+max\s*pool)\b", blob):
        subs.update(("maxpool", "maxpool_2d"))
    elif re.search(r"\b(maxpool1d|max_pool1d|adaptivemaxpool1d|1d\s+max\s*pool)\b", blob):
        subs.update(("maxpool", "maxpool_1d"))
    elif re.search(r"\b(maxpool|max_pool|max\s+pool)\b", blob):
        subs.add("maxpool")

    # Norm subtypes
    if re.search(r"\b(batchnorm(?:1d|2d|3d)?|batch_norm|running_mean|running_var)\b", blob):
        subs.add("batchnorm")
    if re.search(r"\b(layernorm|layer_norm)\b", blob):
        subs.add("layernorm")
    if re.search(r"\b(groupnorm|group_norm)\b", blob):
        subs.add("groupnorm")
    if re.search(r"\b(instancenorm(?:1d|2d|3d)?|instance_norm)\b", blob):
        subs.add("instancenorm")
    if re.search(r"\b(rmsnorm|rms_norm)\b", blob):
        subs.add("rmsnorm")

    # Reduction & softmax topologies
    if re.search(r"\b(softmax|kldiv|kl_div|cross_entropy|log_softmax)\b", blob):
        tops.add("softmax_reduction")
    if (
        ("reduction" in op_fams or "row_reduction" in op_fams or "strided_reduction" in op_fams)
        or re.search(r"\b(argmin|argmax|min\s+reduction|max\s+reduction|sum\s+reduction|mean\s+reduction|strided)\b", head)
    ) and "softmax_reduction" not in tops and not any(t.startswith(("conv_", "gemm_", "norm", "pool", "recurrent")) for t in tops):
        tops.add("reduction")

    # Triangular matrix subtypes prevent causal/triangular GEMM cards leaking into dense GEMMs
    if re.search(r"\b(triu|upper[\-\s_]?triangular)\b", blob):
        subs.add("triu_matrix")
    if re.search(r"\b(tril|lower[\-\s_]?triangular)\b", blob):
        subs.add("tril_matrix")

    # Recurrent vs GEMM topologies
    if re.search(r"\b(lstm|gru|rnn|recurrent)\b", blob):
        tops.add("recurrent_seq")
    elif re.search(r"\b(bmm|baddbmm|batched\s+(?:gemm|matmul))\b", blob):
        tops.add("gemm_batched")
    elif not any(t.startswith("conv_") for t in tops) and (
        ("matmul_fusion" in op_fams or "gemm_epilogue" in op_fams)
        or re.search(r"\b(gemm|matmul|linear|offdiag|dg[\-\s_]?epilogue|tl\.dot)\b", blob)
    ):
        tops.add("gemm_dense")

    if task_info is not None:
        t_tops = set(task_info.get("compute_topologies") or [])
        t_subs = set(task_info.get("subtypes") or [])
        if not tops and t_tops:
            tops = set(t_tops)
        elif t_tops:
            tops = (tops & t_tops) or tops
        if t_subs:
            subs = subs & t_subs if (subs & t_subs) else subs

    return sorted(tops), sorted(subs)


def _hybrid_card_similarity(cid_a: str, card_a: dict[str, Any], cid_b: str, card_b: dict[str, Any]) -> float:
    tops_a, subs_a = _infer_card_topologies_and_subtypes(cid_a, card_a)
    tops_b, subs_b = _infer_card_topologies_and_subtypes(cid_b, card_b)
    meta_a = card_a.get("v2_meta") or {}
    meta_b = card_b.get("v2_meta") or {}
    struct_a = set(tops_a) | set(subs_a) | set(meta_a.get("op_families") or []) | {infer_card_layer(card_a)}
    struct_b = set(tops_b) | set(subs_b) | set(meta_b.get("op_families") or []) | {infer_card_layer(card_b)}
    tok_a = _v26_ngrams(f"{card_a.get('title', '')} {card_a.get('summary', '')}")
    tok_b = _v26_ngrams(f"{card_b.get('title', '')} {card_b.get('summary', '')}")
    txt_a = f"{card_a.get('title', '')}\n{card_a.get('summary', '')}\n{card_a.get('body', '')}"
    txt_b = f"{card_b.get('title', '')}\n{card_b.get('summary', '')}\n{card_b.get('body', '')}"
    act_a = {m.group(0).lower()[:6] for m in OPTIMIZATION_SUBSTANCE_RE.finditer(txt_a)}
    act_b = {m.group(0).lower()[:6] for m in OPTIMIZATION_SUBSTANCE_RE.finditer(txt_b)}
    return 0.45 * _jaccard(struct_a, struct_b) + 0.35 * _jaccard(tok_a, tok_b) + 0.20 * _jaccard(act_a, act_b)


def update_v26_card_quarantine(
    cards: dict[str, Any],
    wave_outcomes: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Wave-end Beta-LCB circuit breaker (CB-1 fast stop & CB-2 cumulative drag quarantine)."""
    if not wave_outcomes:
        return []
    newly_quarantined: list[dict[str, Any]] = []
    for ev in wave_outcomes:
        evo_ids = [str(x) for x in (ev.get("selected_from_evo") or []) if str(x) in cards]
        if not evo_ids:
            continue
        evo_fast = bool(ev.get("evo_fast_102"))
        static_fast = ev.get("static_fast_102")
        ep1_burnout = bool(ev.get("evo_ep1_zero_promo"))
        for cid in evo_ids:
            meta = cards[cid].setdefault("v2_meta", {})
            cb = meta.setdefault("cb_stats", {
                "hits": 0, "passes": 0, "paired_wins": 0, "paired_losses": 0, "ep1_burnouts": 0,
            })
            cb["hits"] = int(cb.get("hits") or 0) + 1
            if evo_fast:
                cb["passes"] = int(cb.get("passes") or 0) + 1
            if ep1_burnout and not evo_fast:
                cb["ep1_burnouts"] = int(cb.get("ep1_burnouts") or 0) + 1
            if isinstance(static_fast, bool):
                if evo_fast and not static_fast:
                    cb["paired_wins"] = int(cb.get("paired_wins") or 0) + 1
                elif static_fast and not evo_fast:
                    cb["paired_losses"] = int(cb.get("paired_losses") or 0) + 1
            hits = int(cb["hits"])
            passes = int(cb["passes"])
            wins = int(cb["paired_wins"])
            losses = int(cb["paired_losses"])
            burnouts = int(cb["ep1_burnouts"])
            lcb10 = _beta_quantile(1.0 + passes + wins, 1.0 + max(0, hits - passes) + 2.0 * losses, 0.10)
            cb["lcb10"] = lcb10
            if meta.get("quarantined"):
                continue
            reason = None
            if (losses >= 2 and wins == 0) or (hits >= 2 and passes == 0 and burnouts >= 2):
                reason = f"CB1_fast_stop(hits={hits},passes={passes},wins={wins},losses={losses},burn={burnouts})"
            elif hits >= 4 and (lcb10 < 0.22 or (losses - wins) >= 2):
                reason = f"CB2_beta_lcb(hits={hits},lcb10={lcb10:.3f},wins={wins},losses={losses})"
            if reason:
                meta["quarantined"] = True
                meta["quarantine_reason"] = reason
                newly_quarantined.append({"card_id": cid, "reason": reason, "cb_stats": copy.deepcopy(cb)})
    return newly_quarantined


def select_v26_additive_cards(
    human_cards: dict[str, Any],
    evo_cards: dict[str, Any],
    task_info: dict[str, Any],
    hw_scope: str,
    *,
    loto: bool = True,
    static_top_k: int = DEFAULT_TOP_K,
) -> tuple[list[str], dict[str, Any]]:
    """v2.6 `2+1` Zero-Eviction Selector:
      - Always preserves exact `WIKI_STATIC` `[H1, H2]` (0 static card evictions across all 212 tasks).
      - Attaches at most 1 online Evo card `E*` iff it passes 3-Hard topology/subtype/quarantine gates
        and exceeds V26_MIN_EVO_SCORE without duplicating `[H1, H2]`.
    """
    static_ids, static_meta = select_v23_cards(human_cards, task_info, hw_scope, loto=loto, top_k=static_top_k)
    if not evo_cards:
        return list(static_ids), {
            **static_meta,
            "v26_selector": True,
            "static_selected_ids": list(static_ids),
            "evo_candidates_scored": 0,
            "evo_selected_id": None,
            "evo_rejected_reasons": {},
        }

    task_id = str(task_info["task_id"])
    level_tag = str(task_info["level"])
    t_fams = set(task_info.get("op_families") or [])
    t_tops = set(task_info.get("compute_topologies") or [])
    t_subs = set(task_info.get("subtypes") or [])
    hw = get_hw_spec_v23(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}

    evo_scored: list[tuple[float, str]] = []
    evo_rejected: dict[str, str] = {}
    for cid, card in evo_cards.items():
        if cid.startswith("hw-profile-"):
            continue
        meta = card.get("v2_meta") or {}
        if meta.get("quarantined"):
            evo_rejected[cid] = "hard3_quarantined"
            continue
        if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
            evo_rejected[cid] = "arch_scope_mismatch"
            continue
        if loto and task_id in set(meta.get("source_tasks") or []):
            evo_rejected[cid] = "hard3_loto_self"
            continue
        c_levels = set(meta.get("level_scope") or [])
        sp = float(meta.get("verified_speedup") or 0.0)
        if sp < V26_MIN_ADMIT_SPEEDUP:
            evo_rejected[cid] = "hard3_low_verified_speedup"
            continue

        # Hard-1: Fine-grained compute_topology & recurrent isolation
        c_tops, c_subs = _infer_card_topologies_and_subtypes(cid, card)
        if "recurrent_seq" in t_tops and "recurrent_seq" not in c_tops:
            evo_rejected[cid] = "hard1_recurrent_vs_gemm"
            continue
        if c_tops and not set(c_tops).issubset(t_tops):
            evo_rejected[cid] = f"hard1_topology_mismatch({','.join(c_tops)}!={','.join(sorted(t_tops))})"
            continue

        # Hard-2: Prerequisite family & subtype subset gate (norm subtype, avgpool vs maxpool, 2d vs 3d, grouped conv)
        req_fams = set(meta.get("required_families") or []) - {"general_triton"}
        if req_fams and not req_fams.issubset(t_fams):
            evo_rejected[cid] = "hard2_required_families"
            continue
        if c_subs and not set(c_subs).issubset(t_subs):
            evo_rejected[cid] = f"hard2_subtype_mismatch({','.join(c_subs)}!={','.join(sorted(t_subs))})"
            continue

        c_fams = set(meta.get("op_families") or [])
        c_spec = c_fams - {"general_triton"} - NORM_SUBTYPE_FAMILIES
        t_spec = t_fams - {"general_triton"} - NORM_SUBTYPE_FAMILIES
        overlap = c_spec & t_spec
        if "pooling" in t_fams and not (t_fams & {"matmul_fusion", "conv_fusion"}):
            overlap = overlap - {"reduction", "row_reduction", "strided_reduction", "value_reduction", "index_reduction"}
        if not overlap:
            evo_rejected[cid] = "no_specific_family_overlap"
            continue
        precision = float(len(overlap)) / float(max(1, len(c_spec)))
        recall = float(len(overlap)) / float(max(1, len(t_spec)))
        if precision < V26_MIN_EVO_PRECISION:
            evo_rejected[cid] = f"hard3_low_precision({precision:.2f})"
            continue

        # Non-redundancy check against preserved human static cards [H1, H2]
        if any(
            _hybrid_card_similarity(cid, card, hid, human_cards[hid]) >= V26_HYBRID_DEDUP_STATIC
            for hid in static_ids if hid in human_cards
        ):
            evo_rejected[cid] = "hard3_redundant_with_static_anchor"
            continue

        f1_chain = (2.0 * precision * recall) / max(1e-9, precision + recall)
        sp_bonus = min(1.0, math.log(max(1.0, sp)) / math.log(2.0))
        bound_match = 1.0 if (infer_card_layer(card) == "microarch_schedule") == (task_info.get("bound") == "COMPUTE") else 0.6
        s_geom = 0.6 * sp_bonus + 0.4 * bound_match
        cb = meta.get("cb_stats") or {}
        lcb10 = float(cb["lcb10"]) if "lcb10" in cb else _beta_quantile(1.0, 1.0, 0.10)
        level_bonus = 0.15 if (not c_levels or level_tag in c_levels) else 0.0
        score = 3.5 * f1_chain + 1.5 * s_geom + 0.5 * lcb10 + level_bonus
        if score < V26_MIN_EVO_SCORE:
            evo_rejected[cid] = f"soft_below_threshold({score:.2f})"
            continue
        evo_scored.append((score, cid))

    evo_scored.sort(key=lambda x: (-x[0], x[1]))
    best_evo = evo_scored[0][1] if evo_scored else None
    chosen = list(static_ids) + ([best_evo] if best_evo and best_evo not in static_ids else [])
    return chosen, {
        "task_info": task_info,
        "v26_selector": True,
        "static_selected_ids": list(static_ids),
        "eligible_candidates": len(static_ids) + len(evo_scored),
        "evo_candidates_scored": len(evo_scored),
        "evo_selected_id": best_evo,
        "evo_rejected_reasons": evo_rejected,
        "selected_ids": chosen,
        "abstain_ep1": len(chosen) == 0,
    }


def build_v23_symptom_playbook(
    raw_cards: dict[str, Any],
    task_info: dict[str, Any],
    hw_scope: str,
    *,
    loto: bool = True,
) -> dict[str, Any]:
    """Universal 250-task AST-driven symptom playbook (replaces legacy 17-task ev22 lookup).

    Crucial P0 fixes:
      - Uses `task_info["op_families"]`, `task_info["bound"]`, and `task_info["level"]`
        directly instead of the old 17-task `V22_TASK_FAMILIES` dict.
      - NEVER injects pure-Triton "ban all PyTorch" rules into L3 fusion tasks.
    """
    task_id = str(task_info.get("task_id") or "")
    level_tag = str(task_info.get("level") or "L1")
    t_fams = set(task_info.get("op_families") or [])
    bound = str(task_info.get("bound") or "MEM")
    hc = hw_constants_summary_v23(hw_scope)
    hw = get_hw_spec_v23(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}

    def _pick(role_filter: set[str], limit: int = 2) -> list[dict[str, Any]]:
        out: list[tuple[float, str, dict[str, Any]]] = []
        for cid, card in raw_cards.items():
            if cid.startswith("hw-profile-"):
                continue
            meta = card.get("v2_meta") or {}
            if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
                continue
            if loto and task_id in set(meta.get("source_tasks") or []):
                continue
            c_levels = set(meta.get("level_scope") or [])
            if c_levels and level_tag not in c_levels:
                continue
            if role_filter and str(meta.get("role") or "") not in role_filter:
                continue
            req_fams = set(meta.get("required_families") or []) - {"general_triton"}
            if req_fams and not req_fams.issubset(t_fams):
                continue
            c_fams = set(meta.get("op_families") or [])
            c_spec = c_fams - {"general_triton"} - NORM_SUBTYPE_FAMILIES
            t_spec = t_fams - {"general_triton"} - NORM_SUBTYPE_FAMILIES
            overlap = c_spec & t_spec
            if not overlap:
                continue
            precision = float(len(overlap)) / float(max(1, len(c_spec)))
            recall = float(len(overlap)) / float(max(1, len(t_spec)))
            score = 3.2 * precision + 1.8 * recall + 0.4 * float(min(2, len(overlap))) + float(meta.get("priority") or 5) * 0.08
            c2 = render_card_for_hw_v23(ev21._reframe_advisory(card), hw_scope)
            out.append((score, cid, {"id": cid, "title": c2.get("title", ""), "summary": c2.get("summary", ""), "body": c2.get("body", "")[:1400]}))
        out.sort(key=lambda x: (-x[0], x[1]))
        return [x[2] for x in out[:limit]]

    if level_tag == "L3":
        hg_card = {
            "id": "v23-symptom-l3-fusion-contract",
            "title": "L3 Verified Fusion & Stride/FP32 Contract",
            "summary": "L3 allows non-bottleneck PyTorch ops, but custom @triton.jit kernels must execute on the canonical path with IEEE FP32 and stride-safe non-contiguous handling.",
            "body": (
                "For L3 models: (1) ensure at least one genuine `@triton.jit` kernel launches on the timed canonical forward path "
                "targeting the dominant bottleneck (fused conv+bias+act, linear+epilogue, or norm+act); "
                "(2) always use `tl.dot(..., input_precision='ieee')` and pure FP32 (no FP16/BF16/INT8/TF32); "
                "(3) handle arbitrary input strides (never assume contiguous slices without handling strides or explicit `.contiguous()` inside the custom wrapper)."
            ),
        }
    else:
        hg_card = {
            "id": "v23-symptom-l12-pure-triton-contract",
            "title": "L1/L2 Pure-Triton IEEE FP32 & Stride Safety",
            "summary": "Replace ALL PyTorch compute ops with `@triton.jit`, enforce `input_precision='ieee'`, and use explicit strides.",
            "body": (
                "For L1/L2 pure-Triton tasks: (1) eliminate all PyTorch compute calls (no torch.matmul/F.conv2d/torch.sum/etc.); "
                "(2) use `tl.dot(..., input_precision='ieee')` with pure FP32 accumulators (no FP16/BF16/INT8/TF32, no @triton.autotune); "
                "(3) index inputs using `tensor.stride(d)` so non-contiguous OOD slices match reference identically."
            ),
        }

    num_card = {
        "id": "v23-symptom-numerical-fp32-stability",
        "title": "FP32 Adversarial Numerical Stability & Exact Reductions",
        "summary": "Keep reductions/accumulators in FP32 with max-shift/Welford stability and handle extreme magnitudes cleanly.",
        "body": (
            "If numerical checks fail on outlier/impulse/non-contiguous inputs: "
            "(1) accumulate reductions and dot products strictly in `tl.float32` (`input_precision='ieee'`); "
            "(2) subtract row max before `tl.exp`, use Welford or two-pass centered variance for norm layers; "
            "(3) check boundary masks and stride calculations on odd/non-power-of-two/non-contiguous shapes."
        ),
    }

    if bound == "COMPUTE":
        slow_default = {
            "id": "v23-symptom-compute-bound-tiling",
            "title": f"Compute-Bound Tile/L2 Tuning ({hc['gpu_name']})",
            "summary": f"Target >= {2 * hc['SM']} CTAs, tile working set <= {round(hc['L2_MIB']*0.5, 1)} MiB L2, fuse epilogues in registers.",
            "body": (
                f"Target GPU: SM={hc['SM']}, L2={hc['L2_MIB']} MiB, AI_RIDGE={hc['AI_RIDGE']} FLOP/B, MAX_SMEM={hc['MAX_SMEM_KIB']} KiB. "
                "Fuse bias/activation/residual epilogues directly in registers before storing, use grouped L2 CTA swizzling "
                "for GEMM/Conv, and test split-K when output tile count < 2*SM."
            ),
        }
    else:
        slow_default = {
            "id": "v23-symptom-mem-bound-coalescing",
            "title": f"Memory-Bound Fusion & Coalescing ({hc['gpu_name']})",
            "summary": f"Eliminate intermediate HBM round-trips and maximize {hc['VEC_FP32']}-wide FP32 coalesced loads across >= {2 * hc['SM']} CTAs.",
            "body": (
                f"Target GPU: SM={hc['SM']}, HBM={hc['HBM_GBPS']} GB/s, VEC_FP32={hc['VEC_FP32']}. "
                "Fuse multi-pass elementwise/reduction/norm chains into a single pass, align inner-dimension loads for coalescing, "
                "and avoid redundant HBM reads/writes."
            ),
        }

    matched_tech = _pick({"technique", "anti_strategy", "anti-strategy"}, limit=2)
    matched_anti = _pick({"anti_strategy", "anti-strategy", "symptom"}, limit=1)
    return {
        "schema": "v2.3_playbook",
        "task_id": task_id,
        "level": level_tag,
        "op_families": sorted(t_fams),
        "bound": bound,
        "hw_scope": hw_scope,
        "buckets": {
            "hardgate_reject": [hg_card] + matched_anti[:1],
            "numerical_fail": [num_card] + matched_anti[:1],
            "slow_or_stalled": (matched_tech if matched_tech else [slow_default]),
        },
    }


def _v24_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9_]+", (text or "").lower())
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS_V24}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _infer_required_families(
    title: str,
    summary: str,
    body: str,
    raw_req: list[Any] | None,
    fams: list[str],
    task_fams: list[str] | None = None,
) -> list[str]:
    """Infer minimal prerequisite operator families required on a target task before a card may activate.

    v2.5_hardened fix: validates `raw_req` and detectors against `set(task_fams) | set(fams)` (NOT narrowed `fams`
    alone!) so e.g. a GEMM+BN card whose LLM `op_families=['gemm_epilogue','normalization']` NEVER silently drops
    `matmul_fusion` from `required_families`, and distinguishes BatchNorm vs LayerNorm/GroupNorm/InstanceNorm/RMSNorm!
    """
    fam_set = set(fams) - {"general_triton"}
    allowed_space = (set(task_fams or []) | fam_set) - {"general_triton"}
    req = {str(x).strip() for x in (raw_req or []) if str(x).strip()} & allowed_space
    ts = f"{title}\n{summary}".lower()
    ts_body = f"{title}\n{summary}\n{body}".lower()
    if "normalization" in allowed_space and re.search(
        r"\b(batchnorm(?:1d|2d|3d)?|batch_norm|bn|layernorm|layer_norm|groupnorm|group_norm|instancenorm(?:1d|2d|3d)?|instance_norm|rmsnorm|rms_norm)\b",
        ts,
    ):
        req.add("normalization")
    if "batchnorm" in allowed_space and re.search(r"\b(batchnorm(?:1d|2d|3d)?|batch_norm|bn|running_mean|running_var)\b", ts_body):
        req.add("batchnorm")
        req.add("normalization")
    if "layernorm" in allowed_space and re.search(r"\b(layernorm|layer_norm)\b", ts_body):
        req.add("layernorm")
        req.add("normalization")
    if "groupnorm" in allowed_space and re.search(r"\b(groupnorm|group_norm)\b", ts_body):
        req.add("groupnorm")
        req.add("normalization")
    if "instancenorm" in allowed_space and re.search(r"\b(instancenorm(?:1d|2d|3d)?|instance_norm)\b", ts_body):
        req.add("instancenorm")
        req.add("normalization")
    if "rmsnorm" in allowed_space and re.search(r"\b(rmsnorm|rms_norm)\b", ts_body):
        req.add("rmsnorm")
        req.add("normalization")
    if "conv_fusion" in allowed_space and re.search(
        r"\b(conv(?:1d|2d|3d)?|convtranspose(?:1d|2d|3d)?|conv_transpose(?:1d|2d|3d)?|im2col|convolution)\b",
        ts,
    ):
        req.add("conv_fusion")
    if "softmax" in allowed_space and re.search(r"\b(softmax|log_softmax|cross_entropy)\b", ts):
        req.add("softmax")
    if "attention" in allowed_space and re.search(r"\b(attention|qkv|flash)\b", ts):
        req.add("attention")
    if ("matmul_fusion" in allowed_space or "gemm_epilogue" in allowed_space) and (
        "gemm_epilogue" in fam_set or re.search(r"\b(gemm|matmul|linear|bmm|tl\.dot)\b", ts)
    ):
        if "matmul_fusion" in allowed_space:
            req.add("matmul_fusion")
        elif "gemm_epilogue" in allowed_space:
            req.add("gemm_epilogue")
    if "pooling" in allowed_space and re.search(r"\b(maxpool(?:1d|2d|3d)?|avgpool(?:1d|2d|3d)?|adaptive(?:avg|max)pool(?:1d|2d|3d)?|pool(?:ing)?)\b", ts):
        req.add("pooling")
    if not req and len(fam_set) == 1:
        req = set(fam_set)
    return sorted(req)


def _prune_training_only_branches_and_extract_eval_trace(cand_src: str) -> dict[str, Any]:
    """AST-analyze promoted kernel to isolate `@triton.jit` kernels actually reachable under `model.eval()`."""
    try:
        tree = ast.parse(cand_src)
    except SyntaxError:
        return {
            "eval_kernels": [],
            "dead_training_kernels": [],
            "model_new_src": cand_src[-4000:],
            "executed_kernels_src": cand_src[:7500],
        }

    lines = cand_src.splitlines()
    jit_funcs: dict[str, str] = {}
    helper_funcs: dict[str, ast.FunctionDef] = {}
    model_cls: ast.ClassDef | None = None

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            is_jit = any("jit" in (ast.unparse(d) if hasattr(ast, "unparse") else "") for d in node.decorator_list)
            s_ln = max(0, (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1)
            e_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
            seg = "\n".join(lines[s_ln:e_ln])
            if is_jit:
                jit_funcs[node.name] = seg
            else:
                helper_funcs[node.name] = node
        elif isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            model_cls = node

    def _is_self_training_cond(test: ast.AST, alias_map: dict[str, bool] | None = None) -> tuple[bool, bool]:
        # Returns (matched, truth_value_under_eval) where self.training == False under model.eval()
        amap = alias_map or {}
        if isinstance(test, ast.Attribute) and test.attr == "training":
            return True, False
        if isinstance(test, ast.Name) and test.id in amap:
            return True, amap[test.id]
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            m, val = _is_self_training_cond(test.operand, amap)
            if m:
                return True, (not val)
        if isinstance(test, ast.BoolOp):
            evals = [_is_self_training_cond(v, amap) for v in test.values]
            if isinstance(test.op, ast.And):
                if any(m and (not v) for m, v in evals):
                    return True, False
                if all(m and v for m, v in evals):
                    return True, True
            elif isinstance(test.op, ast.Or):
                if any(m and v for m, v in evals):
                    return True, True
                if all(m and (not v) for m, v in evals):
                    return True, False
        return False, False

    def _walk_eval_only(node: ast.AST, out: set[str], alias_map: dict[str, bool] | None = None) -> None:
        amap = dict(alias_map or {})
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Fresh local boolean alias scope per function body
            local_map: dict[str, bool] = {}
            for st in node.body:
                _walk_eval_only(st, out, local_map)
            return
        if isinstance(node, ast.Assign):
            m, val = _is_self_training_cond(node.value, amap)
            if m and alias_map is not None:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        alias_map[tgt.id] = val
            elif alias_map is not None:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in alias_map:
                        alias_map.pop(tgt.id, None)
            _walk_eval_only(node.value, out, alias_map)
            return
        if isinstance(node, ast.If):
            matched, val_in_eval = _is_self_training_cond(node.test, amap)
            if matched:
                for child in (node.body if val_in_eval else node.orelse):
                    _walk_eval_only(child, out, alias_map)
                return
        if isinstance(node, ast.IfExp):
            matched, val_in_eval = _is_self_training_cond(node.test, amap)
            if matched:
                _walk_eval_only(node.body if val_in_eval else node.orelse, out, alias_map)
                return
        if isinstance(node, ast.Name):
            out.add(node.id)
        for child in ast.iter_child_nodes(node):
            _walk_eval_only(child, out, alias_map)

    all_refs: set[str] = set()
    eval_refs: set[str] = set()
    model_new_src = ""
    if model_cls is not None:
        s_ln = max(0, model_cls.lineno - 1)
        e_ln = int(getattr(model_cls, "end_lineno", len(lines)) or len(lines))
        model_new_src = "\n".join(lines[s_ln:e_ln])
        for sub in ast.walk(model_cls):
            if isinstance(sub, ast.Name):
                all_refs.add(sub.id)
        _walk_eval_only(model_cls, eval_refs)
        # Expand 2 hops through Python wrapper helpers
        for _ in range(2):
            for hname, hnode in helper_funcs.items():
                if hname in all_refs:
                    for sub in ast.walk(hnode):
                        if isinstance(sub, ast.Name):
                            all_refs.add(sub.id)
                if hname in eval_refs:
                    _walk_eval_only(hnode, eval_refs)

    if jit_funcs:
        eval_kernels = [k for k in jit_funcs if k in eval_refs] or list(jit_funcs.keys())
        dead_train = [k for k in jit_funcs if (k not in eval_kernels)]
        exec_src = "\n\n".join(jit_funcs[k] for k in eval_kernels)
    else:
        eval_kernels = []
        dead_train = []
        exec_src = cand_src[:7500]

    return {
        "eval_kernels": eval_kernels,
        "dead_training_kernels": dead_train,
        "model_new_src": model_new_src[:4500] if model_new_src else cand_src[-4000:],
        "executed_kernels_src": exec_src[:8500],
    }


def build_trace_grounded_v25_digest(
    run_dir: Path,
    task_id: str,
    strict_audit: dict[str, Any] | None = None,
    max_chars: int = 14500,
) -> dict[str, Any]:
    """v2.5 Trace-Grounded High-SNR Digest: eliminates Dead-Branch Attribution Hallucination (`L2_P41` bug).

    Explicitly extracts `ModelNew` + ONLY `@triton.jit` kernels reachable under `model.eval()` (`self.training == False`),
    tags dead `.train()`-only kernels so the distiller never credits unexecuted training branches, and attaches exact
    `canonical_triton_launches` & latency evidence from `strict_audit`.
    """
    base = ev22.build_high_snr_digest(run_dir, task_id, max_chars=max_chars)
    tdir = run_dir / task_id
    prom_py = tdir / "strict_kb250_audit/promoted_kernel.py"
    ws_py = tdir / "workspace/kernel.py"
    cand_path = prom_py if prom_py.is_file() else ws_py
    cand_src = cand_path.read_text(encoding="utf-8", errors="replace") if cand_path.is_file() else ""
    trace = _prune_training_only_branches_and_extract_eval_trace(cand_src) if cand_src else {
        "eval_kernels": [], "dead_training_kernels": [], "model_new_src": "", "executed_kernels_src": "",
    }
    sa = strict_audit or {}
    digest_obj = {
        "task_id": task_id,
        "execution_contract": "BENCHMARK TIMED STRICTLY IN INFERENCE MODE: model.eval() (self.training == False)!",
        "verified_speedup_vs_eager": sa.get("speedup_eager"),
        "reference_ms": sa.get("reference_ms"),
        "candidate_ms": sa.get("candidate_ms"),
        "canonical_triton_launches_per_forward": sa.get("canonical_triton_launches"),
        "eval_executed_triton_kernels": trace["eval_kernels"],
        "dead_unexecuted_training_kernels_DO_NOT_DISTILL": trace["dead_training_kernels"],
        "reference_excerpt": base.get("reference_excerpt", ""),
        "ncu_profiles": base.get("ncu_profiles", []),
        "model_new_class_source": trace["model_new_src"],
        "eval_executed_triton_kernels_source": trace["executed_kernels_src"],
    }
    raw = json.dumps(digest_obj, ensure_ascii=False)
    if len(raw) > max_chars and digest_obj["eval_executed_triton_kernels_source"]:
        trim = max(2500, len(digest_obj["eval_executed_triton_kernels_source"]) - (len(raw) - max_chars) - 200)
        digest_obj["eval_executed_triton_kernels_source"] = digest_obj["eval_executed_triton_kernels_source"][:trim]
    return digest_obj
def _is_hardgate_boilerplate_only(title: str, summary: str, body: str) -> bool:
    """Return True if a candidate card is merely restating HardGate contract rules without real optimization substance."""
    full = f"{title}\n{summary}\n{body}"
    has_substance = bool(OPTIMIZATION_SUBSTANCE_RE.search(full))
    if not has_substance:
        return True
    # Even if a substance word appears incidentally, reject if title+summary is purely HardGate compliance boilerplate
    ts = f"{title}\n{summary}"
    if HARDGATE_BOILERPLATE_RE.search(ts) and not OPTIMIZATION_SUBSTANCE_RE.search(ts):
        return True
    return False


def _source_rejection(task_info: dict[str, Any], audit: dict[str, Any], min_speedup: float) -> str | None:
    """Use the same eligibility contract before calling the LLM and at wave commit."""
    tid = task_info.get("task_id")
    level = task_info.get("level")
    if not isinstance(tid, str) or level not in ("L1", "L2", "L3") or not tid.startswith(level + "_"):
        return "invalid_source_identity"
    if audit.get("task_id") != tid:
        return "audit_task_mismatch"
    if tid in KB250_EXCLUDED_TASKS or audit.get("benchmark_excluded"):
        return "degenerate_reference"
    if audit.get("contract_id") != FINAL_AUDIT_CONTRACT or audit.get("mode") != "final":
        return "unverified_audit_version"
    if not all(audit.get(k) is True for k in ("valid", "all_pass", "strict_correct", "adv_6dist_passed")):
        return "strict_audit_failed"
    launches = audit.get("canonical_triton_launches")
    if type(launches) is not int or launches < 1 or audit.get("execution_verified") is not True:
        return "missing_canonical_execution"
    replay = audit.get("replay")
    if (not isinstance(replay, dict) or replay.get("passed") is not True
            or type(replay.get("triton_launches")) is not int or replay["triton_launches"] < 1):
        return "missing_replay_execution"
    n = audit.get("adv_cases_executed")
    if type(n) is not int or n < 1 or audit.get("adv_cases_passed") != n:
        return "unverified_adversarial_cases"
    speedup = audit.get("speedup_eager")
    if type(speedup) not in (float, int) or not math.isfinite(speedup) or speedup <= min_speedup:
        return "insufficient_speedup"
    if level == "L3":
        gate = audit.get("l3_fusion_gate")
        if not isinstance(gate, dict) or gate.get("l3_fusion_verified") is not True:
            return "missing_l3_fusion"
    return None


_PENDING_AUDIT_FIELDS = (
    "contract_id", "task_id", "mode", "valid", "all_pass", "strict_correct", "adv_6dist_passed",
    "adv_cases_executed", "adv_cases_skipped", "adv_cases_passed", "benchmark_excluded",
    "canonical_triton_launches", "canonical_launch_backend", "canonical_kernel_names",
    "execution_verified", "replay", "speedup_eager", "l3_fusion_gate",
    "eval_executed_kernels", "dead_training_kernels",
)


def validate_and_admit_v24_cards(
    candidates: list[dict[str, Any]],
    static_bank: dict[str, Any],
    evo_bank: dict[str, Any],
    task_info: dict[str, Any],
    strict_audit: dict[str, Any],
    *,
    hw_scope: str = "nvidia/ampere/a30",
    min_speedup: float = 1.02,
    max_cards_per_task: int = 1,
    dedup_threshold: float = 0.50,
    v26_mode: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """v2.4 Clean 3-Gate Counterfactual Card Admission (0-1 card/task, zero fake padding, joint dedup).

    Fixes every P0 Experience v2.3 flaw:
      1. Uses `task_info["op_families"]` & `task_info["level"]` (NEVER legacy 17-task GEMM fallback).
      2. Requires `strict_correct == True` (AST v3.3 + canonical + OOD + all 6 adversarial distributions)
         AND verified speedup `> min_speedup` (`1.02x`, plus `l3_fusion_verified` on L3).
      3. Rejects HardGate contract boilerplate, low-precision smuggling, and forbidden fallbacks.
      4. NEVER auto-appends fake `>= 2*SM / <= 0.5*L2_BYTES` padding!
      5. Joint deduplication against BOTH `static_bank` (47 human cards -> reject dup) AND
         `evo_bank` (online cards -> merge confirmation without duplication).
    """
    task_id = str(task_info.get("task_id") or "")
    level_tag = str(task_info.get("level") or "L1")
    t_fams = [f for f in (task_info.get("op_families") or []) if f]
    if not t_fams:
        t_fams = ["general_triton"]

    prev_evo_cards = copy.deepcopy((evo_bank or {}).get("cards") or {})
    static_cards = (static_bank or {}).get("cards") or {}

    strict_ok = strict_audit.get("strict_correct") is True
    speedup = strict_audit.get("speedup_eager")
    eff_min_speedup = max(float(min_speedup), V26_MIN_ADMIT_SPEEDUP) if v26_mode else float(min_speedup)

    admitted: list[str] = []
    merged: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []

    reason = _source_rejection(task_info, strict_audit, eff_min_speedup)
    if reason:
        return (
            {
                "schema": 1,
                "v2_schema": "2.4",
                "round": int((evo_bank or {}).get("round") or 0),
                "cards": prev_evo_cards,
                "sources": (evo_bank or {}).get("sources") or {},
                "materials": (evo_bank or {}).get("materials") or {},
            },
            {
                "v24": True,
                "task_id": task_id,
                "level": level_tag,
                "op_families": t_fams,
                "strict_correct": strict_ok,
                "verified_speedup": speedup,
                "admitted": [],
                "merged": [],
                "rejected": [{"id": "task_gate1", "reason": f"gate1_{reason}"}],
                "total_evo_cards": len(prev_evo_cards),
            },
        )

    # Pre-tokenize static human bank for joint dedup
    static_index: list[tuple[str, set[str], set[str]]] = []
    for scid, scard in static_cards.items():
        if scid.startswith("hw-profile-"):
            continue
        smeta = scard.get("v2_meta") or {}
        sfams = set(smeta.get("op_families") or [])
        stoks = _v24_tokens(f"{scard.get('title', '')} {scard.get('summary', '')}")
        static_index.append((scid, sfams, stoks))

    accepted_this_task = 0
    for raw in (candidates or [])[:3]:
        if accepted_this_task >= max_cards_per_task:
            break
        if not isinstance(raw, dict):
            continue
        cid = re.sub(r"[^a-z0-9\-_]", "-", str(raw.get("id") or "").lower()).strip("-")[:64]
        title = ev21._strip_hardware_noise(str(raw.get("title") or "").strip())
        summary = ev21._strip_hardware_noise(str(raw.get("summary") or "").strip())
        body = ev21._strip_hardware_noise(str(raw.get("body") or "").strip())
        param_rule = ev21._strip_hardware_noise(str(raw.get("parametric_rule") or "").strip())
        if param_rule and param_rule not in body:
            body = f"{body}\nParametric rule: {param_rule}".strip()

        role = str(raw.get("role") or "technique").strip().lower()
        if role not in ("technique", "anti_strategy", "anti-strategy"):
            role = "technique"
        if role == "anti-strategy":
            role = "anti_strategy"

        if not cid or len(title) < 8 or len(summary) < 24 or len(body) < 60:
            rejected.append({"id": cid or "unnamed", "reason": "gate2_schema_too_short"})
            continue

        full_text = f"{cid}\n{title}\n{summary}\n{body}"
        if ev22.INT8_EMULATION_RE.search(full_text) or LOW_PREC_SMUGGLE_RE.search(full_text):
            rejected.append({"id": cid, "reason": "gate2_low_precision_or_autotune_violation"})
            continue
        if UNSTABLE_VARIANCE_RE.search(full_text):
            rejected.append({"id": cid, "reason": "gate2_unstable_single_pass_variance"})
            continue
        dead_kernels = [str(k).lower() for k in (strict_audit.get("dead_training_kernels") or []) if str(k)]
        if dead_kernels and any(dk in full_text.lower() for dk in dead_kernels):
            rejected.append({"id": cid, "reason": "gate2_dead_training_branch_attribution"})
            continue
        if any(bad in body or bad in summary for bad in ev22.FORBIDDEN_FALLBACK_SUBSTRINGS):
            rejected.append({"id": cid, "reason": "gate2_forbidden_fallback"})
            continue
        if _is_hardgate_boilerplate_only(title, summary, body):
            rejected.append({"id": cid, "reason": "gate2_hardgate_boilerplate_no_substance"})
            continue

        # Strictly intersect candidate op_families with AST-inferred task op_families (NEVER default to GEMM!)
        raw_fams = {str(x).strip() for x in (raw.get("op_families") or []) if str(x).strip()}
        fams = sorted((raw_fams & set(t_fams)) or set(t_fams))
        if fams == ["general_triton"]:
            rejected.append({"id": cid, "reason": "gate2_no_specific_op_family"})
            continue
        req_fams = _infer_required_families(title, summary, body, raw.get("required_families"), fams, task_fams=t_fams)
        # Keep op_families consistent with non-subtype prerequisite families so scoring & filtering always align
        fams = sorted((set(fams) | (set(req_fams) - NORM_SUBTYPE_FAMILIES)) & set(t_fams))

        cand_toks = _v24_tokens(f"{title} {summary}")
        cand_tops, cand_subs = _infer_card_topologies_and_subtypes(
            cid,
            {"title": title, "summary": summary, "body": body, "preconditions": raw.get("preconditions") or [],
             "v2_meta": {"op_families": fams, "required_families": req_fams}},
            task_info=task_info,
        )
        cand_probe = {
            "title": title, "summary": summary, "body": body,
            "v2_meta": {
                "op_families": fams, "required_families": req_fams,
                "compute_topologies": cand_tops, "required_subtypes": cand_subs,
            },
        }
        # Gate 3a: Joint dedup against static human wiki bank (47 cards)
        dup_static = None
        for scid, sfams, stoks in static_index:
            if v26_mode:
                if _hybrid_card_similarity(cid, cand_probe, scid, static_cards[scid]) >= V26_HYBRID_DEDUP_STATIC:
                    dup_static = scid
                    break
            elif _jaccard(cand_toks, stoks) >= dedup_threshold:
                dup_static = scid
                break
        if dup_static is not None:
            rejected.append({"id": cid, "reason": f"gate3_duplicate_of_human_wiki:{dup_static}"})
            continue

        # Gate 3b: Dedup / merge against existing online evo bank
        dup_evo = None
        for ecid, ecard in prev_evo_cards.items():
            emeta = ecard.get("v2_meta") or {}
            efams = set(emeta.get("op_families") or [])
            if not (efams & set(fams)):
                continue
            if v26_mode:
                if _hybrid_card_similarity(cid, cand_probe, ecid, ecard) >= V26_HYBRID_DEDUP_EVO:
                    dup_evo = ecid
                    break
            else:
                etoks = _v24_tokens(f"{ecard.get('title', '')} {ecard.get('summary', '')}")
                if _jaccard(cand_toks, etoks) >= dedup_threshold:
                    dup_evo = ecid
                    break

        max_c_len = V26_MAX_COND_CHARS if v26_mode else 300
        max_c_cnt = V26_MAX_COND_ITEMS if v26_mode else 4
        preconds = [_clip_clean_text(str(x), max_c_len) for x in (raw.get("preconditions") or []) if str(x).strip()][:max_c_cnt]
        stops = [_clip_clean_text(str(x), max_c_len) for x in (raw.get("stop_conditions") or []) if str(x).strip()][:max_c_cnt]

        if dup_evo is not None:
            ex = prev_evo_cards[dup_evo]
            ex["version"] = int(ex.get("version") or 1) + 1
            ex.setdefault("id", dup_evo)
            em = ex.setdefault("v2_meta", {})
            em["source_tasks"] = sorted(set(em.get("source_tasks") or []) | {task_id})
            em["level_scope"] = sorted(set(em.get("level_scope") or []) | {level_tag})
            em["confirmations"] = int(em.get("confirmations") or 1) + 1
            em["verified_speedup"] = round(max(float(em.get("verified_speedup") or 1.0), float(speedup)), 4)
            if not v26_mode and summary not in ex.get("body", ""):
                ex["body"] = (ex.get("body", "").rstrip() + f"\n\n[Confirmed on {task_id} ({float(speedup):.3f}x)]: {summary}")[:3200]
            merged.append({"from": cid, "into": dup_evo})
            accepted_this_task += 1
        else:
            final_id = cid if cid not in prev_evo_cards else f"{cid}-{task_id.lower()}"
            t_cap = V26_MAX_TITLE_CHARS if v26_mode else 180
            s_cap = V26_MAX_SUMMARY_CHARS if v26_mode else 600
            b_cap = V26_MAX_BODY_RAW_CHARS if v26_mode else 2400
            norm = {
                "id": final_id,
                "version": 1,
                "title": _clip_clean_text(title, t_cap),
                "summary": _clip_clean_text(summary, s_cap),
                "body": _clip_clean_text(body, b_cap),
                "observations": [],
                "preconditions": preconds or [f"level={level_tag}; op_families={','.join(fams)}"][:max_c_cnt],
                "stop_conditions": stops or [f"Abandon if pure-FP32 strict check fails or speedup <= {eff_min_speedup:.2f}x."],
                "references": "",
                "v2_meta": {
                    "arch_scope": "nvidia/generic",
                    "role": role,
                    "op_families": fams,
                    "required_families": req_fams,
                    "compute_topologies": cand_tops,
                    "required_subtypes": cand_subs,
                    "level_scope": [level_tag],
                    "source_tasks": [task_id],
                    "confirmations": 1,
                    "priority": (8 if v26_mode else 7) if role == "technique" else 6,
                    "v24_distilled": True,
                    "v25_trace_grounded": True,
                    "v26_compact": bool(v26_mode),
                    "verified_speedup": round(float(speedup), 4),
                    "distilled_from_hw": hw_scope,
                    "admitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            }
            norm["v2_meta"]["card_layer"] = infer_card_layer(norm)
            prev_evo_cards[final_id] = norm
            admitted.append(final_id)
            accepted_this_task += 1
            if v26_mode and cand_tops:
                # Cap max 2 active online cards per (primary_topology, level) to prevent bank bloat
                ptop = cand_tops[0]
                same_top = [
                    (
                        float((c.get("v2_meta") or {}).get("verified_speedup") or 1.0),
                        int((c.get("v2_meta") or {}).get("confirmations") or 1),
                        k,
                    )
                    for k, c in prev_evo_cards.items()
                    if not (c.get("v2_meta") or {}).get("quarantined")
                    and ptop in ((c.get("v2_meta") or {}).get("compute_topologies") or [])
                    and level_tag in ((c.get("v2_meta") or {}).get("level_scope") or [])
                ]
                if len(same_top) > 2:
                    same_top.sort(key=lambda x: (-x[0], -x[1], x[2]))
                    for _, _, drop_k in same_top[2:]:
                        if drop_k != final_id:
                            prev_evo_cards.pop(drop_k, None)

    next_bank = {
        "schema": 1,
        "v2_schema": "2.6" if v26_mode else "2.4",
        "round": int((evo_bank or {}).get("round") or 0) + (1 if (admitted or merged) else 0),
        "cards": prev_evo_cards,
        "sources": (evo_bank or {}).get("sources") or {},
        "materials": (evo_bank or {}).get("materials") or {},
    }
    receipt = {
        "v24": True,
        "task_id": task_id,
        "level": level_tag,
        "op_families": t_fams,
        "strict_correct": strict_ok,
        "verified_speedup": round(float(speedup), 4),
        "admitted": admitted,
        "merged": merged,
        "rejected": rejected,
        "total_evo_cards": len(prev_evo_cards),
    }
    return next_bank, receipt


def _post_chat_completion_streaming(
    url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 32768,
    timeout: int = 360,
) -> tuple[str, str]:
    """SSE streaming distiller request preventing ds1214 32k reasoning truncation & idle socket timeouts."""
    import urllib.request

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer local-proxy",
            "X-Starmind-Session": f"distill_{int(time.time())}",
        },
        method="POST",
    )
    chunks: list[str] = []
    finish_reason = ""
    raw_lines: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln:
                continue
            raw_lines.append(ln)
            if not ln.startswith("data:"):
                continue
            data_s = ln[5:].strip()
            if data_s == "[DONE]":
                break
            try:
                ev = json.loads(data_s)
            except ValueError:
                continue
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or ch.get("message") or {}
                txt = delta.get("content")
                if isinstance(txt, str) and txt:
                    chunks.append(txt)
                if ch.get("finish_reason"):
                    finish_reason = str(ch["finish_reason"])
    if not chunks and raw_lines:
        joined = "\n".join(raw_lines)
        if joined.lstrip().startswith("{"):
            obj = json.loads(joined)
            msg = ((obj.get("choices") or [{}])[0].get("message") or {})
            return str(msg.get("content") or ""), str((obj.get("choices") or [{}])[0].get("finish_reason") or "")
    return "".join(chunks), finish_reason


def _call_deepseek_v24_distiller(
    digest_obj: dict[str, Any],
    task_info: dict[str, Any],
    verified_speedup: float,
    hw_scope: str,
    *,
    v26_mode: bool = False,
) -> list[dict[str, Any]]:
    hc = hw_constants_summary_v23(hw_scope)
    level_tag = task_info["level"]
    fams = task_info["op_families"]
    eval_kernels = digest_obj.get("eval_executed_triton_kernels") or []
    dead_kernels = digest_obj.get("dead_unexecuted_training_kernels_DO_NOT_DISTILL") or []
    concise_rule = (
        "6. ULTRA-COMPACT v2.6 CARD BUDGET: `title` <= 85 chars, `summary` <= 165 chars (complete sentence), `body` <= 300 chars "
        "(<= 50 words, dense actionable formula/tile rule only), `parametric_rule` <= 150 chars, `preconditions` <= 2 short items, `stop_conditions` <= 2 short items. "
        "Keep internal reasoning brief (<4000 tokens) and output ONLY one raw valid JSON object with no markdown fences.\n\n"
        if v26_mode
        else "6. Keep the JSON concise (`body` <= 250 words) and output ONLY one raw valid JSON object with no markdown fences.\n\n"
    )
    prompt = (
        "You are a senior GPU kernel systems researcher distilling Experience v2.5 trace-grounded cards.\n"
        f"Source task: {task_info['task_id']} (level={level_tag}, allowed_op_families={fams}, verified_speedup={verified_speedup:.3f}x) "
        f"on {hc['gpu_name']} ({hw_scope}).\n"
        "CRITICAL RUNTIME FACT: The benchmark ran STRICTLY under `model.eval()` (`self.training == False`).\n"
        f"Executed `@triton.jit` kernels on the timed `model.eval()` path: {eval_kernels}.\n"
        f"Dead/unexecuted `.train()`-only kernels (NEVER credit or describe these!): {dead_kernels}.\n"
        "Decide whether the EXECUTED `model.eval()` path contains ONE genuinely novel, transferable algorithmic or "
        "microarchitectural Triton optimization insight that CAUSED the speedup (>1.02x).\n"
        "Output STRICT JSON with AT MOST 1 card (`0` or `1` card). Return `{\"cards\": []}` if nothing genuinely novel happened!\n"
        'Schema: {"cards": [{"id": "short-kebab-id", "title": "...", "summary": "...", '
        '"role": "technique|anti_strategy", '
        '"op_families": ["<pick ONLY 1-2 specific families from allowed_op_families that this technique actually targets>"], '
        '"required_families": ["<1-2 strict prerequisite families from op_families that a target task MUST contain before this card activates>"], '
        '"preconditions": ["..."], "stop_conditions": ["..."], '
        '"parametric_rule": "express tile/fusion/memory rule in terms of SM, L2, HBM, MAX_SMEM, VEC, AI_RIDGE when applicable", '
        '"body": "..."}]}\n'
        "STRICT REJECTION RULES:\n"
        "1. NEVER describe or credit dead `self.training` branches or kernels listed in `dead_unexecuted_training_kernels_DO_NOT_DISTILL`.\n"
        "2. NEVER recommend numerically unstable single-pass uncentered variance `E[x^2] - E[x]^2` / `sum(y*y) - mean^2` (always use Welford or centered two-pass `(x - mean)^2`).\n"
        "3. Do NOT copy all allowed_op_families blindly! Include ONLY the 1-2 families essential to the optimization, and set `required_families` strictly (e.g., if the card fuses BatchNorm/LayerNorm, `required_families` MUST include `normalization`).\n"
        "4. Return `{\"cards\": []}` if the only lesson is basic HardGate compliance (`allow_tf32=False`, `input_precision='ieee'`, no `@triton.autotune`, no PyTorch fallback).\n"
        "5. NEVER mention FP16/BF16/INT8/FP8/TF32-enabled tricks, `@triton.autotune`, PyTorch fallback calls, or hardcoded ms/us timings.\n"
        + concise_rule
        + f"Digest:\n{json.dumps(digest_obj, ensure_ascii=False)}"
    )
    last_err: Exception | None = None
    for attempt_idx in range(2):
        try:
            call_prompt = (
                "IMPORTANT: Think in under 1500 tokens and immediately emit the raw JSON object.\n" + prompt
                if (v26_mode and attempt_idx == 1)
                else prompt
            )
            if v26_mode:
                content, finish_reason = _post_chat_completion_streaming(
                    "http://127.0.0.1:18724/v1/chat/completions",
                    "deepseek-v4.1-flash-1214",
                    call_prompt,
                    max_tokens=32768,
                    timeout=360,
                )
                if not content.strip() and finish_reason == "length":
                    raise ValueError("Distiller reasoning truncated at 32768 tokens before JSON content")
            else:
                content = ev22._post_chat_completion(
                    "http://127.0.0.1:18724/v1/chat/completions",
                    "deepseek-flash",
                    call_prompt,
                    max_tokens=16384,
                    timeout=180,
                )
            parsed = ev22._extract_json_object(content)
            cards = parsed.get("cards") or []
            return cards[:1] if isinstance(cards, list) else []
        except Exception as e:
            last_err = e
    assert last_err is not None
    raise last_err


def distill_v24_verified_cards(
    run_dir: Path,
    task_info: dict[str, Any],
    strict_audit: dict[str, Any],
    static_bank_path: Path,
    evo_bank_path: Path,
    *,
    pending_out_path: Path | None = None,
    hw_scope: str = "nvidia/ampere/a30",
    min_speedup: float = 1.02,
    v26_mode: bool = False,
) -> dict[str, Any]:
    """Run v2.4/v2.6 0-1 counterfactual distillation.

    If `pending_out_path` is provided (wave-synchronized protocol), writes validated
    candidate cards to `pending_out_path` WITHOUT mutating `evo_bank_path`, so all jobs in the
    current wave read an identical immutable snapshot and wave-end commit is 100% deterministic.
    """
    task_id = str(task_info["task_id"])
    static_bank = json.loads(static_bank_path.read_text(encoding="utf-8")) if static_bank_path.is_file() else {"cards": {}}
    evo_bank = json.loads(evo_bank_path.read_text(encoding="utf-8")) if evo_bank_path.is_file() else {"cards": {}}
    eff_min_speedup = max(float(min_speedup), V26_MIN_ADMIT_SPEEDUP) if v26_mode else float(min_speedup)

    speedup = strict_audit.get("speedup_eager")
    if _source_rejection(task_info, strict_audit, eff_min_speedup):
        _, receipt = validate_and_admit_v24_cards(
            [], static_bank, evo_bank, task_info, strict_audit,
            hw_scope=hw_scope, min_speedup=eff_min_speedup, v26_mode=v26_mode,
        )
        return receipt

    digest = build_trace_grounded_v25_digest(run_dir, task_id, strict_audit=strict_audit)
    strict_audit_with_trace = {
        **strict_audit,
        "eval_executed_kernels": digest.get("eval_executed_triton_kernels") or [],
        "dead_training_kernels": digest.get("dead_unexecuted_training_kernels_DO_NOT_DISTILL") or [],
    }
    raw_candidates = _call_deepseek_v24_distiller(digest, task_info, float(speedup), hw_scope, v26_mode=v26_mode)
    next_bank, receipt = validate_and_admit_v24_cards(
        raw_candidates,
        static_bank,
        evo_bank,
        task_info,
        strict_audit_with_trace,
        hw_scope=hw_scope,
        min_speedup=eff_min_speedup,
        v26_mode=v26_mode,
    )
    receipt["v26_mode"] = bool(v26_mode)
    receipt["raw_candidates_count"] = len(raw_candidates)
    receipt["eval_executed_kernels"] = strict_audit_with_trace["eval_executed_kernels"]
    receipt["dead_training_kernels"] = strict_audit_with_trace["dead_training_kernels"]

    if pending_out_path is not None:
        pending_out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task_id": task_id,
            "task_info": task_info,
            "v26_mode": bool(v26_mode),
            # Keep full precision at the speedup boundary; re-check all evidence at commit.
            "strict_audit_summary": {k: strict_audit_with_trace[k] for k in _PENDING_AUDIT_FIELDS
                                     if k in strict_audit_with_trace},
            "raw_candidates": raw_candidates,
            "preview_receipt": receipt,
        }
        tmp = pending_out_path.with_suffix(pending_out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(pending_out_path)
    else:
        tmp = evo_bank_path.with_suffix(evo_bank_path.suffix + ".tmp")
        tmp.write_text(json.dumps(next_bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(evo_bank_path)

    return receipt


def commit_v24_wave_bank(
    prev_evo_bank_path: Path,
    static_bank_path: Path,
    pending_dir: Path,
    next_evo_bank_path: Path,
    *,
    hw_scope: str = "nvidia/ampere/a30",
    min_speedup: float = 1.02,
    source_audits: dict[str, dict[str, Any]] | None = None,
    v26_mode: bool = False,
    wave_outcomes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically commit all pending distilled cards from a finished wave in sorted `task_id` order."""
    static_bank = json.loads(static_bank_path.read_text(encoding="utf-8")) if static_bank_path.is_file() else {"cards": {}}
    cur_bank = json.loads(prev_evo_bank_path.read_text(encoding="utf-8")) if prev_evo_bank_path.is_file() else {
        "schema": 1, "v2_schema": "2.6" if v26_mode else "2.4", "round": 0, "cards": {}, "sources": {}, "materials": {},
    }
    eff_min_speedup = max(float(min_speedup), V26_MIN_ADMIT_SPEEDUP) if v26_mode else float(min_speedup)
    admitted_all: list[dict[str, str]] = []
    merged_all: list[dict[str, str]] = []
    rejected_all: list[dict[str, str]] = []

    quarantined_now: list[dict[str, Any]] = []
    if v26_mode and wave_outcomes:
        quarantined_now = update_v26_card_quarantine(cur_bank.setdefault("cards", {}), wave_outcomes)

    if pending_dir.is_dir():
        for pf in sorted(pending_dir.glob("*.json"), key=lambda p: p.name):
            try:
                obj = json.loads(pf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rejected_all.append({"task_id": pf.stem, "reason": "invalid_pending_json"})
                continue
            tinfo = obj.get("task_info") if isinstance(obj, dict) else None
            saud = obj.get("strict_audit_summary") if isinstance(obj, dict) else None
            if (not isinstance(tinfo, dict) or not isinstance(saud, dict)
                    or pf.stem != obj.get("task_id") or pf.stem != tinfo.get("task_id")
                    or not isinstance(obj.get("raw_candidates"), list)):
                rejected_all.append({"task_id": pf.stem, "reason": "invalid_pending_evidence"})
                continue
            if source_audits is not None:
                source = source_audits.get(pf.stem)
                # No trust in legacy booleans. A cached worker's rounded summary can
                # only be completed by a matching, fully verified manifest audit.
                if not source or _source_rejection(tinfo, source, eff_min_speedup):
                    rejected_all.append({"task_id": pf.stem, "reason": "unverified_manifest_source"})
                    continue
                if "contract_id" not in saud:
                    if (saud.get("strict_correct") is not True
                            or saud.get("speedup_eager") != round(source["speedup_eager"], 4)):
                        rejected_all.append({"task_id": pf.stem, "reason": "legacy_summary_mismatch"})
                        continue
                elif any(saud.get(k) != source.get(k) for k in _PENDING_AUDIT_FIELDS
                         if k not in ("eval_executed_kernels", "dead_training_kernels")):
                    rejected_all.append({"task_id": pf.stem, "reason": "manifest_summary_mismatch"})
                    continue
                saud = {**saud, **source}
            cands = obj.get("raw_candidates") or []
            cur_bank, rec = validate_and_admit_v24_cards(
                cands, static_bank, cur_bank, tinfo, saud,
                hw_scope=hw_scope, min_speedup=eff_min_speedup, v26_mode=v26_mode,
            )
            for cid in rec.get("admitted") or []:
                admitted_all.append({"task_id": str(tinfo.get("task_id") or pf.stem), "card_id": cid})
            for m in rec.get("merged") or []:
                merged_all.append({"task_id": str(tinfo.get("task_id") or pf.stem), **m})
            for r in rec.get("rejected") or []:
                rejected_all.append({"task_id": str(tinfo.get("task_id") or pf.stem), **r})

    cur_bank["v2_schema"] = "2.6" if v26_mode else "2.4"
    cur_bank["committed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    next_evo_bank_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = next_evo_bank_path.with_suffix(next_evo_bank_path.suffix + ".tmp")
    tmp.write_text(json.dumps(cur_bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(next_evo_bank_path)

    return {
        "next_bank_path": str(next_evo_bank_path),
        "next_bank_sha256": _bank_file_sha256(next_evo_bank_path),
        "total_evo_cards": len(cur_bank.get("cards") or {}),
        "quarantined_cards": sum(1 for c in (cur_bank.get("cards") or {}).values() if (c.get("v2_meta") or {}).get("quarantined")),
        "newly_quarantined": quarantined_now,
        "admitted": admitted_all,
        "merged": merged_all,
        "rejected": rejected_all,
    }


def prepare_v23_arm_run(
    arm: str,
    task_id: str,
    run_id: str,
    *,
    ref_source: str,
    hw_scope: str = "nvidia/ampere/a30",
    human_bank_path: Path | None = None,
    self_evo_bank_path: Path | None = None,
    loto: bool = True,
    top_k: int = DEFAULT_TOP_K,
    max_dynamic_injections: int = DEFAULT_MAX_DYNAMIC_INJECTIONS,
    max_total_cards: int = DEFAULT_MAX_TOTAL_CARDS,
    out_dir: Path,
    v26_mode: bool = False,
) -> dict[str, Any]:
    """Prepare snapshot, playbook, and env receipt for KB250 arms (v2.3/v2.4/v2.5 + v2.6 Selected-Only 2+1)."""
    if arm not in V26_EXTENDED_ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {V26_EXTENDED_ARMS}")
    if arm == "WIKI_PLUS_EVO_V25":
        v26_mode = False
    out_dir.mkdir(parents=True, exist_ok=True)
    task_info = classify_task_ast(task_id, ref_source)

    if arm == "EXP_OFF":
        receipt = {
            "v23": True,
            "v24": True,
            "v26": bool(v26_mode),
            "arm": arm,
            "task_info": task_info,
            "effective_exp_mode": "off",
            "routing_mode": "off",
            "inject_ids": [],
            "dynamic_rescue_enabled": False,
        }
        (out_dir / f"{run_id}_v23_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"arm": arm, "effective_exp_mode": "off", "routing_mode": "off", "inject_ids": [], "receipt": receipt}

    is_static_or_evo_pair = arm in ("WIKI_STATIC", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25")
    bank_paths: list[Path] = []
    if arm in ("HUMAN_WIKI", "WIKI_STATIC"):
        if human_bank_path:
            bank_paths.append(human_bank_path)
    elif arm == "V23_SELF_EVO":
        if self_evo_bank_path:
            bank_paths.append(self_evo_bank_path)
    elif arm in ("V23_HYBRID", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25"):
        if human_bank_path:
            bank_paths.append(human_bank_path)
        if self_evo_bank_path:
            bank_paths.append(self_evo_bank_path)

    human_cards: dict[str, Any] = _merge_banks([human_bank_path]) if (human_bank_path and human_bank_path.is_file()) else {}
    evo_cards_dict: dict[str, Any] = {}
    if self_evo_bank_path and self_evo_bank_path.is_file():
        try:
            evo_cards_dict = dict(json.loads(self_evo_bank_path.read_text(encoding="utf-8")).get("cards") or {})
        except Exception:
            evo_cards_dict = {}
    evo_card_ids: set[str] = set(evo_cards_dict.keys())

    raw_cards = _merge_banks(bank_paths)
    if v26_mode and arm in ("WIKI_STATIC", "WIKI_PLUS_EVO"):
        selected_ids, sel_meta = select_v26_additive_cards(
            human_cards,
            evo_cards_dict if arm == "WIKI_PLUS_EVO" else {},
            task_info,
            hw_scope,
            loto=loto,
            static_top_k=top_k,
        )
    else:
        selected_ids, sel_meta = select_v23_cards(raw_cards, task_info, hw_scope, loto=loto, top_k=top_k)

    hw = get_hw_spec_v23(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}
    t_fams_set = set(task_info.get("op_families") or [])
    level_tag_now = str(task_info.get("level") or "")
    clean_snap_cards: dict[str, Any] = {}
    filtered_out_by_prereq: list[str] = []
    selected_set = set(selected_ids)
    for cid, card in raw_cards.items():
        if v26_mode and cid not in selected_set:
            # v2.6 Selected-Only physical snapshot isolation: zero `list_notes` leak of unselected cards!
            if cid in evo_card_ids:
                filtered_out_by_prereq.append(cid)
            continue
        meta = card.get("v2_meta") or {}
        if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
            continue
        if loto and task_id in set(meta.get("source_tasks") or []):
            continue
        req_fams_snap = set(meta.get("required_families") or []) - {"general_triton"}
        if req_fams_snap and not req_fams_snap.issubset(t_fams_set):
            filtered_out_by_prereq.append(cid)
            continue
        if (cid in evo_card_ids or meta.get("v24_distilled")) and level_tag_now:
            c_lvls_snap = set(meta.get("level_scope") or [])
            if c_lvls_snap and level_tag_now not in c_lvls_snap:
                filtered_out_by_prereq.append(cid)
                continue
        use_compact = bool(v26_mode and (cid in evo_card_ids or meta.get("v26_compact")))
        c2 = render_card_for_hw_v23(ev21._reframe_advisory(card), hw_scope, compact=use_compact)
        cc = copy.deepcopy(c2)
        cc.setdefault("id", cid)
        cc.pop("v2_meta", None)
        clean_snap_cards[cid] = cc

    snap_path = out_dir / f"{run_id}_v23_snapshot.json"
    snap_obj: dict[str, Any] = {
        "schema": 1,
        "v2_schema": "2.6" if v26_mode else ("2.4" if is_static_or_evo_pair else "2.3"),
        "cards": clean_snap_cards,
        "sources": {},
        "materials": {},
    }
    if not v26_mode:
        snap_obj["arm"] = arm
    snap_path.write_text(json.dumps(snap_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dyn_enabled = arm in ("V23_SELF_EVO", "V23_HYBRID")
    playbook = (
        build_v23_symptom_playbook(raw_cards, task_info, hw_scope, loto=loto)
        if dyn_enabled
        else {"schema": "v2.6_playbook" if v26_mode else "v2.4_playbook", "buckets": {}}
    )
    playbook["schema"] = "v2.6_playbook" if v26_mode else ("v2.4_playbook" if is_static_or_evo_pair else "v2.3_playbook")
    if not v26_mode:
        playbook["arm"] = arm
    eff_max_total = max(max_total_cards, 3) if v26_mode else max_total_cards
    playbook["limits"] = {
        "max_dynamic_injections": max_dynamic_injections if dyn_enabled else 0,
        "max_total_cards": eff_max_total,
        "dedup_by_card_id_and_bucket": True,
    }
    playbook_path = out_dir / f"{run_id}_v23_playbook.json"
    playbook_json = json.dumps(playbook, separators=(",", ":"), ensure_ascii=False)
    playbook_path.write_text(json.dumps(playbook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    inject_ids = [cid for cid in selected_ids if cid in clean_snap_cards]
    selected_from_evo = [cid for cid in inject_ids if cid in evo_card_ids]
    routing_mode = "v23_throttled" if dyn_enabled else "v23_human_static"
    receipt = {
        "v23": True,
        "v24": is_static_or_evo_pair,
        "v26": bool(v26_mode),
        "arm": arm,
        "hw_scope": hw_scope,
        "effective_exp_mode": "on",
        "routing_mode": routing_mode,
        "dynamic_rescue_enabled": dyn_enabled,
        "limits": playbook["limits"],
        "inject_ids": inject_ids,
        "selected_from_evo": selected_from_evo,
        "candidate_pool_evo_ids": sorted(evo_card_ids),
        "human_bank_sha256": _bank_file_sha256(human_bank_path) if arm in ("HUMAN_WIKI", "V23_HYBRID", "WIKI_STATIC", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25") else None,
        "evo_bank_sha256": _bank_file_sha256(self_evo_bank_path) if arm in ("V23_SELF_EVO", "V23_HYBRID", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25") else None,
        "available_cards": len(clean_snap_cards),
        "available_evo_cards": len(evo_card_ids),
        "filtered_out_by_prereq": sorted(filtered_out_by_prereq),
        "playbook_bytes": len(playbook_json.encode("utf-8")),
        **sel_meta,
    }
    (out_dir / f"{run_id}_v23_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "arm": arm,
        "abstain": len(inject_ids) == 0,
        "effective_exp_mode": "on",
        "routing_mode": routing_mode,
        "snapshot_path": snap_path,
        "playbook_path": playbook_path,
        "playbook_json": playbook_json,
        "inject_ids": inject_ids,
        "selected_from_evo": selected_from_evo,
        "receipt": receipt,
    }
