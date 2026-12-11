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
import json
from pathlib import Path
import re
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import experience_v2_v21 as ev21
import experience_v2_v22 as ev22

DEFAULT_MAX_DYNAMIC_INJECTIONS = 2
DEFAULT_MAX_TOTAL_CARDS = 4
DEFAULT_TOP_K = 2

VALID_ARMS = ("EXP_OFF", "HUMAN_WIKI", "V23_SELF_EVO", "V23_HYBRID")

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


def render_card_for_hw_v23(card: dict[str, Any], hw_scope: str) -> dict[str, Any]:
    """Attach hardware-parametric constants + explicit L1/L2 layer portability tag."""
    c = copy.deepcopy(card)
    hc = hw_constants_summary_v23(hw_scope)
    layer = infer_card_layer(c)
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
    body = str(c.get("body") or "").rstrip()
    if "[Target GPU Parametric Instantiation" not in body:
        c["body"] = (body + footer)[:3800]
    meta = dict(c.get("v2_meta") or {})
    meta["card_layer"] = layer
    c["v2_meta"] = meta
    return c


def classify_task_ast(task_id: str, ref_source: str) -> dict[str, Any]:
    """Universal AST classifier for ANY KernelBench L1/L2/L3 reference.py."""
    level_m = re.match(r"^(L[123])_", task_id.upper())
    level_tag = level_m.group(1) if level_m else "L1"
    fams: set[str] = set()
    nn_modules = 0

    src_low = ref_source.lower()
    try:
        tree = ast.parse(ref_source)
    except SyntaxError:
        tree = None

    if tree is not None:
        for node in ast.walk(tree):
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
            if any(k in tail for k in ("conv1d", "conv2d", "conv3d", "convtranspose")):
                fams.add("conv_fusion")
            if any(k in tail for k in ("linear", "matmul", "mm", "bmm", "einsum", "addmm")):
                fams.add("matmul_fusion")
                fams.add("gemm_epilogue")
            if any(k in tail for k in ("multiheadattention", "scaled_dot_product_attention")):
                fams.add("attention")
            if any(k in tail for k in ("layernorm", "rmsnorm", "batchnorm", "groupnorm", "instancenorm", "layer_norm", "group_norm", "batch_norm")):
                fams.add("normalization")
            if any(k in tail for k in ("softmax", "log_softmax", "cross_entropy")):
                fams.add("softmax")
                fams.add("row_reduction")
            if any(k in tail for k in ("avgpool", "maxpool", "adaptiveavgpool", "avg_pool", "max_pool")):
                fams.add("pooling")
            if tail in ("sum", "mean", "amax", "amin", "max", "min", "prod", "cumsum", "argmax", "argmin"):
                fams.add("reduction")
                fams.add("row_reduction")
            if any(k in tail for k in ("gelu", "relu", "silu", "swish", "mish", "tanh", "sigmoid", "elu", "selu", "hardswish", "hardsigmoid", "softplus")):
                fams.add("elementwise")

    if "attention" in src_low or "causal" in src_low or "qkv" in src_low:
        fams.add("attention")
    if "rmsnorm" in src_low:
        fams.add("normalization")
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

    return {
        "task_id": task_id,
        "level": level_tag,
        "op_families": sorted(fams),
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
        # Do not match on catch-all `general_triton` alone in Ep1 (preserves Ep1 Zero-Prior Abstain!)
        overlap = (c_fams & t_fams) - {"general_triton"}
        if "pooling" in t_fams and not (t_fams & {"matmul_fusion", "conv_fusion"}):
            overlap = overlap - {"reduction", "row_reduction", "strided_reduction", "value_reduction", "index_reduction"}
        if not overlap:
            continue
        score = (
            float(len(overlap)) * 2.5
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
) -> dict[str, Any]:
    """Prepare snapshot, throttled playbook, and env receipt for any of the 4 KB250 arms."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {VALID_ARMS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    task_info = classify_task_ast(task_id, ref_source)

    if arm == "EXP_OFF":
        receipt = {
            "v23": True,
            "arm": arm,
            "task_info": task_info,
            "effective_exp_mode": "off",
            "routing_mode": "off",
            "inject_ids": [],
            "dynamic_rescue_enabled": False,
        }
        (out_dir / f"{run_id}_v23_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"arm": arm, "effective_exp_mode": "off", "routing_mode": "off", "inject_ids": [], "receipt": receipt}

    bank_paths: list[Path] = []
    if arm == "HUMAN_WIKI":
        if human_bank_path:
            bank_paths.append(human_bank_path)
    elif arm == "V23_SELF_EVO":
        if self_evo_bank_path:
            bank_paths.append(self_evo_bank_path)
    elif arm == "V23_HYBRID":
        if human_bank_path:
            bank_paths.append(human_bank_path)
        if self_evo_bank_path:
            bank_paths.append(self_evo_bank_path)

    raw_cards = _merge_banks(bank_paths)
    selected_ids, sel_meta = select_v23_cards(raw_cards, task_info, hw_scope, loto=loto, top_k=top_k)

    hw = get_hw_spec_v23(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}
    clean_snap_cards: dict[str, Any] = {}
    for cid, card in raw_cards.items():
        meta = card.get("v2_meta") or {}
        if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
            continue
        if loto and task_id in set(meta.get("source_tasks") or []):
            continue
        c2 = render_card_for_hw_v23(ev21._reframe_advisory(card), hw_scope)
        cc = copy.deepcopy(c2)
        cc.pop("v2_meta", None)
        clean_snap_cards[cid] = cc

    snap_path = out_dir / f"{run_id}_v23_snapshot.json"
    snap_obj = {
        "schema": 1,
        "v2_schema": "2.3",
        "arm": arm,
        "cards": clean_snap_cards,
        "sources": {},
        "materials": {},
    }
    snap_path.write_text(json.dumps(snap_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Dynamic rescue enabled ONLY for V23_SELF_EVO and V23_HYBRID (HUMAN_WIKI is static read-only human prior)
    dyn_enabled = arm in ("V23_SELF_EVO", "V23_HYBRID")
    playbook = ev22.build_v22_symptom_playbook(raw_cards, task_id, hw_scope, loto=loto) if dyn_enabled else {"schema": "v2.3_playbook", "buckets": {}}
    playbook["schema"] = "v2.3_playbook"
    playbook["arm"] = arm
    playbook["limits"] = {
        "max_dynamic_injections": max_dynamic_injections if dyn_enabled else 0,
        "max_total_cards": max_total_cards,
        "dedup_by_card_id_and_bucket": True,
    }
    playbook_path = out_dir / f"{run_id}_v23_playbook.json"
    playbook_json = json.dumps(playbook, separators=(",", ":"), ensure_ascii=False)
    playbook_path.write_text(json.dumps(playbook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    inject_ids = [cid for cid in selected_ids if cid in clean_snap_cards]
    routing_mode = "v23_throttled" if dyn_enabled else "v23_human_static"
    receipt = {
        "v23": True,
        "arm": arm,
        "hw_scope": hw_scope,
        "effective_exp_mode": "on",
        "routing_mode": routing_mode,
        "dynamic_rescue_enabled": dyn_enabled,
        "limits": playbook["limits"],
        "inject_ids": inject_ids,
        "available_cards": len(clean_snap_cards),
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
        "receipt": receipt,
    }
