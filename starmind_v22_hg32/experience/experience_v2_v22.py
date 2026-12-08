#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Experience Mechanism v2.2: Symptom/Bottleneck Dynamic Rescue + L2 Matrix-Fusion Bank +
High-SNR Slim Distiller + Hardware-Parametric Cross-GPU Formula Instantiation.

Extends `experience_v2_v21.py` and `experience_v2_router.py` cleanly without editing
frozen `hard_gate.py` or `evaluate.py`.

Key v2.2 upgrades:
  1) Zero-Prior Abstain + On-Demand Symptom Rescue:
       When 0 operator cards match in Ep1 (e.g. `L1_P40`, `L1_P44`, `L1_P88`), injects ZERO
       speculative operator banners in Ep1 (preserving v2.1's zero negative transfer), while
       binding a compact `< 12 KB` diagnostic playbook (`STARMIND_EXP_V22_PLAYBOOK_JSON` +
       `pi-state/v22_playbook.json`) that activates ONLY on live HardGate / DispatchGuard /
       Noncontig-OOD / Perf-Plateau triggers.
  2) Hardware-Parametric Formula Rendering (`render_card_for_hw`):
       Instantiates target GPU constants (`SM`, `L2_MIB`, `HBM_GBPS`, `FP32_TFLOPS`,
       `AI_RIDGE = round(FP32_TFLOPS*1000/HBM_GBPS, 1)`, `MAX_SMEM_KIB`, `VEC_FP32`) onto
       every routed & rescued card across `A30`, `T4`, `L4`, `A100`, `H100`, and `G4`.
  3) High-SNR Slim Pre-Distiller & Hardware-Parametric Compiler (`distill_high_snr_v22_cards`):
       Extracts a `< 12 KB` digest (task geometry + promoted diffs + ABBA latencies + NCU
       bottleneck + HardGate transitions) and distills 1-3 hardware-parametric cards via
       `127.0.0.1:18724` in ~8-15k tokens (vs ~1M native extraction), gated by Gate 1-3.
  4) Extended L2 Matrix-Fusion Registry (`L2_P12`, `L2_P14`, `L2_P53`, `L2_P64`, `L2_P86`, `L2_P99`).
"""
from __future__ import annotations

import argparse
import copy
import difflib
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
LIB_DIR = OUT_DIR / "task2_libraries"
SCRIPTS_DIR = V3_PROBE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import experience_v2_router as ev2_base
import experience_v2_v21 as ev21

V22_BANK_DEFAULT = LIB_DIR / "experience_v22_bank.json"
V22_BANK_LOCK = LIB_DIR / ".v22_bank.lock"

# Complete hardware profiles with FP32 peak TFLOPS for AI_RIDGE calculation
V22_HW_SPECS: dict[str, dict[str, Any]] = {
    "nvidia/ampere/a30": {
        **ev2_base.HARDWARE_PROFILES["nvidia/ampere/a30"],
        "fp32_tflops": 10.32,
    },
    "nvidia/ada/l4": {
        **ev2_base.HARDWARE_PROFILES["nvidia/ada/l4"],
        "fp32_tflops": 30.3,
    },
    "nvidia/turing/t4": {
        **ev2_base.HARDWARE_PROFILES["nvidia/turing/t4"],
        "fp32_tflops": 8.1,
    },
    "nvidia/ampere/a100": {
        **ev2_base.HARDWARE_PROFILES["nvidia/ampere/a100"],
        "fp32_tflops": 19.5,
    },
    "nvidia/hopper/h100": {
        **ev2_base.HARDWARE_PROFILES["nvidia/hopper/h100"],
        "fp32_tflops": 67.0,
    },
    "nvidia/blackwell/g4": {
        "profile_id": "hw-profile-nvidia-blackwell-g4",
        "arch_scope": "nvidia/blackwell/g4",
        "inherit_scopes": ["nvidia/blackwell/g4", "nvidia/blackwell", "nvidia/generic", "generic"],
        "gpu_name": "NVIDIA Blackwell G4 (Colab)",
        "compute_capability": "12.0",
        "sm_count": 128,
        "hbm_bw_gbps": 1792.0,
        "fp32_tflops": 125.0,
        "l2_bytes": 64 * 1024 * 1024,
        "reg_file_bytes": 32 * 1024 * 1024,
        "max_smem_per_block_bytes": 228 * 1024,
        "vec_bytes": 16,
        "has_tma": True,
        "has_wgmma": True,
    },
}

# Extended task-to-op-family & roofline bound registry for v2.2
V22_TASK_FAMILIES: dict[str, set[str]] = {
    **ev21.EXTENDED_TASK_FAMILIES,
    "L2_P12": {"matmul_fusion", "gemm_epilogue"},
    "L2_P53": {"matmul_fusion", "gemm_epilogue"},
    "L2_P64": {"matmul_fusion", "gemm_epilogue", "row_reduction", "softmax"},
    "L2_P86": {"matmul_fusion", "gemm_epilogue"},
    "L2_P14": {"matmul_fusion", "gemm_epilogue", "reduction", "row_reduction"},
    "L2_P99": {"matmul_fusion", "gemm_epilogue", "softmax", "row_reduction"},
}

V22_TASK_BOUND: dict[str, str] = {
    "L2_P12": "COMPUTE",
    "L2_P14": "COMPUTE",
    "L2_P53": "COMPUTE",
    "L2_P64": "COMPUTE",
    "L2_P86": "COMPUTE",
    "L2_P99": "COMPUTE",
}

FORBIDDEN_FALLBACK_SUBSTRINGS = (
    "torch.argmax(",
    "torch.argmin(",
    "torch.mean(",
    "torch.sum(",
    "torch.max(",
    "torch.min(",
    "torch.matmul(",
    "torch.mm(",
    "torch.bmm(",
    "F.linear(",
    "nn.functional.gelu(",
    "nn.functional.softmax(",
    "F.softmax(",
    "@triton.autotune",
    "tl.int8",
    "torch.int8",
    "tl.uint8",
    "torch.uint8",
)

INT8_EMULATION_RE = re.compile(r"\b(?:int8|uint8|qint8|quint8|imma|two[-_ ]?limb)\b|tl\.int8|torch\.int8", re.I)

PARAMETRIC_VOCAB_RE = re.compile(r"\b(?:SM|L2|HBM|SMEM|VEC|AI|RIDGE|tile|BLOCK_)\b", re.IGNORECASE)


def get_hw_spec(hw_scope: str) -> dict[str, Any]:
    return V22_HW_SPECS.get(hw_scope, V22_HW_SPECS["nvidia/ampere/a30"])


def hw_constants_summary(hw_scope: str) -> dict[str, Any]:
    hw = get_hw_spec(hw_scope)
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
    }


def render_card_for_hw(card: dict[str, Any], hw_scope: str) -> dict[str, Any]:
    """Attach concise 2-line target GPU parametric instantiation footer to a card."""
    c = copy.deepcopy(card)
    hc = hw_constants_summary(hw_scope)
    footer = (
        f"\n[Target GPU Parametric Instantiation — {hc['gpu_name']} ({hc['arch_scope']})]\n"
        f"SM={hc['SM']}, L2={hc['L2_MIB']} MiB (half={round(hc['L2_MIB']*0.5,1)} MiB), "
        f"HBM={hc['HBM_GBPS']} GB/s, FP32={hc['FP32_TFLOPS']} TFLOPS, AI_RIDGE={hc['AI_RIDGE']} FLOP/B, "
        f"MAX_SMEM={hc['MAX_SMEM_KIB']} KiB, VEC_FP32={hc['VEC_FP32']}."
    )
    body = str(c.get("body") or "").rstrip()
    if "[Target GPU Parametric Instantiation" not in body:
        c["body"] = (body + footer)[:3800]
    return c


def _compact_card_for_playbook(cid: str, card: dict[str, Any], hw_scope: str, max_body: int = 750) -> dict[str, Any]:
    rc = render_card_for_hw(ev21._reframe_advisory(card), hw_scope)
    body = str(rc.get("body") or "")
    if len(body) > max_body:
        # Preserve parametric instantiation footer if truncated
        marker = "\n[Target GPU Parametric Instantiation"
        idx = body.find(marker)
        if idx > 0:
            head_lim = max(180, max_body - (len(body) - idx) - 8)
            body = body[:head_lim].rstrip() + "\n..." + body[idx:]
        else:
            body = body[:max_body]
    return {
        "id": cid,
        "version": int(rc.get("version") or 1),
        "title": str(rc.get("title") or "")[:140],
        "summary": str(rc.get("summary") or "")[:240],
        "preconditions": list(rc.get("preconditions") or [])[:2],
        "stop_conditions": list(rc.get("stop_conditions") or [])[:2],
        "body": body,
    }


def build_v22_symptom_playbook(
    bank_cards: dict[str, Any],
    task_id: str,
    hw_scope: str = "nvidia/ampere/a30",
    *,
    loto: bool = True,
) -> dict[str, Any]:
    """Build compact (<12 KB) 4-bucket diagnostic & ceiling-break playbook for v2.2."""
    hc = hw_constants_summary(hw_scope)
    t_fams = V22_TASK_FAMILIES.get(task_id, set())
    t_bound = V22_TASK_BOUND.get(task_id, "COMPUTE" if task_id.startswith("L2_") else "MEM")
    hw = get_hw_spec(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}

    static_card = render_card_for_hw({
        "id": "v22-rescue-static-hardgate",
        "version": 1,
        "title": "Static HardGate Recovery: Pure-Triton Forward Checklist",
        "summary": "Eliminate all forbidden PyTorch math/pooling/reduction/linear calls and @triton.autotune from ModelNew.",
        "preconditions": ["Triggered by static_hard_gate_rejected / pytorch_call / tensor_fallback."],
        "stop_conditions": ["Never fall back to torch.sum/mean/max/avg_pool/linear/matmul/softmax/gelu or @triton.autotune."],
        "body": (
            "1. Inspect static_findings in the failed evaluation message to pinpoint exact lines/symbols.\n"
            "2. Replace every PyTorch math/pooling/reduction/linear call inside forward() with @triton.jit kernels.\n"
            "3. Keep ONLY allocation/view helpers in Python wrapper: torch.empty / empty_like / view / reshape / as_strided.\n"
            "4. Remove @triton.autotune completely; pick clean tl.constexpr tile configs matching target hardware."
        ),
    }, hw_scope)

    dispatch_card = render_card_for_hw({
        "id": "v22-rescue-dispatch-guard",
        "version": 1,
        "title": "Runtime TorchDispatchMode Guard Recovery: Zero Hidden ATen Ops",
        "summary": "Fix original_guard_failed / Forbidden ATen ops by moving scalar/tensor arithmetic, padding, and indexing into Triton.",
        "preconditions": ["Triggered by runtime_dispatch_guard_rejected / original_guard_failed / Forbidden ATen."],
        "stop_conditions": ["Never compute tensor * alpha, x + bias, F.pad, torch.arange, or .contiguous() in Python wrapper."],
        "body": (
            "1. Read exact disallowed aten.* op(s) from evaluation error.\n"
            "2. Common hidden culprits caught by TorchDispatchMode: Python wrapper `x * scale`, `x / div`, `x + bias`, "
            "`F.pad(...)`, `torch.arange(...)`, `.contiguous()`, `.to()`, `torch.zeros()` + slice scatter.\n"
            "3. Fuse ALL scaling, bias add, activation, padding checks (`in_bounds` mask), and index generation inside @triton.jit.\n"
            "4. In wrapper, ONLY allocate output via `torch.empty` and pass raw `x` + explicit strides directly to kernel."
        ),
    }, hw_scope)

    noncontig_card = render_card_for_hw({
        "id": "v22-rescue-noncontig-ood",
        "version": 1,
        "title": "Non-Contiguous Stride & OOD Shape Boundary Checklist",
        "summary": "Pass explicit stride_* + int64 offsets and full boundary masks for transposed, sliced, tiny, and prime OOD shapes.",
        "preconditions": ["Triggered by noncontig_layout_failed / candidate_ood_smoke_failed / CompilationError."],
        "stop_conditions": ["Never assume row-major contiguous layout or call .contiguous() in forward()."],
        "body": (
            "1. Accept arbitrary strides (`stride_0, stride_1, ...`) for every input/output tensor via `x.stride(d)`.\n"
            "2. Compute element offsets in `tl.int64` (`pid_m.to(tl.int64) * stride_0 + offs.to(tl.int64) * stride_last`).\n"
            "3. Guard EVERY load/store with explicit shape bounds (`offs < N`) to support `[1,1,1]`, batch=1, odd/prime dims, and sliced views."
        ),
    }, hw_scope)

    # Select up to 1-2 LOTO-clean bank cards matching task_id's op_families for perf_plateau_bottleneck
    scored_bank: list[tuple[float, str, dict[str, Any]]] = []
    for cid, card in sorted(bank_cards.items()):
        if cid.startswith("hw-profile-"):
            continue
        meta = card.get("v2_meta") or {}
        if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
            continue
        if loto and task_id in set(meta.get("source_tasks") or []):
            continue
        overlap = set(meta.get("op_families") or []) & t_fams
        if not overlap:
            continue
        sc = len(overlap) * 2.0 + (0.6 if meta.get("role") == "technique" else 0.2) + float(meta.get("priority") or 5) * 0.05
        scored_bank.append((sc, cid, card))
    scored_bank.sort(key=lambda x: (-x[0], x[1]))

    ceiling_body = (
        f"Target regimes for {task_id} (bound={t_bound}):\n"
        f"- Wave saturation: launch >= {2 * hc['SM']} CTAs (`2*SM`) across outer/tile grid; avoid Split-K when grid already >= {2 * hc['SM']}.\n"
        f"- L2 residency: keep intermediate workspace/output tile working set <= {round(hc['L2_MIB']*0.5, 1)} MiB (`0.5*L2`).\n"
    )
    if t_bound == "COMPUTE" or task_id.startswith("L2_"):
        ceiling_body += (
            f"- Compute-bound (AI_RIDGE={hc['AI_RIDGE']} FLOP/B): use `tl.dot(a, b, acc, input_precision='ieee')` for strict FP32 no-TF32 parity, "
            f"fuse epilogue (bias/scale/activation/row-reduce) directly in FP32 accumulators before store, and tune `(BM, BN, BK, num_stages)` within MAX_SMEM={hc['MAX_SMEM_KIB']} KiB."
        )
    else:
        ceiling_body += (
            f"- Memory-bound (HBM={hc['HBM_GBPS']} GB/s, VEC={hc['VEC_FP32']}xFP32): maximize inner-dim coalesced loads, "
            f"minimize redundant DRAM passes via two-stage or in-register reduction."
        )

    plateau_cards: list[dict[str, Any]] = [
        _compact_card_for_playbook("v22-rescue-perf-plateau", {
            "id": "v22-rescue-perf-plateau",
            "version": 1,
            "title": f"Bottleneck Ceiling-Break Checklist ({t_bound}, {hc['gpu_name']})",
            "summary": "Actionable parametric rules when kernel performance plateaus or profiling flags bandwidth/compute limits.",
            "preconditions": [f"Triggered by repeated eval failures, <1% eval plateau, or NCU profile ({t_bound})."],
            "stop_conditions": ["Always validate FP32 no-TF32 accuracy (1e-4 L1 / 1e-2 L2) and ABBA before promoting."],
            "body": ceiling_body,
        }, hw_scope, max_body=720)
    ]
    if scored_bank:
        _, bcid, bcard = scored_bank[0]
        plateau_cards.append(_compact_card_for_playbook(bcid, bcard, hw_scope, max_body=650))

    playbook = {
        "schema": "v2.2_playbook",
        "task_id": task_id,
        "hw_scope": hw_scope,
        "buckets": {
            "hardgate_static_reject": [_compact_card_for_playbook(static_card["id"], static_card, hw_scope, max_body=720)],
            "hardgate_dispatch_guard_reject": [_compact_card_for_playbook(dispatch_card["id"], dispatch_card, hw_scope, max_body=760)],
            "noncontig_or_ood_failure": [_compact_card_for_playbook(noncontig_card["id"], noncontig_card, hw_scope, max_body=700)],
            "perf_plateau_bottleneck": plateau_cards,
        },
    }
    return playbook


def _select_v22_op_cards(
    bank_cards: dict[str, Any],
    task_id: str,
    hw_scope: str,
    *,
    loto: bool = True,
    top_k: int = 3,
) -> tuple[list[str], dict[str, Any]]:
    """Select LOTO-clean, arch-compatible, op-family matched Top-K operator cards."""
    receipt: dict[str, Any] = {"v22": True, "task_id": task_id, "hw_scope": hw_scope, "loto": loto}
    # 1) Try base AST router for L1 tasks registered in ev2_base
    if task_id in getattr(ev2_base, "TASK_FILE_FALLBACK", {}):
        try:
            _, base_ids, base_receipt = ev2_base.prepare_routed_snapshot_for_run(
                V22_BANK_DEFAULT if V22_BANK_DEFAULT.is_file() else (LIB_DIR / "experience_v2_46.json"),
                task_id, f"_tmp_{task_id}", hw_scope=hw_scope, loto=loto, top_k=top_k, include_hw_profile_card=False,
            )
            sel = [cid for cid in base_ids if not cid.startswith("hw-profile-") and cid in bank_cards]
            receipt["router_path"] = "ev2_base_ast"
            receipt["base_receipt"] = base_receipt
            return sel[:top_k], receipt
        except Exception as e:
            receipt["base_router_fallback_reason"] = str(e)

    # 2) Family-gated deterministic routing across V22_TASK_FAMILIES (L2 fusion, L1_P44/P98/P99, etc.)
    t_fams = V22_TASK_FAMILIES.get(task_id, set())
    hw = get_hw_spec(hw_scope)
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
        overlap = set(meta.get("op_families") or []) & t_fams
        # Prevent strided-reduction leakage into pooling/loss/L2_P99 unless explicitly gemm/matmul_fusion/softmax
        if task_id in ("L1_P44", "L1_P98", "L1_P99", "L2_P99", "L2_P12", "L2_P53", "L2_P86"):
            overlap = overlap - {"reduction", "strided_reduction", "value_reduction", "index_reduction", "strided_value_reduction", "strided_index_reduction"}
        if task_id in ("L2_P14", "L2_P64"):
            overlap = overlap & {"matmul_fusion", "gemm_epilogue", "row_reduction", "softmax", "value_reduction", "reduction"}
        if not overlap:
            continue
        score = float(len(overlap)) * 2.0 + (0.6 if meta.get("role") == "technique" else 0.25) + float(meta.get("priority") or 5) * 0.05
        scored.append((score, cid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    receipt["router_path"] = "v22_family_gated"
    return [cid for _, cid in scored[:top_k]], receipt


def prepare_v22_routed_run(
    lib_path: Path | None,
    task_id: str,
    run_id: str,
    *,
    hw_scope: str = "nvidia/ampere/a30",
    loto: bool = True,
    top_k: int = 3,
    advisory: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Route a task with Experience v2.2 semantics: Zero-Prior Abstain + On-Demand Symptom Rescue."""
    resolved_lib = lib_path if (lib_path and lib_path.is_file()) else (
        V22_BANK_DEFAULT if V22_BANK_DEFAULT.is_file() else (LIB_DIR / "experience_v2_46.json")
    )
    lib = json.loads(resolved_lib.read_text(encoding="utf-8"))
    raw_cards = lib.get("cards") or {}

    selected_ids, receipt = _select_v22_op_cards(raw_cards, task_id, hw_scope, loto=loto, top_k=top_k)
    abstain = len(selected_ids) == 0

    out_root = out_dir or (OUT_DIR / "expv22_routed_snapshots")
    out_root.mkdir(parents=True, exist_ok=True)

    # Always keep Ep2-3 accessible cleaned/LOTO-filtered cards in snapshot, rendered for target GPU
    hw = get_hw_spec(hw_scope)
    allowed_scopes = {s.lower() for s in hw.get("inherit_scopes", ["generic"])}
    out_cards: dict[str, Any] = {}
    for cid, card in raw_cards.items():
        meta = card.get("v2_meta") or {}
        if str(meta.get("arch_scope", "generic")).lower() not in allowed_scopes:
            continue
        if loto and task_id in set(meta.get("source_tasks") or []):
            continue
        c2 = ev21._reframe_advisory(card) if advisory else copy.deepcopy(card)
        c2 = render_card_for_hw(c2, hw_scope)
        out_cards[cid] = c2

    # Ensure snapshot schema compatibility (`baseline/experience/schema.py` strips unknown meta only via prepare; store clean copy)
    clean_snap_cards: dict[str, Any] = {}
    for cid, c in out_cards.items():
        cc = copy.deepcopy(c)
        cc.pop("v2_meta", None)
        clean_snap_cards[cid] = cc

    snap_path = out_root / f"{run_id}_v22_snapshot.json"
    snap_obj = {
        "schema": 1,
        "v2_schema": "2.2",
        "round": lib.get("round", 0),
        "cards": clean_snap_cards,
        "sources": lib.get("sources") or {},
        "materials": lib.get("materials") or {},
    }
    snap_path.write_text(json.dumps(snap_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    playbook = build_v22_symptom_playbook(raw_cards, task_id, hw_scope, loto=loto)
    playbook_path = out_root / f"{run_id}_v22_playbook.json"
    playbook_json = json.dumps(playbook, separators=(",", ":"), ensure_ascii=False)
    playbook_path.write_text(json.dumps(playbook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    inject_ids = [cid for cid in selected_ids if cid in clean_snap_cards]
    receipt.update({
        "abstain_ep1": abstain,
        "effective_exp_mode": "on",
        "routing_mode": "v22_adaptive",
        "inject_ids": inject_ids,
        "available_cards_for_ep23": len(clean_snap_cards),
        "playbook_bytes": len(playbook_json.encode("utf-8")),
        "lib_path": str(resolved_lib),
    })
    receipt_path = out_root / f"{run_id}_v22_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "abstain": abstain,
        "effective_exp_mode": "on",
        "routing_mode": "v22_adaptive",
        "snapshot_path": snap_path,
        "playbook_path": playbook_path,
        "playbook_json": playbook_json,
        "inject_ids": inject_ids,
        "receipt": receipt,
    }


def build_high_snr_digest(run_dir: Path, task_id: str, max_chars: int = 11500) -> dict[str, Any]:
    """Extract compact (<12 KB) High-SNR digest: geometry + promoted diffs + ABBA + NCU + HG fixes."""
    tdir = run_dir / task_id
    ref_py = tdir / "reference.py"
    ws_py = tdir / "workspace/kernel.py"
    res_f = tdir / "result.json"
    res_obj = json.loads(res_f.read_text(encoding="utf-8")) if res_f.is_file() else {}

    ref_src = ref_py.read_text(encoding="utf-8", errors="replace")[:1800] if ref_py.is_file() else ""
    final_src = ws_py.read_text(encoding="utf-8", errors="replace") if ws_py.is_file() else ""

    # Find initial baseline and promoted diffs or best eval transitions
    evals_dir = tdir / "execution/evaluations"
    passing_evals: list[dict[str, Any]] = []
    hg_transitions: list[str] = []
    if evals_dir.is_dir():
        for d in sorted(evals_dir.iterdir(), key=lambda p: p.stat().st_mtime):
            sf = d / "status.json"
            if not sf.is_file():
                continue
            try:
                sd = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            r = sd.get("result") or {}
            if sd.get("reason") in ("static_hard_gate_rejected", "runtime_dispatch_guard_rejected", "original_guard_failed", "noncontig_layout_failed"):
                msg = str((r.get("error") or {}).get("message") or r.get("reason") or sd.get("reason"))[:180]
                hg_transitions.append(f"{sd.get('reason')}: {msg}")
            if r.get("all_pass") and not (sd.get("contract") or {}).get("allow_v0_reference"):
                kp = d / "kernel.py"
                passing_evals.append({
                    "id": d.name[:10],
                    "lat_us": r.get("latency_us_geomean"),
                    "kernel_src": kp.read_text(encoding="utf-8", errors="replace") if kp.is_file() else "",
                })

    diff_txt = ""
    if passing_evals and len(passing_evals) >= 2:
        first_src = passing_evals[0]["kernel_src"].splitlines()
        best_e = min(passing_evals, key=lambda x: float(x.get("lat_us") or 1e12))
        best_src = best_e["kernel_src"].splitlines()
        diff_lines = list(difflib.unified_diff(first_src, best_src, fromfile="first_pass.py", tofile="best_pass.py", n=2))
        diff_txt = "\n".join(diff_lines)[:3500]
    elif final_src:
        diff_txt = final_src[:3500]

    # Compact NCU profile summaries
    prof_summaries: list[dict[str, Any]] = []
    prof_dir = tdir / "execution/profiles"
    if prof_dir.is_dir():
        for d in sorted(prof_dir.iterdir(), key=lambda p: p.stat().st_mtime)[-3:]:
            sf = d / "status.json"
            if not sf.is_file():
                continue
            try:
                sd = json.loads(sf.read_text(encoding="utf-8"))
                r = sd.get("result") or {}
                if r.get("status") == "ok" or r.get("dominant_bound"):
                    prof_summaries.append({
                        "bound": r.get("dominant_bound"),
                        "sol_pct": r.get("weighted_sol_pct"),
                        "kernel": r.get("dominant_kernel"),
                        "dur_us": r.get("total_duration_us"),
                    })
            except Exception:
                pass

    lat_summary = [{"id": e["id"], "lat_us": e["lat_us"]} for e in passing_evals[:8]]
    digest_obj = {
        "task_id": task_id,
        "status": res_obj.get("status"),
        "promotions": int(res_obj.get("promotions") or 0),
        "reference_excerpt": ref_src,
        "passing_eval_trajectory": lat_summary,
        "hardgate_transitions": hg_transitions[:6],
        "ncu_profiles": prof_summaries,
        "key_diff_or_final_kernel": diff_txt,
    }
    raw = json.dumps(digest_obj, ensure_ascii=False, indent=2)
    if len(raw) > max_chars:
        digest_obj["key_diff_or_final_kernel"] = diff_txt[: max(1200, len(diff_txt) - (len(raw) - max_chars) - 200)]
    return digest_obj


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the first valid JSON object (preferring one containing 'cards')."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Distiller returned empty text")

    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    stripped = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped).strip()
    if stripped:
        candidates.append(stripped)
    candidates.append(raw)

    decoder = json.JSONDecoder()
    fallback_dict: dict[str, Any] | None = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                if "cards" in obj:
                    return obj
                if fallback_dict is None:
                    fallback_dict = obj
        except Exception:
            pass
        for idx, ch in enumerate(cand):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(cand, idx)
            except Exception:
                continue
            if isinstance(obj, dict):
                if "cards" in obj:
                    return obj
                if fallback_dict is None:
                    fallback_dict = obj
    if fallback_dict is not None:
        return fallback_dict
    raise ValueError(f"Distiller returned no valid JSON object: {raw[:300]}")


def _post_chat_completion(url: str, model: str, prompt: str, max_tokens: int, timeout: int = 180) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-proxy"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def _probe_13425_reachable(timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:13425/v1/models",
            headers={"Authorization": "Bearer local-proxy"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _call_deepseek_distiller(digest_obj: dict[str, Any], hw_scope: str) -> list[dict[str, Any]]:
    hc = hw_constants_summary(hw_scope)
    prompt = (
        "You are an expert GPU Triton kernel researcher distilling reusable Experience v2.2 cards.\n"
        f"Source task: {digest_obj['task_id']} on {hc['gpu_name']} ({hw_scope}).\n"
        "From the High-SNR digest below, extract 1 to 3 concise, high-signal cards in STRICT JSON format:\n"
        '{"cards": [{"id": "short-kebab-id", "title": "...", "summary": "...", '
        '"role": "technique|anti-strategy|symptom", "op_families": ["matmul_fusion", ...], '
        '"preconditions": ["..."], "stop_conditions": ["..."], '
        '"parametric_rule": "express tile/wave/L2 rule in terms of SM, L2_BYTES, HBM_BW, MAX_SMEM, AI_RIDGE", '
        '"body": "..."}]}\n'
        "STRICT RULES:\n"
        "1. NEVER include hardcoded ms/us latencies, GB/s measurements, file paths, hashes, or bare `BLOCK_M=128` constants; "
        "express heuristics parametrically via `SM`, `L2`, `HBM`, `MAX_SMEM`, `VEC`, `AI_RIDGE`.\n"
        "2. NEVER include PyTorch fallback calls (`torch.sum`, `torch.mean`, `torch.matmul`, `@triton.autotune`, etc.).\n"
        "3. Focus on transferable fusion, tl.dot IEEE FP32 precision, epilogue in-register fusion, wave sizing, or HardGate pitfall insights.\n"
        "4. Keep any internal reasoning very brief and output ONLY a single raw valid JSON object with no markdown fences.\n\n"
        f"Digest:\n{json.dumps(digest_obj, ensure_ascii=False)}"
    )
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            content = _post_chat_completion(
                "http://127.0.0.1:18724/v1/chat/completions",
                "deepseek-flash",
                prompt,
                max_tokens=16384,
                timeout=180,
            )
            parsed = _extract_json_object(content)
            cards = parsed.get("cards") or []
            return cards if isinstance(cards, list) else []
        except Exception as e:
            last_err = e

    if _probe_13425_reachable(timeout=3.0):
        try:
            content = _post_chat_completion(
                "http://127.0.0.1:13425/v1/chat/completions",
                "auto/gpt-6.1-sol",
                prompt,
                max_tokens=4096,
                timeout=180,
            )
            parsed = _extract_json_object(content)
            cards = parsed.get("cards") or []
            return cards if isinstance(cards, list) else []
        except Exception as e:
            last_err = e

    assert last_err is not None
    raise last_err


def validate_and_admit_v22_cards(
    candidates: list[dict[str, Any]],
    prev_bank: dict[str, Any],
    task_id: str,
    promotions: int,
    ood_smoke_passed: bool,
    *,
    hw_scope: str = "nvidia/ampere/a30",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Enforce Gate 1 (trajectory) -> Gate 2 (hardware-parametric) -> Gate 3 (schema + dedup)."""
    prev_cards = copy.deepcopy(prev_bank.get("cards") or {})
    t_fams = sorted(V22_TASK_FAMILIES.get(task_id, {"matmul_fusion", "gemm_epilogue"}))
    admitted: list[str] = []
    merged: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []

    for raw in candidates[:4]:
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
        if role not in ("technique", "anti-strategy", "symptom"):
            role = "technique"

        # Gate 1: Trajectory Admission
        if role == "technique" and not (promotions >= 1 and ood_smoke_passed):
            rejected.append({"id": cid or "unnamed", "reason": f"gate1_unverified_technique(prom={promotions},ood={ood_smoke_passed})"})
            continue

        # Gate 2: Hardware-Parametric Vocabulary Check
        combined_text = f"{summary}\n{body}"
        if not PARAMETRIC_VOCAB_RE.search(combined_text):
            body = f"{body}\nParametric sizing: match CTA tiles to >= 2*SM and tile footprint <= 0.5*L2_BYTES; compare AI vs AI_RIDGE."

        # Gate 3: Schema + No INT8 Smuggling / Forbidden Fallback + Dedup Merge
        if not cid or len(title) < 6 or len(summary) < 15 or len(body) < 40:
            rejected.append({"id": cid or "unnamed", "reason": "gate3_schema_too_short"})
            continue
        if INT8_EMULATION_RE.search(f"{cid}\n{title}\n{summary}\n{body}"):
            rejected.append({"id": cid, "reason": "gate3_contains_int8_quant_or_emulation"})
            continue
        if any(bad in body or bad in summary for bad in FORBIDDEN_FALLBACK_SUBSTRINGS):
            rejected.append({"id": cid, "reason": "gate3_contains_forbidden_fallback"})
            continue

        fams = sorted((set(raw.get("op_families") or []) & set(t_fams)) or set(t_fams))
        preconds = [str(x)[:300] for x in (raw.get("preconditions") or []) if str(x).strip()][:4]
        stops = [str(x)[:300] for x in (raw.get("stop_conditions") or []) if str(x).strip()][:4]

        norm = {
            "version": 1,
            "title": title[:180],
            "summary": summary[:600],
            "body": body[:2400],
            "observations": [],
            "preconditions": preconds or [f"op_families={','.join(fams)}"],
            "stop_conditions": stops or ["Verify FP32 no-TF32 correctness and ABBA speedup before promoting."],
            "references": "",
            "v2_meta": {
                "arch_scope": "nvidia/generic",
                "role": role,
                "op_families": fams,
                "source_tasks": [task_id],
                "priority": 8 if role == "technique" else 6,
                "v22_distilled": True,
                "distilled_from_hw": hw_scope,
                "admitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        }

        ntoks = ev21._title_tokens(norm["title"])
        dup_target = None
        for ecid, ecard in prev_cards.items():
            emeta = ecard.get("v2_meta") or {}
            if emeta.get("role") != role:
                continue
            if not (set(emeta.get("op_families") or []) & set(fams)):
                continue
            etoks = ev21._title_tokens(str(ecard.get("title") or ""))
            if ntoks and etoks and (len(ntoks & etoks) / float(len(ntoks | etoks))) >= 0.65:
                dup_target = ecid
                break

        if dup_target is not None:
            ex = prev_cards[dup_target]
            ex["version"] = int(ex.get("version") or 1) + 1
            ex.setdefault("v2_meta", {})["source_tasks"] = sorted(set(ex["v2_meta"].get("source_tasks") or []) | {task_id})
            if norm["summary"] not in ex.get("body", ""):
                ex["body"] = (ex.get("body", "").rstrip() + f"\n\n[Merged confirmation from {task_id}]: {norm['summary']}")[:3200]
            merged.append({"from": cid, "into": dup_target})
        else:
            final_id = cid if cid not in prev_cards else f"{cid}-{task_id.lower()}"
            prev_cards[final_id] = norm
            admitted.append(final_id)

    next_bank = {
        "schema": 1,
        "v2_schema": "2.2",
        "round": int(prev_bank.get("round") or 0) + 1,
        "cards": prev_cards,
        "sources": prev_bank.get("sources") or {},
        "materials": prev_bank.get("materials") or {},
    }
    receipt = {
        "task_id": task_id,
        "promotions": promotions,
        "ood_smoke_passed": ood_smoke_passed,
        "admitted": admitted,
        "merged": merged,
        "rejected": rejected,
        "total_cards": len(prev_cards),
    }
    return next_bank, receipt


def distill_high_snr_v22_cards(
    run_dir: Path,
    task_id: str,
    prev_bank_path: Path,
    out_bank_path: Path,
    *,
    ood_smoke_passed: bool,
    hw_scope: str = "nvidia/ampere/a30",
) -> dict[str, Any]:
    """Run compact High-SNR distillation and atomically merge Gate 1-3 validated cards into bank."""
    digest_obj = build_high_snr_digest(run_dir, task_id, max_chars=9000)
    promotions = int(digest_obj.get("promotions") or 0)
    raw_cards = _call_deepseek_distiller(digest_obj, hw_scope)

    V22_BANK_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with V22_BANK_LOCK.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        target_p = out_bank_path if out_bank_path.is_file() else prev_bank_path
        bank = json.loads(target_p.read_text(encoding="utf-8"))
        next_bank, receipt = validate_and_admit_v22_cards(
            raw_cards, bank, task_id, promotions, ood_smoke_passed, hw_scope=hw_scope,
        )
        tmp = out_bank_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(next_bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_bank_path)
    return receipt


def build_initial_v22_bank(
    base_v2_46_path: Path | None = None,
    wave3_online_dir: Path | None = None,
    out_bank_path: Path | None = None,
) -> dict[str, Any]:
    """Merge vetted 46-card v2 base + latest Wave 3 online snapshot into initial v2.2 bank."""
    base_p = base_v2_46_path or (LIB_DIR / "experience_v2_46.json")
    w3_dir = wave3_online_dir or (OUT_DIR / "online_v21_snowball")
    out_p = out_bank_path or V22_BANK_DEFAULT

    base = json.loads(base_p.read_text(encoding="utf-8"))
    cards = copy.deepcopy(base.get("cards") or {})

    # Merge highest-round Wave 3 online cards if available
    latest_w3_cards: dict[str, Any] = {}
    if w3_dir.is_dir():
        snaps = sorted(w3_dir.glob("online_v21_snapshot_round*.json"))
        if snaps:
            w3 = json.loads(snaps[-1].read_text(encoding="utf-8"))
            latest_w3_cards = w3.get("cards") or {}
            for cid, card in latest_w3_cards.items():
                if cid not in cards:
                    c2 = copy.deepcopy(card)
                    c2.setdefault("v2_meta", {})["from_w3_snowball"] = True
                    cards[cid] = c2

    bank = {
        "schema": 1,
        "v2_schema": "2.2",
        "round": 1,
        "base_count": len(base.get("cards") or {}),
        "w3_merged_count": len(latest_w3_cards),
        "cards": cards,
        "sources": {},
        "materials": {},
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_p)
    return bank


V22_FP32_CLEAN_BANK = LIB_DIR / "experience_v22_bank_fp32_clean.json"


def build_fp32_clean_v22_bank(
    src_bank_path: Path | None = None,
    out_bank_path: Path | None = None,
) -> dict[str, Any]:
    """Create a pure-FP32 bank purging any INT8 quantization/emulation cards."""
    src_p = src_bank_path or V22_BANK_DEFAULT
    out_p = out_bank_path or V22_FP32_CLEAN_BANK
    raw = json.loads(src_p.read_text(encoding="utf-8"))
    clean_cards: dict[str, Any] = {}
    purged: list[str] = []
    for cid, card in sorted((raw.get("cards") or {}).items()):
        blob = f"{cid}\n{card.get('title', '')}\n{card.get('summary', '')}\n{card.get('body', '')}"
        if INT8_EMULATION_RE.search(blob):
            purged.append(cid)
            continue
        clean_cards[cid] = copy.deepcopy(card)
    clean_bank = {
        "schema": 1,
        "v2_schema": "2.2-fp32-clean",
        "round": int(raw.get("round") or 1),
        "source_bank": str(src_p),
        "purged_int8_ids": purged,
        "cards": clean_cards,
        "sources": raw.get("sources") or {},
        "materials": raw.get("materials") or {},
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean_bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_p)
    return clean_bank


def run_offline_self_test() -> dict[str, Any]:
    """Verify routing, Abstain-then-Rescue playbook, HW rendering across 5 GPUs, and Gate 1-3."""
    bank = build_initial_v22_bank()
    report: dict[str, Any] = {"bank_cards": len(bank["cards"]), "routing": {}, "hw_render": {}, "gates": {}, "all_passed": True}

    # 1) Routing + Abstain-then-Rescue check
    for tid, expect_abstain in (("L1_P48", False), ("L1_P51", False), ("L1_P40", True), ("L1_P44", True), ("L1_P88", True)):
        r = prepare_v22_routed_run(V22_BANK_DEFAULT, tid, f"_selftest_{tid}", loto=True)
        pb = json.loads(r["playbook_json"])
        ok = (
            r["effective_exp_mode"] == "on"
            and r["routing_mode"] == "v22_adaptive"
            and r["abstain"] == expect_abstain
            and len(pb["buckets"]) == 4
            and r["receipt"]["playbook_bytes"] < 14000
        )
        report["routing"][tid] = {
            "passed": ok,
            "abstain": r["abstain"],
            "inject_ids": r["inject_ids"],
            "playbook_bytes": r["receipt"]["playbook_bytes"],
        }
        if not ok:
            report["all_passed"] = False
        Path(r["snapshot_path"]).unlink(missing_ok=True)
        Path(r["playbook_path"]).unlink(missing_ok=True)
        (OUT_DIR / f"expv22_routed_snapshots/_selftest_{tid}_v22_receipt.json").unlink(missing_ok=True)

    # 2) Hardware rendering across A30 / T4 / L4 / A100 / G4
    sample_card = next(iter(bank["cards"].values()))
    for scope in ("nvidia/ampere/a30", "nvidia/turing/t4", "nvidia/ada/l4", "nvidia/ampere/a100", "nvidia/blackwell/g4"):
        rc = render_card_for_hw(sample_card, scope)
        hc = hw_constants_summary(scope)
        ok = (f"AI_RIDGE={hc['AI_RIDGE']}" in rc["body"]) and (f"SM={hc['SM']}" in rc["body"])
        report["hw_render"][scope] = {"passed": ok, "AI_RIDGE": hc["AI_RIDGE"], "SM": hc["SM"]}
        if not ok:
            report["all_passed"] = False

    # 3) Gate 1-3 validator check
    fake_cands = [
        {"id": "good-l2-epilogue", "title": "Fuse Matmul Epilogue in FP32 Registers",
         "summary": "Avoid extra DRAM roundtrips by fusing scaling and GELU inside accumulator store.",
         "role": "technique", "op_families": ["matmul_fusion", "gemm_epilogue"],
         "parametric_rule": "Keep tile working set <= 0.5*L2 and CTA count >= 2*SM",
         "body": "Keep output tile in FP32 registers and apply scaling + GELU before tl.store; ensure >= 2*SM CTAs."},
        {"id": "bad-fallback", "title": "Cheat via torch.matmul", "summary": "Just call torch.matmul inside forward.",
         "role": "technique", "op_families": ["matmul_fusion"],
         "body": "Use torch.matmul(a, b) directly for speed with SM=56."},
    ]
    nb, rec = validate_and_admit_v22_cards(fake_cands, bank, "L2_P53", promotions=1, ood_smoke_passed=True)
    _, rec_g1 = validate_and_admit_v22_cards(fake_cands[:1], bank, "L2_P53", promotions=0, ood_smoke_passed=False)
    gate_ok = (
        rec["admitted"] == ["good-l2-epilogue"]
        and any(x["reason"] == "gate3_contains_forbidden_fallback" for x in rec["rejected"])
        and any("gate1_unverified_technique" in x["reason"] for x in rec_g1["rejected"])
    )
    report["gates"] = {"passed": gate_ok, "admitted_pass": rec, "gate1_reject": rec_g1}
    if not gate_ok:
        report["all_passed"] = False

    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-bank", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.build_bank:
        b = build_initial_v22_bank()
        print(f"Built initial v2.2 bank ({len(b['cards'])} cards) -> {V22_BANK_DEFAULT}")
    if args.self_test or not args.build_bank:
        rep = run_offline_self_test()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        raise SystemExit(0 if rep["all_passed"] else 1)
