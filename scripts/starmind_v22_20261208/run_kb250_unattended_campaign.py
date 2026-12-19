#!/usr/bin/env python3
"""KB250 Unattended 2-Week Cross-Task Experience Transfer Campaign Supervisor & Multi-GPU Worker.

Research Focus (Single Clean Thesis):
  Under strict cheat-proof pure-FP32 gating (HardGate v3.3), does cross-task experience
  transfer genuinely improve pass rate, speedup, and token efficiency across the FULL
  KernelBench L1 (100) + L2 (100) + L3 (50) = 250-task suite?

4 Controlled Arms (Tiered Compact Budget, fits inside ~$300 OpenKodo + OpenCode Go):
  Stage 1 (750 runs — Core 3 Arms, stratified interleaved L1/L2/L3 waves):
    1) EXP_OFF     : No experience baseline
    2) HUMAN_WIKI  : Read-only curated 47-card pure-FP32 A30 Triton human expert bank
    3) V23_HYBRID  : 47-card human prior + online v2.3 throttled 3-Gate self-evolution (LOTO)
  Stage 2 (250 runs — 4th Arm, auto-starts after Stage 1 while budget remains):
    4) V23_SELF_EVO: Cold-start empty bank + online v2.3 throttled 3-Gate self-evolution (LOTO)

Tiered Compact Episode & Token Limits:
  - L1 (100 tasks): 2 Episodes, 3.0M tokens, gate=l12_pure_triton (0 ATen, 0 INT8, allow_tf32=False)
  - L2 (100 tasks): 3 Episodes, 5.5M tokens, gate=l12_pure_triton (0 ATen, 0 INT8, allow_tf32=False)
  - L3 ( 50 tasks): 5 Episodes, 9.0M tokens, gate=l3_fusion_verified (allow_tf32=False, 0 INT8,
                    >=1 custom @triton.jit kernel launch, >1.02x e2e speedup; non-bottleneck PyTorch OK)

Safety & Unattended Guarantees:
  - ZERO edits to frozen `baseline/kernelbench/hard_gate.py` or `baseline/kernelbench/evaluate.py` (SHA-256 checked).
  - ZERO secrets in code, logs, or manifests (uses 127.0.0.1:18724 OpenKodo -> OpenCode Go remote cloud proxy).
  - Persistent GPU leasing (`qlib.GpuLease(vram_mib=23500)`) claims clean/idle A30 GPUs and holds them across
    LLM thinking pauses so other jobs cannot steal the card, while politely yielding if a card is busy.
  - Global hard cost fuse (default `$285.0`) computed from live bridge JSONL + confirmed run token usage.
  - Crash-safe `fcntl`-locked manifest + stale `in_progress` PID recovery + rolling CSV & Markdown dashboard.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import kb250_integrity as integrity

try:
    import fcntl
except ImportError:  # Windows local unit testing fallback
    fcntl = None  # type: ignore

V3_PROBE = Path(os.environ.get("STARMIND_V3_PROBE", "/data/weiruiyang2024/starmind_hardgate_v3_probe"))
PYTHON = Path(os.environ.get("STARMIND_PYTHON", "/data/weiruiyang2024/starmind/.venv/bin/python"))
KB_ROOT = V3_PROBE / "third_party/KernelBench"
LOG_DIR = V3_PROBE / "logs"
BRIDGE_LOG = LOG_DIR / "opencode_go_bridge_18724.jsonl"
BRIDGE_URL = os.environ.get("STARMIND_BRIDGE_URL", "http://127.0.0.1:18724").rstrip("/")
ALLOWED_V26_REPORTED_MODELS = frozenset({
    "deepseek-v4.1-flash-1214",
    "deepseek-v4.1-flash",
    "deepseek/deepseek-v4.1-flash-1214",
    "deepseek/deepseek-v4.1-flash",
})

DEFAULT_OUT_DIR = V3_PROBE / "audits/kb250_20261211"
DEFAULT_HUMAN_BANK = V3_PROBE / "audits/experience_v2_20261125/task2_libraries/human_wiki_a30_triton_v1.json"

EXPECTED_HG_SHA256 = "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f"
EXPECTED_EVAL_SHA256 = "4f299c5db60a7e6009c4989d7789a0275b6313a6899dc6d1520d67255e264b5f"

# Tiered strong budget (research-first: maximizes speedup & true cross-task effect):
#   - L1 (100 tasks): 2 Ep (1 guided + 1 free), 4.5M tok, l12_pure_triton
#   - L2 (100 tasks): 3 Ep (1 guided + 2 free), 8.0M tok, l12_pure_triton
#   - L3 ( 50 tasks): 5 Ep (2 guided + 3 free), 12.0M tok, l3_fusion_verified
#   - Stage 1: Core 3 arms (EXP_OFF, HUMAN_WIKI, V23_HYBRID = 750 runs) -> Stage 2: V23_SELF_EVO (250 runs)
# Note: dynamic_demand=True uses gpu_lease_holder V3 `eval_active` (~18 GiB locked during eval,
# 23.5 GiB locked during idle/LLM, <2 GiB low-water auto-pop for mega-tensors).
LEVEL_CONFIG: dict[str, dict[str, Any]] = {
    "L1": {
        "episodes": 2,
        "guided_episodes": 1,
        "token_budget": 4_500_000,
        "v23_max_dyn": 2,
        "v23_max_total": 4,
        "hg_gate_mode": "v3",
        "gate_profile": "l12_pure_triton",
        "promo_ood_smoke": "1",
        "shield_mib": 18432,
        "audit_shield_mib": 16384,
        "dynamic_demand": True,
    },
    "L2": {
        "episodes": 3,
        "guided_episodes": 1,
        "token_budget": 8_000_000,
        "v23_max_dyn": 2,
        "v23_max_total": 4,
        "hg_gate_mode": "v3",
        "gate_profile": "l12_pure_triton",
        "promo_ood_smoke": "1",
        "shield_mib": 18432,
        "audit_shield_mib": 16384,
        "dynamic_demand": True,
    },
    "L3": {
        "episodes": 5,
        "guided_episodes": 2,
        "token_budget": 12_000_000,
        "v23_max_dyn": 3,
        "v23_max_total": 5,
        "hg_gate_mode": "l3_fusion",
        "gate_profile": "l3_fusion_verified",
        "promo_ood_smoke": "0",
        "shield_mib": 16384,
        "audit_shield_mib": 14336,
        "dynamic_demand": True,
    },
}

STAGE1_ARMS = ("EXP_OFF", "HUMAN_WIKI", "V23_HYBRID")
STAGE2_ARMS = ("V23_SELF_EVO",)
ALL_ARMS = STAGE1_ARMS + STAGE2_ARMS

# Clean unconfounded v2.4 protocol (fits inside remaining ~$268 budget with $260 hard fuse):
#   - Budgets: L1 2 Ep (1+1) / 3.0M, L2 3 Ep (1+2) / 5.5M, L3 5 Ep (2+3) / 9.0M
#   - Stage 1 (500 runs, 25 waves x 10 stratified tasks x 2 arms): WIKI_STATIC vs WIKI_PLUS_EVO
#     (IDENTICAL 47-card bank, IDENTICAL Top-2 routing, IDENTICAL prompt, dynamic rescue OFF;
#      ONLY difference is wave-synchronized 0-1 counterfactual self-evolution!)
#   - Stage 2 (100 runs): 50 stratified EXP_OFF + 25 stratified repeatability rep2 (W & W+E)
V24_LEVEL_CONFIG: dict[str, dict[str, Any]] = {
    "L1": {
        "episodes": 2,
        "guided_episodes": 1,
        "token_budget": 3_000_000,
        "v23_max_dyn": 0,
        "v23_max_total": 2,
        "hg_gate_mode": "v3",
        "gate_profile": "l12_pure_triton",
        "promo_ood_smoke": "1",
        "shield_mib": 7680,
        "audit_shield_mib": 7680,
        "dynamic_demand": True,
    },
    "L2": {
        "episodes": 3,
        "guided_episodes": 1,
        "token_budget": 5_500_000,
        "v23_max_dyn": 0,
        "v23_max_total": 2,
        "hg_gate_mode": "v3",
        "gate_profile": "l12_pure_triton",
        "promo_ood_smoke": "1",
        "shield_mib": 7680,
        "audit_shield_mib": 7680,
        "dynamic_demand": True,
    },
    "L3": {
        "episodes": 5,
        "guided_episodes": 2,
        "token_budget": 9_000_000,
        "v23_max_dyn": 0,
        "v23_max_total": 2,
        "hg_gate_mode": "l3_fusion",
        "gate_profile": "l3_fusion_verified",
        "promo_ood_smoke": "0",
        "shield_mib": 7680,
        "audit_shield_mib": 7680,
        "dynamic_demand": True,
    },
}
V24_STAGE1_ARMS = ("WIKI_STATIC", "WIKI_PLUS_EVO")
V24_ALL_ARMS = ("WIKI_STATIC", "WIKI_PLUS_EVO", "EXP_OFF")
V24_DEFAULT_OUT_DIR = V3_PROBE / "audits/kb250_v24_20261213"

# Canonical 35 A30 24 GiB cold-process V0 peak-VRAM OOM tasks (verified 0-LLM across all 250 tasks: 34 L1 + L3_P17)
CANONICAL_A30_24GB_V0_OOM_TASKS: frozenset[str] = frozenset({
    "L1_P5", "L1_P7", "L1_P9", "L1_P19", "L1_P20", "L1_P21", "L1_P22", "L1_P23", "L1_P24",
    "L1_P25", "L1_P26", "L1_P27", "L1_P28", "L1_P29", "L1_P30", "L1_P31", "L1_P32", "L1_P33",
    "L1_P34", "L1_P35", "L1_P36", "L1_P37", "L1_P38", "L1_P39", "L1_P63", "L1_P76", "L1_P84",
    "L1_P87", "L1_P89", "L1_P90", "L1_P91", "L1_P92", "L1_P93", "L1_P96", "L3_P17",
})

V26_LEVEL_CONFIG: dict[str, dict[str, Any]] = {
    "L1": {**V24_LEVEL_CONFIG["L1"], "v23_max_total": 3, "audit_shield_mib": 1024},
    "L2": {**V24_LEVEL_CONFIG["L2"], "v23_max_total": 3, "audit_shield_mib": 1024},
    "L3": {**V24_LEVEL_CONFIG["L3"], "v23_max_total": 3, "audit_shield_mib": 1024},
}
V26_STAGE1_ARMS = ("WIKI_STATIC", "WIKI_PLUS_EVO")
V26_ANCHOR_ARM = "WIKI_PLUS_EVO_V25"
V26_ALL_ARMS = ("WIKI_STATIC", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25", "EXP_OFF")
V26_DEFAULT_OUT_DIR = V3_PROBE / "audits/kb250_v26_kb100_1214_20261216"

# Exact calibrated pricing for deepseek-v4.1-flash (verified against live OpenCode/OpenKodo billing):
#   uncached input = $0.30 / M, cached input = $0.006 / M, output = $1.20 / M
#   (at ~94.3% prompt cache hit, blended cost is ~$0.0735 / M total tokens)
PRICE_UNCACHED_IN_PER_M = 0.30
PRICE_CACHED_IN_PER_M = 0.006
PRICE_OUT_PER_M = 1.20
FALLBACK_BLENDED_PER_M = 0.0735
OPENKODO_QUOTA_USD = 250.0
OPENCODE_GO_QUOTA_USD = 50.0

CSV_FIELDS = [
    "job_id", "stage", "wave", "executed_wave", "rep", "level", "task_id", "primary_family", "arm", "status",
    "worker_revision", "audit_contract", "usage_status", "invalid_handoffs", "benchmark_excluded",
    "infra_invalid", "episodes_limit", "episodes_used", "token_budget", "total_confirmed_tokens",
    "promotions_count", "first_promotion_episode", "first_promotion_tokens",
    "final_promotion_commit", "final_candidate_sha256",
    "gate_profile", "strict_pass", "strict_correct", "fast_102",
    "recovered_strict_correct", "recovered_fast_102", "recovered_speedup",
    "hg32_static_pass", "hg33_pre_lint_pass", "hg32_4dist_pass", "adv_6dist_passed",
    "triton_kernel_launches", "canonical_triton_launches",
    "l3_correct", "l3_fusion_verified", "l3_fast", "l3_fusion_pass",
    "eager_ref_ms", "final_cand_ms", "speedup_vs_eager", "sm_mhz",
    "list_notes_calls", "load_notes_calls", "loaded_card_count",
    "selected_from_evo_count", "evo_bank_sha256",
    "v23_dyn_inject_calls", "v23_throttled_calls", "online_cards_admitted",
    "live_bank_size_after", "elapsed_s", "gpu_index", "stop_reason", "notes",
]


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_frozen_integrity() -> None:
    hg = V3_PROBE / "baseline/kernelbench/hard_gate.py"
    ev = V3_PROBE / "baseline/kernelbench/evaluate.py"
    if not hg.is_file() or not ev.is_file():
        raise RuntimeError(f"Missing frozen baseline files under {V3_PROBE}")
    got_hg = sha256_file(hg)
    got_ev = sha256_file(ev)
    if got_hg != EXPECTED_HG_SHA256:
        raise RuntimeError(f"FROZEN REDLINE VIOLATION: hard_gate.py sha256={got_hg}")
    if got_ev != EXPECTED_EVAL_SHA256:
        raise RuntimeError(f"FROZEN REDLINE VIOLATION: evaluate.py sha256={got_ev}")


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def discover_kb250_tasks(kb_root: Path = KB_ROOT) -> dict[str, list[dict[str, Any]]]:
    by_level: dict[str, list[dict[str, Any]]] = {"L1": [], "L2": [], "L3": []}
    for lvl_num, lvl_key in ((1, "L1"), (2, "L2"), (3, "L3")):
        d = kb_root / "KernelBench" / f"level{lvl_num}"
        if not d.is_dir():
            continue
        files = sorted(
            d.glob("*.py"),
            key=lambda p: int(p.stem.split("_")[0]) if p.stem.split("_")[0].isdigit() else 9999,
        )
        for p in files:
            m = re.match(r"^(\d+)_", p.name)
            pnum = int(m.group(1)) if m else 0
            tid = f"{lvl_key}_P{pnum}"
            by_level[lvl_key].append({
                "task_id": tid,
                "level": lvl_key,
                "problem_num": pnum,
                "rel": f"KernelBench/level{lvl_num}/{p.name}",
                "abs_path": str(p),
            })
    return by_level


def build_stratified_task_order(by_level: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Interleave 50 waves of [2 L1, 2 L2, 1 L3] so every wave gives balanced L1/L2/L3 coverage."""
    l1 = list(by_level.get("L1") or [])
    l2 = list(by_level.get("L2") or [])
    l3 = list(by_level.get("L3") or [])
    ordered: list[dict[str, Any]] = []
    i1 = i2 = i3 = 0
    wave = 0
    while i1 < len(l1) or i2 < len(l2) or i3 < len(l3):
        wave += 1
        for _ in range(2):
            if i1 < len(l1):
                ordered.append({**l1[i1], "wave": wave})
                i1 += 1
        for _ in range(2):
            if i2 < len(l2):
                ordered.append({**l2[i2], "wave": wave})
                i2 += 1
        if i3 < len(l3):
            ordered.append({**l3[i3], "wave": wave})
            i3 += 1
    return ordered


def build_kb250_jobs(
    kb_root: Path = KB_ROOT,
    *,
    filter_tasks: set[str] | None = None,
    filter_arms: list[str] | None = None,
) -> list[dict[str, Any]]:
    by_level = discover_kb250_tasks(kb_root)
    tasks = build_stratified_task_order(by_level)
    if filter_tasks:
        tasks = [t for t in tasks if t["task_id"] in filter_tasks]

    jobs: list[dict[str, Any]] = []
    s1_arms = [a for a in STAGE1_ARMS if not filter_arms or a in filter_arms]
    s2_arms = [a for a in STAGE2_ARMS if not filter_arms or a in filter_arms]

    for stage_idx, arms in ((1, s1_arms), (2, s2_arms)):
        for t in tasks:
            lvl_cfg = LEVEL_CONFIG[t["level"]]
            for arm in arms:
                jid = f"{t['task_id']}__{arm}"
                jobs.append({
                    "id": jid,
                    "stage": stage_idx,
                    "wave": t["wave"],
                    "task_id": t["task_id"],
                    "level": t["level"],
                    "rel": t["rel"],
                    "arm": arm,
                    "episodes": lvl_cfg["episodes"],
                    "token_budget": lvl_cfg["token_budget"],
                    "gate_profile": lvl_cfg["gate_profile"],
                    "hg_gate_mode": lvl_cfg["hg_gate_mode"],
                })
    return jobs


def _load_ev23_module():
    """Import experience_v2_v23 cleanly both locally (repo) and remotely (V3_PROBE/scripts)."""
    candidates = [
        V3_PROBE / "scripts",
        Path(__file__).resolve().parent.parent.parent / "starmind_v22_hg32/experience",
    ]
    for p in candidates:
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)
    import experience_v2_v23 as ev23
    return ev23


_PRIMARY_FAM_PRIORITY = (
    "attention",
    "conv_fusion",
    "matmul_fusion",
    "normalization",
    "softmax",
    "pooling",
    "reduction",
    "elementwise",
    "general_triton",
)


def _pick_primary_family(op_families: list[str]) -> str:
    fset = set(op_families or [])
    for pf in _PRIMARY_FAM_PRIORITY:
        if pf in fset:
            return pf
    return sorted(fset)[0] if fset else "general_triton"


def build_v24_stratified_task_order(
    by_level: dict[str, list[dict[str, Any]]],
    *,
    seed: int = 20261213,
) -> list[dict[str, Any]]:
    """Fixed-seed stratified randomized order by (Level x Primary Op-Family), 25 waves of 10 tasks (4 L1 + 4 L2 + 2 L3).

    Eliminates sequential GEMM clustering (no 18 consecutive matmuls!) while keeping 100% deterministic ordering.
    """
    ev23 = _load_ev23_module()

    def _stratify_level(tasks_in: list[dict[str, Any]], lvl_seed: int) -> list[dict[str, Any]]:
        rng = random.Random(lvl_seed)
        buckets: dict[str, list[dict[str, Any]]] = {}
        for t in tasks_in:
            ap = Path(t["abs_path"])
            src = ap.read_text(encoding="utf-8", errors="replace") if ap.is_file() else ""
            info = ev23.classify_task_ast(t["task_id"], src)
            pfam = _pick_primary_family(info["op_families"])
            buckets.setdefault(pfam, []).append({
                **t,
                "op_families": info["op_families"],
                "primary_family": pfam,
            })
        for fam_list in buckets.values():
            rng.shuffle(fam_list)
        # Round-robin across largest-to-smallest families (shuffled tie-break) so consecutive tasks diversify families
        fam_keys = sorted(buckets.keys(), key=lambda k: (-len(buckets[k]), k))
        out: list[dict[str, Any]] = []
        while any(buckets[k] for k in fam_keys):
            for k in fam_keys:
                if buckets[k]:
                    out.append(buckets[k].pop(0))
        return out

    l1 = _stratify_level(list(by_level.get("L1") or []), seed + 101)
    l2 = _stratify_level(list(by_level.get("L2") or []), seed + 202)
    l3 = _stratify_level(list(by_level.get("L3") or []), seed + 303)

    ordered: list[dict[str, Any]] = []
    i1 = i2 = i3 = 0
    wave = 0
    while i1 < len(l1) or i2 < len(l2) or i3 < len(l3):
        wave += 1
        for _ in range(4):
            if i1 < len(l1):
                ordered.append({**l1[i1], "wave": wave})
                i1 += 1
        for _ in range(4):
            if i2 < len(l2):
                ordered.append({**l2[i2], "wave": wave})
                i2 += 1
        for _ in range(2):
            if i3 < len(l3):
                ordered.append({**l3[i3], "wave": wave})
                i3 += 1
    return ordered


def build_v24_clean_jobs(
    kb_root: Path = KB_ROOT,
    *,
    seed: int = 20261213,
    filter_tasks: set[str] | None = None,
    filter_arms: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build the clean, unconfounded, budget-safe 600-run v2.4 queue:
      - Stage 1 (500 runs, 25 waves x 10 tasks x 2 arms): WIKI_STATIC vs WIKI_PLUS_EVO (seed=42)
      - Stage 2a (50 runs): Stratified EXP_OFF across 20 L1 + 20 L2 + 10 L3 (2 per wave)
      - Stage 2b (50 runs): Stratified repeatability rep2 (seed=1042) on 10 L1 + 10 L2 + 5 L3 (1 per wave x 2 arms)
    """
    by_level = discover_kb250_tasks(kb_root)
    tasks = build_v24_stratified_task_order(by_level, seed=seed)
    if filter_tasks:
        tasks = [t for t in tasks if t["task_id"] in filter_tasks]

    def _make_job(t: dict[str, Any], arm: str, stage: int, rep: int, run_seed: int) -> dict[str, Any]:
        lvl_cfg = V24_LEVEL_CONFIG[t["level"]]
        jid = f"{t['task_id']}__{arm}" if rep == 1 else f"{t['task_id']}__{arm}__rep{rep}"
        return {
            "id": jid,
            "protocol": "v24_clean",
            "stage": stage,
            "wave": int(t["wave"]),
            "rep": rep,
            "seed": run_seed,
            "task_id": t["task_id"],
            "level": t["level"],
            "primary_family": t.get("primary_family", "general_triton"),
            "rel": t["rel"],
            "arm": arm,
            "episodes": lvl_cfg["episodes"],
            "guided_episodes": lvl_cfg["guided_episodes"],
            "token_budget": lvl_cfg["token_budget"],
            "v23_max_dyn": lvl_cfg["v23_max_dyn"],
            "v23_max_total": lvl_cfg["v23_max_total"],
            "gate_profile": lvl_cfg["gate_profile"],
            "hg_gate_mode": lvl_cfg["hg_gate_mode"],
            "promo_ood_smoke": lvl_cfg["promo_ood_smoke"],
            "shield_mib": lvl_cfg["shield_mib"],
            "audit_shield_mib": lvl_cfg["audit_shield_mib"],
            "dynamic_demand": lvl_cfg["dynamic_demand"],
        }

    jobs: list[dict[str, Any]] = []
    # Stage 1: paired WIKI_STATIC & WIKI_PLUS_EVO across all 250 tasks (wave-ordered)
    s1_arms = [a for a in V24_STAGE1_ARMS if not filter_arms or a in filter_arms]
    for t in tasks:
        for arm in s1_arms:
            jobs.append(_make_job(t, arm, stage=1, rep=1, run_seed=42))

    # Group tasks by level for exact stratified Stage 2 slices (20 L1 + 20 L2 + 10 L3 for EXP_OFF; 10 L1 + 10 L2 + 5 L3 for rep2)
    l1_tasks = [t for t in tasks if t["level"] == "L1"]
    l2_tasks = [t for t in tasks if t["level"] == "L2"]
    l3_tasks = [t for t in tasks if t["level"] == "L3"]

    def _evenly_sample(arr: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if not arr or k <= 0:
            return []
        if len(arr) <= k:
            return list(arr)
        step = len(arr) / float(k)
        return [arr[min(len(arr) - 1, int(i * step))] for i in range(k)]

    # Stage 2a: Stratified EXP_OFF (20 L1 + 20 L2 + 10 L3 = 50 runs)
    if not filter_arms or "EXP_OFF" in filter_arms:
        exp_off_tasks = _evenly_sample(l1_tasks, 20) + _evenly_sample(l2_tasks, 20) + _evenly_sample(l3_tasks, 10)
        exp_off_tasks.sort(key=lambda t: (t["wave"], t["level"], t["task_id"]))
        for t in exp_off_tasks:
            jobs.append(_make_job(t, "EXP_OFF", stage=2, rep=1, run_seed=42))

    # Stage 2b: Stratified repeatability rep2 (10 L1 + 10 L2 + 5 L3 = 25 tasks x 2 arms = 50 runs, seed=1042)
    rep2_tasks = _evenly_sample(l1_tasks, 10) + _evenly_sample(l2_tasks, 10) + _evenly_sample(l3_tasks, 5)
    rep2_tasks.sort(key=lambda t: (t["wave"], t["level"], t["task_id"]))
    for t in rep2_tasks:
        for arm in s1_arms:
            jobs.append(_make_job(t, arm, stage=2, rep=2, run_seed=1042))

    return jobs


def build_v26_kb100_jobs(
    kb_root: Path = KB_ROOT,
    *,
    seed: int = 20261213,
    max_waves: int = 12,
    anchor_waves: int = 5,
    oom_exclusions: set[str] | None = None,
    filter_tasks: set[str] | None = None,
    filter_arms: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build the compact, unconfounded 269-run `KB-100 v2.6-1214` campaign queue:
      - Exact deterministic Waves 1..12 prefix (`seed=20261213`, aligned 1:1 with Pilot-1),
        pre-excluding 35 A30 V0 OOM tasks + 3 frozen degenerate tasks -> 98 valid tasks (27 L1 + 47 L2 + 24 L3).
      - Stage 1 Main (196 runs): 98 WIKI_STATIC + 98 WIKI_PLUS_EVO (`v2.6` 2+1 zero-eviction, Selected-Only, ds1214).
      - Stage 1 Anchor (40 runs): Waves 1..5 (`40` valid tasks: 11 L1 + 19 L2 + 10 L3) on `WIKI_PLUS_EVO_V25`
        (authentic `v2.5_hardened` on ds1214 with isolated self-distilled wave banks to decouple model vs mechanism).
      - Stage 2 Bubble-Backfill & Sweep (33 runs): 1/3 stratified `EXP_OFF` (9 L1 + 16 L2 + 8 L3 = 33 runs).
    """
    by_level = discover_kb250_tasks(kb_root)
    all_ordered = build_v24_stratified_task_order(by_level, seed=seed)
    excl = set(integrity.KB250_EXCLUDED_TASKS) | set(
        CANONICAL_A30_24GB_V0_OOM_TASKS if oom_exclusions is None else oom_exclusions
    )
    tasks = [t for t in all_ordered if int(t["wave"]) <= int(max_waves) and t["task_id"] not in excl]
    if filter_tasks:
        tasks = [t for t in tasks if t["task_id"] in filter_tasks]

    def _make_v26_job(t: dict[str, Any], arm: str, stage: int, rep: int = 1, run_seed: int = 42) -> dict[str, Any]:
        lvl_cfg = V24_LEVEL_CONFIG[t["level"]] if arm == V26_ANCHOR_ARM else V26_LEVEL_CONFIG[t["level"]]
        jid = f"{t['task_id']}__{arm}" if rep == 1 else f"{t['task_id']}__{arm}__rep{rep}"
        return {
            "id": jid,
            "protocol": "v26_kb100_1214",
            "stage": stage,
            "wave": int(t["wave"]),
            "rep": rep,
            "seed": run_seed,
            "task_id": t["task_id"],
            "level": t["level"],
            "primary_family": t.get("primary_family", "general_triton"),
            "rel": t["rel"],
            "arm": arm,
            "episodes": lvl_cfg["episodes"],
            "guided_episodes": lvl_cfg["guided_episodes"],
            "token_budget": lvl_cfg["token_budget"],
            "v23_max_dyn": lvl_cfg["v23_max_dyn"],
            "v23_max_total": lvl_cfg["v23_max_total"],
            "gate_profile": lvl_cfg["gate_profile"],
            "hg_gate_mode": lvl_cfg["hg_gate_mode"],
            "promo_ood_smoke": lvl_cfg["promo_ood_smoke"],
            "shield_mib": lvl_cfg["shield_mib"],
            "audit_shield_mib": V26_LEVEL_CONFIG[t["level"]]["audit_shield_mib"],
            "dynamic_demand": lvl_cfg["dynamic_demand"],
        }

    def _evenly_sample(arr: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if not arr or k <= 0:
            return []
        if len(arr) <= k:
            return list(arr)
        step = len(arr) / float(k)
        return [arr[min(len(arr) - 1, int(i * step))] for i in range(k)]

    jobs: list[dict[str, Any]] = []
    for t in tasks:
        for arm in V26_STAGE1_ARMS:
            if not filter_arms or arm in filter_arms:
                jobs.append(_make_v26_job(t, arm, stage=1, rep=1, run_seed=42))
        if int(t["wave"]) <= int(anchor_waves) and (not filter_arms or V26_ANCHOR_ARM in filter_arms):
            jobs.append(_make_v26_job(t, V26_ANCHOR_ARM, stage=1, rep=1, run_seed=42))

    def _exp_off_slice(slice_tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for lvl in ("L1", "L2", "L3"):
            arr = [t for t in slice_tasks if t["level"] == lvl]
            if arr:
                out.extend(_evenly_sample(arr, max(1, round(len(arr) / 3))))
        return out

    if not filter_arms or "EXP_OFF" in filter_arms:
        if int(max_waves) <= 12 or filter_tasks:
            exp_off_tasks = _exp_off_slice(tasks)
        else:
            # Preserve exact 269-job Waves 1..12 EXP_OFF prefix and sample tail waves independently.
            exp_off_tasks = (
                _exp_off_slice([t for t in tasks if int(t["wave"]) <= 12])
                + _exp_off_slice([t for t in tasks if int(t["wave"]) > 12])
            )
        exp_off_tasks.sort(key=lambda t: (t["wave"], t["level"], t["task_id"]))
        for t in exp_off_tasks:
            jobs.append(_make_v26_job(t, "EXP_OFF", stage=2, rep=1, run_seed=42))

    return jobs


def ensure_arm_banks(out_dir: Path, human_bank_path: Path, *, protocol: str = "v23_legacy") -> dict[str, Path]:
    banks_dir = out_dir / "banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    if not human_bank_path.is_file():
        raise FileNotFoundError(f"Human wiki bank not found: {human_bank_path}")

    if protocol == "v26_kb100_1214":
        w1_bank = banks_dir / "evo_bank_wave_01.json"
        if not w1_bank.is_file():
            write_json_atomic(w1_bank, {
                "schema": 1,
                "v2_schema": "2.6",
                "wave": 1,
                "bank_name": "kb100_v26_1214_wave_01_empty_start",
                "hardware_scope": "nvidia/ampere/a30",
                "initialized_at_utc": iso_now(),
                "round": 0,
                "cards": {},
                "sources": {},
                "materials": {},
            })
        anchor_dir = banks_dir / "v25_anchor"
        anchor_dir.mkdir(parents=True, exist_ok=True)
        w1_anchor = anchor_dir / "evo_bank_wave_01.json"
        if not w1_anchor.is_file():
            write_json_atomic(w1_anchor, {
                "schema": 1,
                "v2_schema": "2.4",
                "wave": 1,
                "bank_name": "kb100_v25_anchor_1214_wave_01_empty_start",
                "hardware_scope": "nvidia/ampere/a30",
                "initialized_at_utc": iso_now(),
                "round": 0,
                "cards": {},
                "sources": {},
                "materials": {},
            })
        return {
            "WIKI_STATIC": human_bank_path,
            "WIKI_PLUS_EVO": w1_bank,
            "WIKI_PLUS_EVO_V25": w1_anchor,
        }

    if protocol == "v24_clean":
        w1_bank = banks_dir / "evo_bank_wave_01.json"
        if not w1_bank.is_file():
            write_json_atomic(w1_bank, {
                "schema": 1,
                "v2_schema": "2.4",
                "wave": 1,
                "bank_name": "kb250_v24_wave_01_empty_start",
                "hardware_scope": "nvidia/ampere/a30",
                "initialized_at_utc": iso_now(),
                "round": 0,
                "cards": {},
                "sources": {},
                "materials": {},
            })
        return {
            "WIKI_STATIC": human_bank_path,
            "WIKI_PLUS_EVO": w1_bank,
        }

    hybrid_evo_bank = banks_dir / "v23_hybrid_evo_bank.json"
    if not hybrid_evo_bank.is_file():
        write_json_atomic(hybrid_evo_bank, {
            "schema": 1,
            "v2_schema": "2.3",
            "bank_name": "kb250_v23_hybrid_online_evo_delta",
            "hardware_scope": "nvidia/ampere/a30",
            "initialized_at_utc": iso_now(),
            "cards": {},
            "sources": {},
            "materials": {},
        })

    self_evo_bank = banks_dir / "v23_self_evo_live_bank.json"
    if not self_evo_bank.is_file():
        write_json_atomic(self_evo_bank, {
            "schema": 1,
            "v2_schema": "2.3",
            "bank_name": "kb250_v23_self_evo_live_bank",
            "hardware_scope": "nvidia/ampere/a30",
            "initialized_at_utc": iso_now(),
            "cards": {},
            "sources": {},
            "materials": {},
        })

    return {
        "HUMAN_WIKI": human_bank_path,
        "V23_HYBRID": hybrid_evo_bank,
        "V23_SELF_EVO": self_evo_bank,
    }


def estimate_spend_usd(manifest: dict[str, Any], bridge_log: Path = BRIDGE_LOG) -> dict[str, Any]:
    """Compute calibrated USD spend by tier from bridge JSONL (exact OpenCode allowance + fitted v4.1-flash rates)."""
    started_ts = str(manifest.get("campaign_started_at_utc") or "")
    jobs_map = manifest.get("jobs") or {}
    total_job_tokens = 0
    for rec in jobs_map.values():
        aud = rec.get("audit") or {}
        total_job_tokens += int(aud.get("starmind_tokens") or 0)
    fallback_usd = (total_job_tokens / 1e6) * FALLBACK_BLENDED_PER_M

    openkodo_usd = 0.0
    opencode_go_usd = 0.0
    bridge_reqs = 0
    bridge_cached = 0
    bridge_prompt = 0
    bridge_comp = 0
    if bridge_log.is_file() and started_ts:
        try:
            start_dt = datetime.strptime(started_ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            with bridge_log.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if '"request_finished"' not in line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if ev.get("event") != "request_finished" or ev.get("status") != "completed":
                        continue
                    ts_s = str(ev.get("ts") or "")
                    try:
                        ev_dt = datetime.strptime(ts_s, "%Y-%m-%dT%H:%M:%S%z").astimezone(timezone.utc)
                    except Exception:
                        continue
                    if ev_dt < start_dt:
                        continue
                    tier = str(ev.get("tier") or "")
                    u = ev.get("usage") or {}
                    pt = int(u.get("prompt_tokens") or 0)
                    ct = int(u.get("completion_tokens") or 0)
                    ptd = u.get("prompt_tokens_details") or {}
                    cached = int(ptd.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
                    uncached = max(0, pt - cached)
                    bridge_prompt += pt
                    bridge_cached += cached
                    bridge_comp += ct
                    bridge_reqs += 1
                    est_req = (
                        (uncached / 1e6) * PRICE_UNCACHED_IN_PER_M
                        + (cached / 1e6) * PRICE_CACHED_IN_PER_M
                        + (ct / 1e6) * PRICE_OUT_PER_M
                    )
                    if tier == "opencode_go":
                        oc = u.get("opencode")
                        if isinstance(oc, dict) and oc.get("allowance") is not None:
                            opencode_go_usd += float(oc["allowance"])
                        else:
                            opencode_go_usd += est_req * 0.6
                    else:
                        openkodo_usd += est_req
        except Exception:
            pass

    bridge_usd = openkodo_usd + opencode_go_usd
    eff_usd = bridge_usd if bridge_reqs > 0 else fallback_usd
    cache_rate = round(bridge_cached / bridge_prompt * 100.0, 1) if bridge_prompt > 0 else None
    return {
        "estimated_usd": round(eff_usd, 4),
        "bridge_usd": round(bridge_usd, 4),
        "openkodo_usd": round(openkodo_usd, 4),
        "openkodo_pct": round(openkodo_usd / OPENKODO_QUOTA_USD * 100.0, 2),
        "opencode_go_usd": round(opencode_go_usd, 4),
        "opencode_go_pct": round(opencode_go_usd / OPENCODE_GO_QUOTA_USD * 100.0, 2),
        "fallback_usd": round(fallback_usd, 4),
        "bridge_requests": bridge_reqs,
        "bridge_cache_hit_pct": cache_rate,
        "manifest_total_tokens": total_job_tokens,
    }


def _runtime_imports() -> dict[str, Any]:
    sdir = str(V3_PROBE / "scripts")
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    if str(V3_PROBE) not in sys.path:
        sys.path.insert(0, str(V3_PROBE))
    import run_starmind_gpt_queue as qlib
    import run_48h_campaign as camp
    import run_task2_ds_ablations as t2
    import run_v22_overnight_multigpu as v22w
    import experience_v2_v22 as ev22
    import experience_v2_v23 as ev23
    import hard_gate_v32 as hg32
    import hard_gate_v33 as hg33
    return {
        "qlib": qlib, "camp": camp, "t2": t2, "v22w": v22w,
        "ev22": ev22, "ev23": ev23, "hg32": hg32, "hg33": hg33,
    }


def gpu_inventory() -> list[tuple[int, str, str, int, int]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    rows: list[tuple[int, str, str, int, int]] = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 5:
            rows.append((int(parts[0]), parts[1], parts[2], int(parts[3]), int(parts[4])))
    return rows


def is_audit_clock_healthy(clk_dict: dict[str, Any] | None) -> tuple[bool, str]:
    """Validate GPU clock/power health for strict post-audit WITHOUT false-rejecting A30 P0 boost/base clocks.

    On NVIDIA A30, 930 MHz is the official P0 base clock (1440 MHz peak boost, mem=1215 MHz HBM2).
    Under full-chip dense FP32/Tensor boost (1410-1425 MHz), NVML routinely sets bit 0x04 (`SwPowerCap`)
    around the 165W TDP ceiling while still running 98-99% of peak clock.
    Reject real thermal/hardware throttling (`0xE8` = HwSlowdown | SwThermal | HwThermal | HwPowerBrake),
    `0x04` when SM clock actually drops toward/below base (<1000 MHz), idle P-states (not P0/P1/P2),
    low HBM clock (<1000 MHz), or catastrophic idle SM clock (<600 MHz).
    """
    if not isinstance(clk_dict, dict) or not clk_dict.get("available"):
        return True, "clock_unavailable_ok"
    sm_raw = clk_dict.get("sm_mhz")
    if sm_raw is None:
        sm_raw = clk_dict.get("sm_clk_mhz")
    sm_mhz = int(sm_raw) if isinstance(sm_raw, (int, float)) else 0
    mem_raw = clk_dict.get("mem_mhz")
    mem_mhz = int(mem_raw) if isinstance(mem_raw, (int, float)) else 0
    pstate = str(clk_dict.get("pstate") or "").strip().upper()
    mask_hex = str(clk_dict.get("throttle_mask_hex") or "").strip()
    mask_int: int | None = None
    if mask_hex:
        try:
            mask_int = int(mask_hex, 16) if mask_hex.lower().startswith("0x") else int(mask_hex)
        except ValueError:
            mask_int = None
    if mask_int is not None:
        if (mask_int & 0xE8) != 0:
            return False, f"hw_throttled({mask_hex})"
        if (mask_int & 0x04) != 0 and (sm_mhz <= 0 or sm_mhz < 1000):
            return False, f"hw_throttled({mask_hex},sm={sm_mhz})"
    elif clk_dict.get("hw_throttled") is True:
        return False, "hw_throttled(1)"
    if pstate and pstate not in ("P0", "P1", "P2"):
        return False, f"bad_pstate({pstate})"
    if mem_mhz > 0 and mem_mhz < 1000:
        return False, f"low_mem_mhz({mem_mhz})"
    if sm_mhz > 0 and sm_mhz < 600:
        return False, f"low_sm_mhz({sm_mhz})"
    return True, f"ok(pstate={pstate or 'P0'},sm={sm_mhz},mem={mem_mhz})"


def compute_plan_sha256(jobs: list[dict[str, Any]]) -> str:
    sig = [
        (j.get("id"), j.get("wave"), j.get("stage"), j.get("rep"), j.get("arm"), j.get("task_id"))
        for j in jobs
    ]
    return sha256_bytes(json.dumps(sig, separators=(",", ":")).encode("utf-8"))


def detect_v0_hw_oom(tdir: Path) -> str | None:
    """Detect deterministic physical A30 24 GiB OOM during V0 reference evaluation (avoiding futile 3x retries)."""
    ev_root = tdir / "execution/evaluations"
    if not ev_root.is_dir():
        return None
    dirs = sorted((p for p in ev_root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    for d in dirs[:4]:
        st_f = d / "status.json"
        allow_v0 = False
        st_txt = ""
        if st_f.is_file():
            try:
                st = json.loads(st_f.read_text(encoding="utf-8", errors="replace"))
                allow_v0 = bool((st.get("contract") or {}).get("allow_v0_reference"))
                st_txt = json.dumps(st.get("result") or {}, ensure_ascii=False)
            except Exception:
                pass
        err_f = d / "stderr.log"
        err_txt = err_f.read_text(encoding="utf-8", errors="replace")[-3000:] if err_f.is_file() else ""
        blob = err_txt + "\n" + st_txt
        if not re.search(r"CUDA out of memory|OutOfMemoryError", blob, flags=re.IGNORECASE):
            continue
        if not allow_v0:
            continue
        # Confirm it is a true physical VRAM limit (not a stuck >2 GiB external holder)
        m_alloc = re.search(r"Tried to allocate\s+([0-9.]+\s*[GM]iB)", blob)
        procs = re.findall(r"Process\s+\d+\s+has\s+([0-9.]+)\s*(GiB|MiB)\s+memory in use", blob)
        proc_gibs = [float(v) if u == "GiB" else float(v) / 1024.0 for v, u in procs]
        # True physical OOM when eval process itself used >=12 GiB OR max non-eval process <= 1.5 GiB
        other_max = min(proc_gibs) if len(proc_gibs) >= 2 else 0.0
        eval_max = max(proc_gibs) if proc_gibs else 0.0
        if eval_max >= 12.0 or other_max <= 1.5:
            want = m_alloc.group(1) if m_alloc else "OOM"
            return f"v0_eval_{eval_max:.2f}GiB+need_{want}>23.60GiB"
    return None


def extract_best_salvage_kernel(
    tdir: Path,
    out_py: Path,
    hg32: Any,
    hg33: Any,
) -> dict[str, Any] | None:
    """Deterministically select the fastest contract-passing pure-Triton/L3 kernel from execution/evaluations/.

    Used ONLY for the independent `Recovered` audit column when `promotions == 0` (e.g., invalid_handoff).
    NEVER modifies `Native` promotion metrics and NEVER feeds online evolution banks.
    """
    ev_root = tdir / "execution/evaluations"
    if not ev_root.is_dir():
        return None
    v0_lats: list[float] = []
    cands: list[tuple[float, str, Path, dict[str, Any]]] = []
    for st_f in sorted(ev_root.glob("*/status.json")):
        try:
            st = json.loads(st_f.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        res = st.get("result") if isinstance(st, dict) else None
        if not isinstance(res, dict) or not res.get("all_pass"):
            continue
        lat = res.get("latency_us_geomean")
        if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not math.isfinite(float(lat)) or float(lat) <= 0.0:
            continue
        lat_f = float(lat)
        contract = st.get("contract") or res.get("contract") or {}
        if contract.get("allow_v0_reference"):
            v0_lats.append(lat_f)
            continue
        kp = st_f.parent / "kernel.py"
        if not kp.is_file():
            continue
        try:
            src_bytes = kp.read_bytes()
        except OSError:
            continue
        if hg32 is not None and hg32.hard_gate_v32_extra_rejects(src_bytes):
            continue
        if hg33 is not None and hg33.hard_gate_v33_pre_eval_lint(src_bytes):
            continue
        if "@triton.autotune" in src_bytes.decode("utf-8", errors="ignore"):
            continue
        sha = str(res.get("candidate_sha256") or sha256_bytes(src_bytes))
        sp_rep = res.get("speedup_vs_ref_geomean")
        sp_f = float(sp_rep) if (isinstance(sp_rep, (int, float)) and not isinstance(sp_rep, bool) and math.isfinite(float(sp_rep))) else None
        cands.append((lat_f, sha, kp, {"eval_id": st_f.parent.name, "candidate_sha256": sha, "eval_latency_us": lat_f, "reported_speedup": sp_f}))

    if not cands:
        return None
    v0_med = statistics.median(v0_lats) if v0_lats else None
    eligible: list[tuple[float, str, Path, dict[str, Any]]] = []
    for lat_f, sha, kp, meta in cands:
        est_sp = meta["reported_speedup"]
        if est_sp is None and v0_med is not None and lat_f > 0.0:
            est_sp = v0_med / lat_f
        meta["v0_ref_us"] = v0_med
        meta["eval_est_speedup"] = round(est_sp, 4) if est_sp is not None else None
        if est_sp is None or est_sp > 1.0:
            eligible.append((lat_f, sha, kp, meta))
    if not eligible:
        return None
    eligible.sort(key=lambda item: (item[0], item[1]))
    _, _, best_kp, best_meta = eligible[0]
    out_py.parent.mkdir(parents=True, exist_ok=True)
    out_py.write_bytes(best_kp.read_bytes())
    return best_meta


def extract_promoted_kernel(
    tdir: Path,
    out_py: Path,
    *,
    allow_head_fallback: bool = True,
) -> tuple[str, str] | None:
    rf = tdir / "result.json"
    commit = None
    if rf.is_file():
        try:
            r = json.loads(rf.read_text(encoding="utf-8"))
            lp = r.get("last_promotion") or {}
            commit = lp.get("promotion_commit") or lp.get("candidate_commit")
        except Exception:
            pass
    ws = tdir / "workspace"
    if commit and ws.is_dir():
        try:
            blob = subprocess.check_output(["git", "-C", str(ws), "show", f"{commit}:kernel.py"], timeout=30)
            out_py.write_bytes(blob)
            return str(commit), sha256_bytes(blob)
        except Exception:
            pass
    if not allow_head_fallback:
        return None
    fallback = ws / "kernel.py"
    if fallback.is_file():
        blob = fallback.read_bytes()
        out_py.write_bytes(blob)
        return str(commit or "HEAD_FALLBACK"), sha256_bytes(blob)
    return None


def summarize_v23_exp_usage(tdir: Path, v22w: Any) -> dict[str, Any]:
    base = v22w.summarize_v22_experience_usage(tdir)
    dyn_v23 = 0
    throttled_v23 = 0
    seen_paths: set[Path] = set()
    for pat in ("experience-usage.jsonl", "experience_events.jsonl"):
        for log_p in tdir.rglob(pat):
            rp = log_p.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            # Skip duplicate pi-state mirror if top-level experience-usage.jsonl already exists
            if log_p.parent.name == "pi-state" and (tdir / log_p.name).is_file():
                continue
            try:
                for ln in log_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not ln.strip():
                        continue
                    ev = json.loads(ln)
                    ename = ev.get("event")
                    if ename in ("v23_dynamic_inject", "v22_dynamic_inject"):
                        dyn_v23 += 1
                    elif ename == "v23_inject_throttled":
                        throttled_v23 += 1
            except Exception:
                pass
    base["v23_dynamic_inject_calls"] = max(dyn_v23, int(base.get("v22_dynamic_inject_calls") or 0))
    base["v23_throttled_calls"] = throttled_v23
    return base


def check_bridge_healthy(bridge_url: str | None = None, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Return (healthy, reason) by probing the local 18724 failover bridge `/health` endpoint."""
    target = (bridge_url or BRIDGE_URL).rstrip("/")
    req = urllib.request.Request(f"{target}/health", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return False, f"http_{resp.status}"
        obj = json.loads(raw)
        if obj.get("status") != "ready":
            return False, f"status={obj.get('status')}"
        tiers = obj.get("failover_tiers") or []
        if tiers and not any(bool(t.get("healthy")) for t in tiers if isinstance(t, dict)):
            return False, "all_tiers_unhealthy"
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:100]}"


def wait_until_bridge_healthy(
    store: "CampaignStore",
    worker_id: str,
    *,
    max_hold_s: float = 5400.0,
    poll_s: float = 15.0,
) -> tuple[bool, str]:
    """Hold GPU lease cleanly before claiming a job if 18724 bridge is down or cooling down."""
    if os.environ.get("STARMIND_SKIP_BRIDGE_CHECK") == "1":
        return True, "skipped"
    ok, msg = check_bridge_healthy()
    if ok:
        return True, msg
    deadline = time.monotonic() + float(max_hold_s)
    last_log = 0.0
    while True:
        if (
            (store.out_dir / ".drain").is_file()
            or (store.out_dir / ".drain_campaign").is_file()
            or (store.out_dir / f".drain_{worker_id}").is_file()
        ):
            return False, "drain_requested"
        ok, msg = check_bridge_healthy()
        if ok:
            print(f"[KB250 | {worker_id}] Bridge recovered ({msg}); resuming claim loop", flush=True)
            return True, msg
        now = time.monotonic()
        if now >= deadline:
            return False, f"bridge_outage_timeout_{int(max_hold_s)}s({msg})"
        if now - last_log >= 300.0:
            rem_s = int(max(0.0, deadline - now))
            print(
                f"[KB250 | {worker_id}] Bridge unhealthy ({msg}); holding GPU lease without claiming (rem={rem_s}s)",
                flush=True,
            )
            last_log = now
        time.sleep(min(float(poll_s), max(0.5, deadline - time.monotonic())))


class CampaignStore:
    def __init__(
        self,
        out_dir: Path,
        human_bank: Path,
        jobs: list[dict[str, Any]],
        cost_fuse_usd: float,
        *,
        protocol: str | None = None,
        batch_prefix: str = "",
        allow_plan_extension: bool = False,
    ):
        self.out_dir = out_dir
        self.human_bank = human_bank
        self.jobs = jobs
        self.jobs_by_id = {j["id"]: j for j in jobs}
        self.cost_fuse_usd = cost_fuse_usd
        self.protocol = protocol or (str(jobs[0].get("protocol")) if jobs and jobs[0].get("protocol") else "v23_legacy")
        self.batch_prefix = batch_prefix
        self.allow_plan_extension = bool(allow_plan_extension)
        self.manifest_path = out_dir / "kb250_campaign_manifest.json"
        self.lock_path = out_dir / ".kb250_queue.lock"
        self.csv_path = out_dir / "kb250_aligned_metrics.csv"
        self.summary_path = out_dir / "KB250_PROGRESS_SUMMARY.md"
        self.state_path = out_dir / "kb250_supervisor_state.json"
        self.policy_path = out_dir / "kb250_schedule_policy.json"
        self.exclusions_path = out_dir / "a30_24gb_v0_oom_exclusions.json"
        self.routed_dir = out_dir / "routed_snapshots"
        self.plan_sha256 = compute_plan_sha256(jobs)
        self.human_sha256 = sha256_file(human_bank) if human_bank.is_file() else None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.routed_dir.mkdir(parents=True, exist_ok=True)
        self.arm_banks = ensure_arm_banks(out_dir, human_bank, protocol=self.protocol)

    def _load_oom_exclusions(self) -> dict[str, Any]:
        if not self.exclusions_path.is_file():
            return {}
        try:
            obj = json.loads(self.exclusions_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("excluded_tasks"), dict):
                return obj["excluded_tasks"]
        except Exception:
            pass
        return {}

    def record_oom_exclusion(self, task_id: str, reason: str) -> None:
        def _rec(m: dict[str, Any]) -> None:
            obj = {"schema": 1, "hardware": "NVIDIA A30 24GB", "excluded_tasks": {}}
            if self.exclusions_path.is_file():
                try:
                    loaded = json.loads(self.exclusions_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        obj.update(loaded)
                        obj.setdefault("excluded_tasks", {})
                except Exception:
                    pass
            ex = obj["excluded_tasks"]
            if task_id not in ex:
                ex[task_id] = {"reason": reason, "recorded_at_utc": iso_now()}
                obj["updated_at_utc"] = iso_now()
                write_json_atomic(self.exclusions_path, obj)
            self._apply_oom_exclusions_locked(m)
        self._op(_rec)

    def _apply_oom_exclusions_locked(self, m: dict[str, Any]) -> int:
        """Symmetrically mark all arms of hardware-excluded A30 24 GiB OOM tasks as terminal infra_invalid."""
        excl = self._load_oom_exclusions()
        if not excl:
            return 0
        jobs_map = m.setdefault("jobs", {})
        ip = m.get("in_progress") or {}
        added = 0
        for j in self.jobs:
            tid = str(j.get("task_id") or "")
            jid = j["id"]
            if tid not in excl or jid in ip:
                continue
            info = excl[tid] if isinstance(excl[tid], dict) else {"reason": str(excl[tid])}
            reason = str(info.get("reason") or "prescreened_v0_oom")
            if jid in jobs_map:
                # P1-2: Symmetrically normalize historical zero-token infra_invalid records on excluded OOM tasks
                ex_rec = jobs_map[jid]
                ex_tok = int(((ex_rec.get("audit") or {}).get("starmind_tokens") or 0))
                if ex_rec.get("infra_invalid") and ex_tok == 0 and "a30_24gb_hw_oom" not in str(ex_rec.get("error_note") or ""):
                    ex_rec["error_note"] = f"a30_24gb_hw_oom({reason[:140]})"
                    ex_rec.setdefault("audit", {}).setdefault("starmind_result", {})["stop_reason"] = "a30_24gb_hw_oom"
                continue
            jobs_map[jid] = {
                **j,
                "executed_wave": int(j.get("wave") or 1),
                "protocol_version": "v2.6_kb100_1214" if self.protocol == "v26_kb100_1214" else "v2.5_hardened",
                "strict_correct": False,
                "fast_102": False,
                "infra_invalid": True,
                "effective_exp_mode": "off" if j.get("arm") == "EXP_OFF" else "on",
                "status": "failed",
                "attempts_exhausted": 1,
                "elapsed_s": 0.0,
                "error_note": f"a30_24gb_hw_oom({reason[:140]})",
                "experience_usage": {},
                "promotion_trajectory": {},
                "online_evolution": {"attempted": False, "admitted_count": 0, "merged_count": 0},
                "audit": {"starmind_tokens": 0, "starmind_result": {"status": "failed", "stop_reason": "a30_24gb_hw_oom"}},
                "finished_at": iso_now(),
            }
            added += 1
        return added

    def _is_v24_family(self) -> bool:
        return self.protocol in ("v24_clean", "v26_kb100_1214")

    def wave_evo_bank_path(self, wave: int) -> Path:
        return self.out_dir / "banks" / f"evo_bank_wave_{int(wave):02d}.json"

    def wave_pending_dir(self, wave: int) -> Path:
        return self.out_dir / "banks" / f"pending_wave_{int(wave):02d}"

    def wave_anchor_bank_path(self, wave: int) -> Path:
        return self.out_dir / "banks" / "v25_anchor" / f"evo_bank_wave_{int(wave):02d}.json"

    def wave_anchor_pending_dir(self, wave: int) -> Path:
        return self.out_dir / "banks" / "v25_anchor" / f"pending_wave_{int(wave):02d}"

    def _latest_v24_bank_info(self, *, subdir: str = "") -> tuple[int, int]:
        banks_dir = self.out_dir / "banks" / subdir if subdir else self.out_dir / "banks"
        if not banks_dir.is_dir():
            return 1, 0
        wfiles = sorted(banks_dir.glob("evo_bank_wave_*.json"))
        if not wfiles:
            return 1, 0
        latest = wfiles[-1]
        m = re.search(r"wave_(\d+)\.json$", latest.name)
        wnum = int(m.group(1)) if m else 1
        try:
            cnt = len(json.loads(latest.read_text(encoding="utf-8")).get("cards") or {})
        except Exception:
            cnt = -1
        return wnum, cnt

    def _maybe_advance_wave_banks_locked(self, m: dict[str, Any]) -> None:
        """Deterministically commit finished waves in sorted task_id order into immutable next-wave banks."""
        if not self._is_v24_family():
            return
        jobs_map = m.get("jobs") or {}
        is_v26 = self.protocol == "v26_kb100_1214"
        evo_by_wave: dict[int, list[str]] = {}
        static_by_wave: dict[int, list[str]] = {}
        anchor_by_wave: dict[int, list[str]] = {}
        for j in self.jobs:
            if int(j.get("stage", 1)) != 1 or int(j.get("rep", 1)) != 1:
                continue
            w_num = int(j["wave"])
            arm = j.get("arm")
            if arm == "WIKI_PLUS_EVO":
                evo_by_wave.setdefault(w_num, []).append(j["id"])
            elif arm == "WIKI_STATIC":
                static_by_wave.setdefault(w_num, []).append(j["id"])
            elif arm == V26_ANCHOR_ARM:
                anchor_by_wave.setdefault(w_num, []).append(j["id"])
        ev23 = None

        if evo_by_wave:
            for w in sorted(evo_by_wave.keys()):
                cur_bank = self.wave_evo_bank_path(w)
                nxt_bank = self.wave_evo_bank_path(w + 1)
                if not cur_bank.is_file():
                    break
                if nxt_bank.is_file():
                    continue
                jids = evo_by_wave[w]
                # Wait for paired WIKI_STATIC jobs in wave w under v26 so CB-2 paired attribution is deterministic.
                wait_jids = (jids + static_by_wave.get(w, [])) if is_v26 else jids
                all_done = all(
                    (jid in jobs_map) and (jobs_map[jid].get("status") == "completed" or int(jobs_map[jid].get("attempts_exhausted") or 0) >= 1)
                    for jid in wait_jids
                )
                if not all_done:
                    break
                if ev23 is None:
                    ev23 = _load_ev23_module()
                bank_hash = sha256_file(cur_bank)
                source_audits = {}
                wave_outcomes: list[dict[str, Any]] = []
                for jid in jids:
                    job, rec = self.jobs_by_id[jid], jobs_map[jid]
                    if (integrity.publication_ok(job, rec) and rec.get("executed_evo_bank_sha256") == bank_hash
                            and (rec.get("route_receipt") or {}).get("human_bank_sha256") == self.human_sha256
                            and (rec.get("online_evolution") or {}).get("pending_out") ==
                            str(self.wave_pending_dir(w) / (job["task_id"] + ".json"))):
                        source_audits[job["task_id"]] = rec["audit"]["universal_final_stripped"]
                    if is_v26:
                        sr_rec = (rec.get("audit") or {}).get("starmind_result") or {}
                        evo_valid = (
                            rec.get("status") == "completed"
                            and (not rec.get("infra_invalid"))
                            and (not rec.get("model_mismatch"))
                            and (not integrity.usage_issue(sr_rec))
                        )
                        if evo_valid:
                            tid = job["task_id"]
                            s_rec = jobs_map.get(f"{tid}__WIKI_STATIC")
                            s_sr = ((s_rec or {}).get("audit") or {}).get("starmind_result") or {}
                            s_valid = bool(
                                s_rec
                                and s_rec.get("status") == "completed"
                                and (not s_rec.get("infra_invalid"))
                                and (not s_rec.get("model_mismatch"))
                                and (not integrity.usage_issue(s_sr))
                            )
                            static_fast = bool(s_rec.get("fast_102")) if s_valid else None
                            pt = rec.get("promotion_trajectory") or {}
                            ep_brk = pt.get("episode_breakdown") or []
                            ep1 = ep_brk[0] if ep_brk and isinstance(ep_brk[0], dict) else {}
                            ep1_tok = int(ep1.get("episode_tokens") or ep1.get("tokens") or 0)
                            first_prom_ep = pt.get("first_promotion_episode")
                            ep1_zero = bool(
                                (not ep1.get("accepted"))
                                and (first_prom_ep is None or int(first_prom_ep) > 1)
                                and (ep1_tok > 0 or int((rec.get("audit") or {}).get("starmind_tokens") or 0) > 0)
                            )
                            wave_outcomes.append({
                                "task_id": tid,
                                "selected_from_evo": list((rec.get("route_receipt") or {}).get("selected_from_evo") or []),
                                "evo_fast_102": bool(rec.get("fast_102")),
                                "static_fast_102": static_fast,
                                "evo_ep1_zero_promo": ep1_zero,
                            })
                commit_rec = ev23.commit_v24_wave_bank(
                    prev_evo_bank_path=cur_bank,
                    static_bank_path=self.human_bank,
                    pending_dir=self.wave_pending_dir(w),
                    next_evo_bank_path=nxt_bank,
                    hw_scope="nvidia/ampere/a30",
                    source_audits=source_audits,
                    v26_mode=is_v26,
                    wave_outcomes=wave_outcomes if is_v26 else None,
                )
                m.setdefault("wave_commits", {})[str(w)] = commit_rec

        if anchor_by_wave:
            for w in sorted(anchor_by_wave.keys()):
                cur_bank = self.wave_anchor_bank_path(w)
                nxt_bank = self.wave_anchor_bank_path(w + 1)
                if not cur_bank.is_file():
                    break
                if nxt_bank.is_file():
                    continue
                jids = anchor_by_wave[w]
                all_done = all(
                    (jid in jobs_map) and (jobs_map[jid].get("status") == "completed" or int(jobs_map[jid].get("attempts_exhausted") or 0) >= 1)
                    for jid in jids
                )
                if not all_done:
                    break
                if ev23 is None:
                    ev23 = _load_ev23_module()
                bank_hash = sha256_file(cur_bank)
                source_audits = {}
                for jid in jids:
                    job, rec = self.jobs_by_id[jid], jobs_map[jid]
                    if (integrity.publication_ok(job, rec) and rec.get("executed_evo_bank_sha256") == bank_hash
                            and (rec.get("route_receipt") or {}).get("human_bank_sha256") == self.human_sha256
                            and (rec.get("online_evolution") or {}).get("pending_out") ==
                            str(self.wave_anchor_pending_dir(w) / (job["task_id"] + ".json"))):
                        source_audits[job["task_id"]] = rec["audit"]["universal_final_stripped"]
                commit_rec = ev23.commit_v24_wave_bank(
                    prev_evo_bank_path=cur_bank,
                    static_bank_path=self.human_bank,
                    pending_dir=self.wave_anchor_pending_dir(w),
                    next_evo_bank_path=nxt_bank,
                    hw_scope="nvidia/ampere/a30",
                    source_audits=source_audits,
                    v26_mode=False,
                )
                m.setdefault("anchor_wave_commits", {})[str(w)] = commit_rec

    def _schedule_policy(self) -> dict[str, Any]:
        if not self.policy_path.is_file():
            return {}
        try:
            obj = json.loads(self.policy_path.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _stage1_all_done(self, m: dict[str, Any]) -> bool:
        jobs_map = m.get("jobs") or {}
        for j in self.jobs:
            if int(j.get("stage", 1)) != 1:
                continue
            rec = jobs_map.get(j["id"])
            if not (rec and (rec.get("status") == "completed" or int(rec.get("attempts_exhausted") or 0) >= 1)):
                return False
        return True

    def _wave_prefix_stage1_done(self, m: dict[str, Any], max_wave: int) -> bool:
        """True iff every Stage-1 job up through `max_wave` has reached terminal state."""
        jobs_map = m.get("jobs") or {}
        for j in self.jobs:
            if int(j.get("stage", 1)) != 1 or int(j["wave"]) > int(max_wave):
                continue
            rec = jobs_map.get(j["id"])
            if not (rec and (rec.get("status") == "completed" or int(rec.get("attempts_exhausted") or 0) >= 1)):
                return False
        return True

    def _all_exp_off_done(self, m: dict[str, Any]) -> bool:
        jobs_map = m.get("jobs") or {}
        for j in self.jobs:
            if not (int(j.get("stage", 1)) == 2 and j.get("arm") == "EXP_OFF" and int(j.get("rep", 1)) == 1):
                continue
            rec = jobs_map.get(j["id"])
            if not (rec and (rec.get("status") == "completed" or int(rec.get("attempts_exhausted") or 0) >= 1)):
                return False
        return True

    def _ordered_candidate_jobs(self) -> list[dict[str, Any]]:
        policy = self._schedule_policy()
        unlock_eo = bool(policy.get("unlock_exp_off_per_wave") and policy.get("prioritize_unlocked_exp_off", True))
        if self.protocol == "v26_kb100_1214":
            lpt_rank = {"L3": 0, "L2": 1, "L1": 2}
            arm_rank = {"WIKI_STATIC": 0, "WIKI_PLUS_EVO": 1, V26_ANCHOR_ARM: 2, "EXP_OFF": 3}
            if unlock_eo:
                return sorted(
                    self.jobs,
                    key=lambda j: (
                        int(j["wave"]),
                        0 if int(j.get("stage", 1)) == 1 else 1,
                        lpt_rank.get(j["level"], 3),
                        j["task_id"],
                        arm_rank.get(j["arm"], 9),
                    ),
                )
            return sorted(
                self.jobs,
                key=lambda j: (
                    0 if int(j.get("stage", 1)) == 1 else 1,
                    int(j["wave"]),
                    lpt_rank.get(j["level"], 3),
                    j["task_id"],
                    arm_rank.get(j["arm"], 9),
                ),
            )
        if not unlock_eo:
            return self.jobs
        exp_off = [j for j in self.jobs if int(j.get("stage", 1)) == 2 and j.get("arm") == "EXP_OFF" and int(j.get("rep", 1)) == 1]
        stage1 = [j for j in self.jobs if int(j.get("stage", 1)) == 1]
        rest = [j for j in self.jobs if int(j.get("stage", 1)) >= 2 and not (j.get("arm") == "EXP_OFF" and int(j.get("rep", 1)) == 1)]
        return exp_off + stage1 + rest

    def _job_wave_ready(self, j: dict[str, Any], m: dict[str, Any] | None = None) -> bool:
        if not self._is_v24_family():
            return True
        # Hard Stage 2 barrier by default; optional Scheme C unlocks EXP_OFF wave-by-wave after Stage-1 completion.
        if int(j.get("stage", 1)) >= 2:
            policy = self._schedule_policy()
            if policy.get("unlock_exp_off_per_wave") and j.get("arm") == "EXP_OFF" and int(j.get("rep", 1)) == 1:
                if m is None or not self._wave_prefix_stage1_done(m, int(j["wave"])):
                    return False
            else:
                if m is None or not self._stage1_all_done(m):
                    return False
                if policy.get("unlock_exp_off_per_wave") and int(j.get("rep", 1)) >= 2 and not self._all_exp_off_done(m):
                    return False
        w = int(j["wave"])
        if j.get("arm") == "WIKI_PLUS_EVO":
            return self.wave_evo_bank_path(w).is_file()
        if j.get("arm") == V26_ANCHOR_ARM:
            return self.wave_anchor_bank_path(w).is_file()
        # Keep WIKI_STATIC at most 1 wave ahead of wave-frozen evo commits (zero GPU idle + tight pairing!)
        if j.get("arm") == "WIKI_STATIC" and int(j.get("stage", 1)) == 1:
            return w <= 1 or self.wave_evo_bank_path(w - 1).is_file()
        return True

    def _op(self, fn):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lf:
            if fcntl is not None:
                fcntl.flock(lf, fcntl.LOCK_EX)
            if self.manifest_path.is_file():
                m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            else:
                m = {
                    "schema_version": 2 if self._is_v24_family() else 1,
                    "protocol": self.protocol,
                    "campaign": (
                        "kb100_v26_1214_20261216"
                        if self.protocol == "v26_kb100_1214"
                        else ("kb250_v24_clean_20261213" if self.protocol == "v24_clean" else "kb250_cross_task_experience_transfer_20261211")
                    ),
                    "campaign_started_at_utc": iso_now(),
                    "cost_fuse_usd": self.cost_fuse_usd,
                    "human_bank": str(self.human_bank),
                    "total_planned_jobs": len(self.jobs),
                    "jobs": {},
                    "in_progress": {},
                    "failed_attempts": [],
                    "wave_commits": {},
                    "cost_fuse_triggered": False,
                }
            if m.get("plan_sha256", self.plan_sha256) != self.plan_sha256:
                if not self.allow_plan_extension:
                    raise RuntimeError("KB250 queue plan differs from the manifest; refusing to mix jobs")
                id_match_keys = ("task_id", "arm", "wave", "stage", "rep", "seed")
                for bucket in (m.get("jobs") or {}, m.get("in_progress") or {}):
                    for jid, rec in bucket.items():
                        nxt_j = self.jobs_by_id.get(jid)
                        if nxt_j is None or any(
                            rec.get(k) != nxt_j.get(k) for k in id_match_keys if k in rec
                        ):
                            raise RuntimeError(f"KB250 queue extension would alter existing job {jid!r}; refusing")
                m.setdefault("plan_extensions", []).append({
                    "from_plan_sha256": m.get("plan_sha256"),
                    "to_plan_sha256": self.plan_sha256,
                    "old_total_planned_jobs": m.get("total_planned_jobs"),
                    "new_total_planned_jobs": len(self.jobs),
                    "extended_at_utc": iso_now(),
                })
                m["total_planned_jobs"] = len(self.jobs)
                m["plan_sha256"] = self.plan_sha256
            if m.get("human_bank_sha256", self.human_sha256) != self.human_sha256:
                raise RuntimeError("KB250 human bank changed; refusing to mix priors")
            m.setdefault("human_bank_sha256", self.human_sha256)
            res = fn(m)
            m["protocol_version"] = "v2.6_kb100_1214" if self.protocol == "v26_kb100_1214" else "v2.5_hardened"
            m.setdefault("plan_sha256", self.plan_sha256)
            m["updated_at_utc"] = iso_now()
            write_json_atomic(self.manifest_path, m)
            return res

    def init_manifest(self) -> dict[str, Any]:
        return self._op(lambda m: m)

    def recover_stale_in_progress(self, qlib: Any) -> list[str]:
        def _rec(m: dict[str, Any]) -> list[str]:
            ip = m.get("in_progress") or {}
            recovered: list[str] = []
            for jid, info in list(ip.items()):
                pid = int((info or {}).get("pid") or -1)
                if pid <= 0 or not qlib.pid_alive(pid):
                    ip.pop(jid, None)
                    recovered.append(jid)
            return recovered
        return self._op(_rec)

    def counts(self) -> tuple[int, int, int, int, dict[str, Any]]:
        def _cnt(m: dict[str, Any]):
            self._apply_oom_exclusions_locked(m)
            self._maybe_advance_wave_banks_locked(m)
            jobs_map = m.get("jobs") or {}
            ip = m.get("in_progress") or {}
            spend = estimate_spend_usd(m)
            m["cost_fuse_usd"] = self.cost_fuse_usd
            if self.cost_fuse_usd <= 0:
                m["cost_fuse_triggered"] = False
            elif spend["estimated_usd"] >= self.cost_fuse_usd:
                m["cost_fuse_triggered"] = True
            runnable = 0
            done = 0
            for j in self.jobs:
                jid = j["id"]
                rec = jobs_map.get(jid)
                if rec and (rec.get("status") == "completed" or int(rec.get("attempts_exhausted") or 0) >= 1):
                    done += 1
                elif jid not in ip and not m.get("cost_fuse_triggered"):
                    if self._job_wave_ready(j, m):
                        runnable += 1
            return runnable, len(ip), done, len(self.jobs), spend
        return self._op(_cnt)

    def claim_next(self, worker_id: str, gpu_idx: int, gpu_uuid: str) -> dict[str, Any] | None:
        def _claim(m: dict[str, Any]) -> dict[str, Any] | None:
            self._apply_oom_exclusions_locked(m)
            self._maybe_advance_wave_banks_locked(m)
            if self.cost_fuse_usd > 0 and m.get("cost_fuse_triggered"):
                return None
            spend = estimate_spend_usd(m)
            if self.cost_fuse_usd > 0 and spend["estimated_usd"] >= self.cost_fuse_usd:
                m["cost_fuse_triggered"] = True
                return None
            jobs_map = m.get("jobs") or {}
            ip = m.setdefault("in_progress", {})
            for j in self._ordered_candidate_jobs():
                jid = j["id"]
                if jid in ip:
                    continue
                rec = jobs_map.get(jid)
                if rec and (rec.get("status") == "completed" or int(rec.get("attempts_exhausted") or 0) >= 1):
                    continue
                if not self._job_wave_ready(j, m):
                    continue
                ip[jid] = {
                    "worker_id": worker_id,
                    "pid": os.getpid(),
                    "gpu_index": gpu_idx,
                    "gpu_uuid": gpu_uuid,
                    "claimed_at": iso_now(),
                    "batch_name": f"{self.batch_prefix}_{jid}" if self.batch_prefix else jid,
                }
                return j
            return None
        return self._op(_claim)

    def record_failed_attempt(self, info: dict[str, Any]) -> None:
        self._op(lambda m: m.setdefault("failed_attempts", []).append(info))

    def finish_job(self, jid: str, rec: dict[str, Any]) -> None:
        def _fin(m: dict[str, Any]) -> None:
            owner = (m.get("in_progress") or {}).get(jid)
            if not owner or owner.get("pid") != os.getpid() or owner.get("worker_id") != rec.get("worker_id"):
                raise RuntimeError(f"Refusing result from stale worker for {jid}")
            m.setdefault("jobs", {})[jid] = rec
            m.setdefault("in_progress", {}).pop(jid, None)
            self._maybe_advance_wave_banks_locked(m)
        self._op(_fin)

    def export_dashboard(self) -> None:
        m = self._op(lambda mm: mm)
        jobs_map = m.get("jobs") or {}
        spend = estimate_spend_usd(m)

        rows: list[dict[str, Any]] = []
        agg: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for j in self.jobs:
            jid = j["id"]
            rec = jobs_map.get(jid)
            if not rec:
                continue
            aud = rec.get("audit") or {}
            sr = aud.get("starmind_result") or {}
            uf = aud.get("universal_final_stripped") or {}
            hg = aud.get("hg32_stress") or {}
            eu = rec.get("experience_usage") or {}
            pt = rec.get("promotion_trajectory") or {}
            rr = rec.get("route_receipt") or {}
            prom = int(sr.get("promotions") or 0)
            tok = int(aud.get("starmind_tokens") or 0)
            infra_invalid = bool(rec.get("infra_invalid") or integrity.usage_issue(sr))
            benchmark_excluded = j["task_id"] in integrity.KB250_EXCLUDED_TASKS
            strict_correct = (
                bool(rec["strict_correct"])
                if "strict_correct" in rec
                else (bool(uf.get("strict_correct", uf.get("all_pass"))) if uf else (False if prom == 0 else None))
            )
            strict_pass = bool(uf.get("all_pass")) if uf else strict_correct
            sp_val = uf.get("speedup_eager") if strict_correct else None
            l3_gate = uf.get("l3_fusion_gate") if isinstance(uf.get("l3_fusion_gate"), dict) else {}
            l3_ver = True if j["level"] != "L3" else bool(l3_gate.get("l3_fusion_verified", l3_gate.get("passed", False)))
            fast_102 = (
                bool(rec["fast_102"])
                if "fast_102" in rec
                else bool(strict_correct and isinstance(sp_val, (int, float)) and float(sp_val) > 1.02 and l3_ver)
            )
            clk_obj = uf.get("gpu_clock") or {}
            sm_mhz = clk_obj.get("sm_mhz") or clk_obj.get("sm_clk_mhz")
            imm_budget = int(rec.get("token_budget") or j["token_budget"])

            row = {
                "job_id": jid,
                "worker_revision": rec.get("worker_revision", "legacy"),
                "audit_contract": uf.get("contract_id"),
                "usage_status": sr.get("usage_status"),
                "invalid_handoffs": sum(ep.get("status") == "invalid_handoff"
                                        for ep in pt.get("episode_breakdown") or []),
                "benchmark_excluded": benchmark_excluded,
                "stage": j["stage"],
                "wave": j["wave"],
                "executed_wave": rec.get("executed_wave", j["wave"]),
                "rep": int(j.get("rep", 1)),
                "level": j["level"],
                "task_id": j["task_id"],
                "primary_family": j.get("primary_family", ""),
                "arm": j["arm"],
                "status": rec.get("status"),
                "infra_invalid": infra_invalid,
                "episodes_limit": int(rec.get("episodes") or j["episodes"]),
                "episodes_used": sr.get("episodes"),
                "token_budget": imm_budget,
                "total_confirmed_tokens": tok,
                "promotions_count": prom,
                "first_promotion_episode": pt.get("first_promotion_episode"),
                "first_promotion_tokens": pt.get("first_promotion_tokens"),
                "final_promotion_commit": aud.get("final_promotion_commit"),
                "final_candidate_sha256": aud.get("final_candidate_sha256"),
                "gate_profile": j["gate_profile"],
                "strict_pass": strict_pass,
                "strict_correct": strict_correct,
                "fast_102": fast_102,
                "recovered_strict_correct": rec.get("recovered_strict_correct"),
                "recovered_fast_102": rec.get("recovered_fast_102"),
                "recovered_speedup": rec.get("recovered_speedup"),
                "hg32_static_pass": aud.get("hg_v32_static_pass"),
                "hg33_pre_lint_pass": aud.get("hg_v33_pre_lint_pass"),
                "hg32_4dist_pass": bool(hg.get("all_adv_pass_1e4")) if hg.get("cases") else uf.get("adv_6dist_passed"),
                "adv_6dist_passed": uf.get("adv_6dist_passed"),
                "triton_kernel_launches": uf.get("triton_kernel_launches"),
                "canonical_triton_launches": uf.get("canonical_triton_launches"),
                "l3_correct": l3_gate.get("l3_correct") if l3_gate else None,
                "l3_fusion_verified": l3_gate.get("l3_fusion_verified") if l3_gate else None,
                "l3_fast": l3_gate.get("l3_fast") if l3_gate else None,
                "l3_fusion_pass": l3_gate.get("passed") if l3_gate else None,
                "eager_ref_ms": uf.get("reference_ms"),
                "final_cand_ms": uf.get("candidate_ms"),
                "speedup_vs_eager": sp_val,
                "sm_mhz": sm_mhz,
                "list_notes_calls": int(eu.get("list_notes_calls") or 0),
                "load_notes_calls": int(eu.get("load_notes_calls") or 0),
                "loaded_card_count": len(integrity.loaded_ids(eu)),
                "selected_from_evo_count": len(rr.get("selected_from_evo") or []),
                "evo_bank_sha256": (rr.get("evo_bank_sha256") or "")[:12],
                "v23_dyn_inject_calls": int(eu.get("v23_dynamic_inject_calls") or 0),
                "v23_throttled_calls": int(eu.get("v23_throttled_calls") or 0),
                "online_cards_admitted": int((rec.get("online_evolution") or {}).get("admitted_count") or 0),
                "live_bank_size_after": (rec.get("online_evolution") or {}).get("bank_size_after"),
                "elapsed_s": rec.get("elapsed_s"),
                "gpu_index": rec.get("gpu_index"),
                "stop_reason": sr.get("stop_reason") or "",
                "notes": rec.get("error_note") or "",
            }
            rows.append(row)
            if int(j.get("rep", 1)) == 1:
                agg.setdefault((j["arm"], j["level"]), []).append(row)

        tmp_csv = self.csv_path.with_suffix(f".csv.tmp.{os.getpid()}")
        with tmp_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, CSV_FIELDS, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_FIELDS})
        os.replace(tmp_csv, self.csv_path)

        # Live bank summary
        if self._is_v24_family():
            wnum, evo_cnt = self._latest_v24_bank_info()
            try:
                hum_cnt = len(json.loads(self.human_bank.read_text(encoding="utf-8")).get("cards") or {})
            except Exception:
                hum_cnt = -1
            if self.protocol == "v26_kb100_1214":
                q_cnt = 0
                try:
                    cur_cards = json.loads(self.wave_evo_bank_path(wnum).read_text(encoding="utf-8")).get("cards") or {}
                    q_cnt = sum(1 for c in cur_cards.values() if isinstance(c, dict) and (c.get("v2_meta") or {}).get("quarantined"))
                except Exception:
                    pass
                anc_w, anc_cnt = self._latest_v24_bank_info(subdir="v25_anchor")
                bank_line = (
                    f"HumanWiki=`{hum_cnt}` | v2.6 EvoBank=`wave_{wnum:02d}` (`{evo_cnt}` cards, quarantined=`{q_cnt}`) | "
                    f"v2.5 AnchorBank=`wave_{anc_w:02d}` (`{anc_cnt}` cards)"
                )
                arm_order = V26_ALL_ARMS
            else:
                bank_line = f"HumanWiki=`{hum_cnt}` | Wave-Frozen EvoBank=`wave_{wnum:02d}` (`{evo_cnt}` cards)"
                arm_order = V24_ALL_ARMS
        else:
            bank_sizes = {}
            for aname, bp in self.arm_banks.items():
                try:
                    bank_sizes[aname] = len(json.loads(bp.read_text(encoding="utf-8")).get("cards") or {})
                except Exception:
                    bank_sizes[aname] = -1
            bank_line = f"`HUMAN_WIKI={bank_sizes.get('HUMAN_WIKI')}`, `V23_HYBRID={bank_sizes.get('V23_HYBRID')}`, `V23_SELF_EVO={bank_sizes.get('V23_SELF_EVO')}`"
            arm_order = ALL_ARMS

        fuse_str = f"${self.cost_fuse_usd:.2f}" if self.cost_fuse_usd > 0 else "OFF"
        md = [
            f"# KB250 Unattended Experience Transfer Dashboard (`{self.protocol}`)",
            "",
            f"- Updated: `{iso_now()}` | Completed: `{len(rows)} / {len(self.jobs)}` | In-Progress: `{len(m.get('in_progress') or {})}`",
            f"- Campaign Spend (delta): `${spend['estimated_usd']:.2f}` (OpenKodo `~${spend['openkodo_usd']:.2f}` | OpenCodeGo `${spend['opencode_go_usd']:.2f}` | Cache Hit: `{spend['bridge_cache_hit_pct']}%` | Fuse: `{fuse_str}`)",
            f"- Banks: {bank_line}",
            "",
            "## Arm × Level Live Scorecard (rep=1, excluding infrastructure and reference exclusions)",
            "",
            "| Arm | Level | Done | Valid | Excluded | Strict Correct | Fast (>1.02x) | Med Speedup | Geo Speedup | Tok / FastPass | Mean Tok | Admitted |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in arm_order:
            for lvl in ("L1", "L2", "L3"):
                sub = agg.get((arm, lvl)) or []
                if not sub:
                    continue
                n = len(sub)
                valid = [r for r in sub if not r["infra_invalid"] and not r["benchmark_excluded"]]
                nv = len(valid)
                n_inv = n - nv
                n_strict = sum(1 for r in valid if r["strict_correct"] is True)
                n_fast = sum(1 for r in valid if r["fast_102"] is True)
                sps = [float(r["speedup_vs_eager"]) for r in valid if r["strict_correct"] is True and isinstance(r["speedup_vs_eager"], (int, float)) and r["speedup_vs_eager"] > 0]
                med_sp = f"{statistics.median(sps):.3f}x" if sps else "-"
                geo_sp = f"{math.exp(sum(math.log(x) for x in sps) / len(sps)):.3f}x" if sps else "-"
                tot_tok = sum(int(r["total_confirmed_tokens"] or 0) for r in valid)
                mean_tok = (tot_tok / nv / 1e6) if nv else 0.0
                tok_per_fast = f"{(tot_tok / n_fast / 1e6):.2f}M" if n_fast > 0 else "-"
                adm = sum(int(r["online_cards_admitted"] or 0) for r in sub)
                sc_rate = f"{n_strict}/{nv} ({n_strict/nv*100:.1f}%)" if nv else "0/0"
                f_rate = f"{n_fast}/{nv} ({n_fast/nv*100:.1f}%)" if nv else "0/0"
                md.append(
                    f"| `{arm}` | `{lvl}` | {n} | {nv} | {n_inv} | {sc_rate} | {f_rate} | {med_sp} | {geo_sp} | {tok_per_fast} | {mean_tok:.2f}M | {adm} |"
                )

        # Paired Causal Comparison: WIKI_STATIC (W) vs WIKI_PLUS_EVO (W+E) [+ v2.6 Anchor / EXP_OFF]
        if self._is_v24_family():
            by_ta = {(r["task_id"], r["arm"]): r for r in rows
                     if r["stage"] == 1 and r["rep"] == 1 and not r["infra_invalid"] and not r["benchmark_excluded"]}
            def _append_pair_section(title: str, arm_a: str, arm_b: str, label_a: str, label_b: str, *, allow_cross_stage: bool = False) -> None:
                if allow_cross_stage:
                    src_map = {(r["task_id"], r["arm"]): r for r in rows
                               if r["rep"] == 1 and not r["infra_invalid"] and not r["benchmark_excluded"]}
                else:
                    src_map = by_ta
                paired_tids = sorted({r["task_id"] for r in rows if (r["task_id"], arm_a) in src_map and (r["task_id"], arm_b) in src_map})
                if not paired_tids:
                    return
                a_sc = sum(1 for t in paired_tids if src_map[(t, arm_a)]["strict_correct"])
                b_sc = sum(1 for t in paired_tids if src_map[(t, arm_b)]["strict_correct"])
                a_f = sum(1 for t in paired_tids if src_map[(t, arm_a)]["fast_102"])
                b_f = sum(1 for t in paired_tids if src_map[(t, arm_b)]["fast_102"])
                neg_tr_n = sum(1 for t in paired_tids if src_map[(t, arm_a)]["fast_102"] and not src_map[(t, arm_b)]["fast_102"])
                rescue_n = sum(1 for t in paired_tids if not src_map[(t, arm_a)]["fast_102"] and src_map[(t, arm_b)]["fast_102"])
                a_fail_n = len(paired_tids) - a_f
                ntr_s = f"{neg_tr_n}/{a_f} ({neg_tr_n/a_f*100:.1f}%)" if a_f else "0/0"
                res_s = f"{rescue_n}/{a_fail_n} ({rescue_n/a_fail_n*100:.1f}%)" if a_fail_n else "0/0"
                common_a = []
                common_b = []
                for t in paired_tids:
                    ra, rb = src_map[(t, arm_a)], src_map[(t, arm_b)]
                    if ra["strict_correct"] and rb["strict_correct"]:
                        sa, sb = ra["speedup_vs_eager"], rb["speedup_vs_eager"]
                        if isinstance(sa, (int, float)) and isinstance(sb, (int, float)) and sa > 0 and sb > 0:
                            common_a.append(float(sa))
                            common_b.append(float(sb))
                ca_geo = f"{math.exp(sum(math.log(x) for x in common_a) / len(common_a)):.3f}x" if common_a else "-"
                cb_geo = f"{math.exp(sum(math.log(x) for x in common_b) / len(common_b)):.3f}x" if common_b else "-"
                md.extend([
                    "",
                    f"## {title}",
                    "",
                    f"- Paired Valid Tasks: `{len(paired_tids)}`",
                    f"- `strict_correct`: `{label_a}={a_sc}/{len(paired_tids)}` vs `{label_b}={b_sc}/{len(paired_tids)}`",
                    f"- `fast_102 (>1.02x)`: `{label_a}={a_f}/{len(paired_tids)}` vs `{label_b}={b_f}/{len(paired_tids)}`",
                    f"- **NegativeTransferRate (fast_102)**: `{ntr_s}` | **RescueRate (fast_102)**: `{res_s}`",
                    f"- **Common-Pass GeoMean Speedup** (`n={len(common_a)}`): `{label_a}={ca_geo}` vs `{label_b}={cb_geo}`",
                ])

            if self.protocol == "v26_kb100_1214":
                _append_pair_section("Primary Causal Pair (`WIKI_STATIC` vs `WIKI_PLUS_EVO` v2.6)", "WIKI_STATIC", "WIKI_PLUS_EVO", "W", "W+E_v26")
                _append_pair_section("Anchor Causal Pair (`WIKI_PLUS_EVO_V25` vs `WIKI_PLUS_EVO` v2.6)", V26_ANCHOR_ARM, "WIKI_PLUS_EVO", "W+E_v25", "W+E_v26")
                _append_pair_section("Baseline Causal Pair (`EXP_OFF` vs `WIKI_PLUS_EVO` v2.6)", "EXP_OFF", "WIKI_PLUS_EVO", "EXP_OFF", "W+E_v26", allow_cross_stage=True)
            else:
                _append_pair_section("Exploratory pairs across versions (`WIKI_STATIC` vs `WIKI_PLUS_EVO`)", "WIKI_STATIC", "WIKI_PLUS_EVO", "W", "W+E")

        md.append("")
        md.append("## Recent 20 Completed Jobs")
        md.append("")
        md.append("| Job | W | Fam | Status | Inv | Tokens | Strict | Fast102 | Speedup | EvoUsed | Admitted | SM_MHz |")
        md.append("|---|---:|---|---|---:|---:|:---:|:---:|---:|---:|---:|---:|")
        for r in rows[-20:]:
            sp_s = f"{float(r['speedup_vs_eager']):.3f}x" if isinstance(r["speedup_vs_eager"], (int, float)) else "-"
            md.append(
                f"| `{r['job_id']}` | {r['wave']} | `{r['primary_family'] or '-'}` | `{r['status']}` | "
                f"{'Y' if r['infra_invalid'] else ''} | {int(r['total_confirmed_tokens'] or 0)/1e6:.2f}M | "
                f"{r['strict_correct']} | {r['fast_102']} | {sp_s} | {r['selected_from_evo_count']} | "
                f"{r['online_cards_admitted']} | {r['sm_mhz'] or '-'} |"
            )

        tmp_md = self.summary_path.with_suffix(f".md.tmp.{os.getpid()}")
        tmp_md.write_text("\n".join(md) + "\n", encoding="utf-8")
        os.replace(tmp_md, self.summary_path)


def execute_kb250_job(
    store: CampaignStore,
    job: dict[str, Any],
    worker_id: str,
    gpu_idx: int,
    gpu_uuid: str,
    lease_dir: Path,
    rt: dict[str, Any],
    batch_prefix: str = "kb250_20261211",
) -> None:
    qlib = rt["qlib"]
    camp = rt["camp"]
    t2 = rt["t2"]
    v22w = rt["v22w"]
    ev22 = rt["ev22"]
    ev23 = rt["ev23"]
    hg32 = rt["hg32"]
    hg33 = rt["hg33"]

    jid = job["id"]
    tid = job["task_id"]
    lvl = job["level"]
    arm = job["arm"]
    proto = str(job.get("protocol") or store.protocol)
    is_v26 = proto == "v26_kb100_1214"
    is_v24_family = proto in ("v24_clean", "v26_kb100_1214")
    if is_v26:
        lvl_cfg = V24_LEVEL_CONFIG[lvl] if arm == V26_ANCHOR_ARM else V26_LEVEL_CONFIG[lvl]
    else:
        lvl_cfg = V24_LEVEL_CONFIG[lvl] if is_v24_family else LEVEL_CONFIG[lvl]
    episodes_lim = int(job.get("episodes") or lvl_cfg["episodes"])
    guided_ep = int(job.get("guided_episodes") or lvl_cfg["guided_episodes"])
    tok_budget = int(job.get("token_budget") or lvl_cfg["token_budget"])
    v23_max_dyn = int(job["v23_max_dyn"]) if "v23_max_dyn" in job else int(lvl_cfg["v23_max_dyn"])
    v23_max_total = int(job["v23_max_total"]) if "v23_max_total" in job else int(lvl_cfg["v23_max_total"])
    run_seed = int(job.get("seed") or 42)
    job_wave = int(job.get("wave") or 1)
    job_stage = int(job.get("stage") or 1)
    job_rep = int(job.get("rep") or 1)

    ref_path = KB_ROOT / job["rel"]
    batch_name = f"{batch_prefix}_{jid}"
    run_dir = V3_PROBE / "runs/baseline1" / batch_name
    cfg_path = V3_PROBE / f"configs/baseline1/experiment_{batch_prefix}_{worker_id}.json"

    base_cfg = qlib.read_json(V3_PROBE / "configs/baseline1/experiment.json")
    cfg = dict(base_cfg)
    cfg["tasks"] = [job["rel"]]
    cfg["episodes"] = episodes_lim
    cfg["token_budget"] = tok_budget
    cfg["seed"] = run_seed
    cfg["gpu_index"] = gpu_idx
    cfg["gpu_wait_timeout"] = 3600
    cfg["gpu_poll_interval"] = 0.2
    cfg["model_request_timeout"] = 600
    cfg["model_retries"] = 12 if is_v26 else 3
    cfg["provider"] = "opencode_go"
    cfg["model"] = "deepseek-v4.1-flash-1214" if is_v26 else "deepseek-flash"
    cfg["thinking"] = "high"
    cfg["api_key_file"] = ""
    cfg["warmup"] = 3
    qlib.write_json(cfg_path, cfg)

    run_env = os.environ.copy()
    run_env["STARMIND_EXPERIMENT_CONFIG"] = str(cfg_path)
    run_env["STARMIND_EPISODES_LIMIT"] = str(episodes_lim)
    run_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    run_env["OPENCODE_PROXY_KEY"] = "local-proxy"
    run_env["YJX_BRIDGE_KEY"] = "local-proxy"
    run_env["STARMIND_GPU_LEASE_DIR"] = str(lease_dir)
    run_env["STARMIND_GPU_LEASE_UUID"] = gpu_uuid
    run_env["STARMIND_GPU_LEASE_SHIELD_MIB"] = str(lvl_cfg["shield_mib"])
    run_env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1" if lvl_cfg["dynamic_demand"] else "0"
    run_env["STARMIND_LEASE_DYNAMIC_DIR"] = str(lease_dir)
    hook_dir_p = V3_PROBE / ".lease_hook"
    if hook_dir_p.is_dir():
        prev_pp = run_env.get("PYTHONPATH", "")
        run_env["PYTHONPATH"] = f"{hook_dir_p}:{prev_pp}" if prev_pp else str(hook_dir_p)
    run_env["STARMIND_EXTRACTION_MODEL"] = "deepseek-v4.1-flash-1214" if is_v26 else "deepseek-flash"
    run_env["STARMIND_SKIP_POST_EXTRACTION"] = "1"  # Online evolution is strictly post-audit gated below!
    if is_v26:
        run_env["STARMIND_USAGE_RETRY_LIMIT"] = "24"
        run_env["STARMIND_V26_EP1_ELASTIC"] = "0" if arm == V26_ANCHOR_ARM else "1"
    else:
        run_env.pop("STARMIND_V26_EP1_ELASTIC", None)
    run_env["STARMIND_HG_GATE_MODE"] = lvl_cfg["hg_gate_mode"]
    run_env["STARMIND_HG_V32_ANTI_QUANT"] = "1"
    run_env["STARMIND_HG_V33_PRE_LINT"] = "1"
    run_env["STARMIND_HG_PROMPT_MODE"] = "general"
    run_env["STARMIND_HG_L3_MODE"] = "on"
    run_env["STARMIND_PROMO_OOD_SMOKE"] = lvl_cfg["promo_ood_smoke"]
    run_env["STARMIND_EXP_GUARDRAIL_STYLE"] = "advisory"
    run_env["STARMIND_EXP_GUIDED_EPISODES"] = str(guided_ep)
    run_env["STARMIND_EXP_V23_MAX_DYN_INJECTIONS"] = str(v23_max_dyn)
    run_env["STARMIND_EXP_V23_MAX_TOTAL_CARDS"] = str(v23_max_total)

    for k in (
        "STARMIND_SEED_EXPERIENCE_SNAPSHOT", "STARMIND_EXP_ROUTING_MODE",
        "STARMIND_EXP_ACTIVE_INJECT_IDS", "STARMIND_EXP_V22_PLAYBOOK_JSON",
    ):
        run_env.pop(k, None)

    route_receipt = None
    active_cards: list[str] = []
    eff_exp = "off"
    playbook_json_str: str | None = None
    ref_source = ref_path.read_text(encoding="utf-8", errors="replace")
    task_info = ev23.classify_task_ast(tid, ref_source)

    use_v26_routing = bool(is_v26 and arm != V26_ANCHOR_ARM)
    if arm != "EXP_OFF":
        if is_v24_family and arm == "WIKI_PLUS_EVO":
            arm_evo_bank = store.wave_evo_bank_path(job_wave)
        elif is_v26 and arm == V26_ANCHOR_ARM:
            arm_evo_bank = store.wave_anchor_bank_path(job_wave)
        elif arm in ("V23_HYBRID", "V23_SELF_EVO"):
            arm_evo_bank = store.arm_banks[arm]
        else:
            arm_evo_bank = None
        use_human = (
            store.human_bank
            if arm in ("HUMAN_WIKI", "V23_HYBRID", "WIKI_STATIC", "WIKI_PLUS_EVO", V26_ANCHOR_ARM)
            else None
        )
        bank_lock = store.out_dir / "banks" / f".{arm.lower()}_bank.lock"
        with bank_lock.open("a+") as blf:
            if fcntl is not None:
                fcntl.flock(blf, fcntl.LOCK_SH)
            routed = ev23.prepare_v23_arm_run(
                arm=arm,
                task_id=tid,
                run_id=batch_name,
                ref_source=ref_source,
                hw_scope="nvidia/ampere/a30",
                human_bank_path=use_human,
                self_evo_bank_path=arm_evo_bank,
                loto=True,
                max_dynamic_injections=v23_max_dyn,
                max_total_cards=v23_max_total,
                out_dir=store.routed_dir,
                v26_mode=use_v26_routing,
            )
        route_receipt = routed.get("receipt")
        eff_exp = str(routed.get("effective_exp_mode") or "on")
        if eff_exp == "on":
            run_env["STARMIND_SEED_EXPERIENCE_SNAPSHOT"] = str(routed["snapshot_path"])
            run_env["STARMIND_EXP_ROUTING_MODE"] = str(routed["routing_mode"])
            if routed.get("inject_ids"):
                run_env["STARMIND_EXP_ACTIVE_INJECT_IDS"] = ",".join(routed["inject_ids"])
                active_cards = list(routed["inject_ids"])
            if routed.get("playbook_json"):
                playbook_json_str = str(routed["playbook_json"])
                run_env["STARMIND_EXP_V22_PLAYBOOK_JSON"] = playbook_json_str
                pb_dir = run_dir / tid / "pi-state"
                pb_dir.mkdir(parents=True, exist_ok=True)
                (pb_dir / "v22_playbook.json").write_text(playbook_json_str, encoding="utf-8")

    completed = False
    proc_rc = None
    elapsed_s = 0.0
    error_note = ""
    expected_evo_sha = (route_receipt or {}).get("evo_bank_sha256")
    expected_run_meta = {
        "job_id": jid,
        "wave": job_wave,
        "arm": arm,
        "evo_bank_sha256": expected_evo_sha,
        "human_bank_sha256": (route_receipt or {}).get("human_bank_sha256"),
        "seed": run_seed,
        "episodes": episodes_lim,
        "token_budget": tok_budget,
        "gate_profile": job["gate_profile"],
        "reference_sha256": sha256_file(ref_path),
        "protocol": store.protocol,
    }

    def quarantine(reason: str, used: int = 0) -> None:
        # Never archive and re-spend an incomplete paid run, or overwrite its evidence.
        store.finish_job(jid, {
            **job, "worker_id": worker_id, "worker_revision": integrity.REVISION,
            "protocol_version": "v2.6_kb100_1214" if is_v26 else "v2.5_hardened",
            "status": "failed", "attempts_exhausted": 1,
            "infra_invalid": True, "strict_correct": False, "fast_102": False,
            "run_dir": str(run_dir), "finished_at": iso_now(), "error_note": reason,
            "audit": {"starmind_tokens": used, "starmind_result": {"stop_reason": reason}},
        })
        print(f"[KB250 | {worker_id}] QUARANTINE {jid}: {reason}", flush=True)

    if is_v24_family and arm != "EXP_OFF":
        if not store.human_sha256 or expected_run_meta["human_bank_sha256"] != store.human_sha256:
            return quarantine("human_bank_sha_mismatch")
        if arm == "WIKI_PLUS_EVO" and (
            not expected_evo_sha or sha256_file(store.wave_evo_bank_path(job_wave)) != expected_evo_sha
        ):
            return quarantine("evo_bank_sha_mismatch")
        if arm == V26_ANCHOR_ARM and (
            not expected_evo_sha or sha256_file(store.wave_anchor_bank_path(job_wave)) != expected_evo_sha
        ):
            return quarantine("anchor_evo_bank_sha_mismatch")

    for attempt in range(1, 4):
        if run_dir.exists():
            rf_ex = run_dir / tid / "result.json"
            meta_f = run_dir / ".v25_run_meta.json"
            meta_matches = False
            if meta_f.is_file():
                try:
                    ex_meta = json.loads(meta_f.read_text(encoding="utf-8"))
                    meta_matches = all(ex_meta.get(k) == v for k, v in expected_run_meta.items())
                except Exception:
                    meta_matches = False
            old_result = qlib.read_json(rf_ex) if rf_ex.is_file() else {}
            old_budget = integrity.agent_budget(run_dir / tid)
            if old_result.get("status") == "completed" and meta_matches and not integrity.usage_issue(old_result):
                completed = True
                break
            if not integrity.retry_safe(old_result, old_budget) or old_result.get("status") == "completed":
                return quarantine("resume_requires_review", int(old_budget.get("total") or 0))
            if (run_dir / "manifest.json").exists() or rf_ex.is_file():
                stale_root = run_dir.parent / "_archived_stale_dirs"
                stale_root.mkdir(parents=True, exist_ok=True)
                tag = f"failed_attempt{attempt - 1}" if meta_matches else "stale_unmatched"
                arch = stale_root / f"{batch_name}__{tag}_{int(time.time())}_{os.getpid()}"
                run_dir.rename(arch)
                if playbook_json_str:
                    pb_dir = run_dir / tid / "pi-state"
                    pb_dir.mkdir(parents=True, exist_ok=True)
                    (pb_dir / "v22_playbook.json").write_text(playbook_json_str, encoding="utf-8")

        if not t2.wait_for_clean_gpu_before_launch(gpu_uuid, lease_dir, max_wait_s=1800.0):
            error_note = "wait_for_clean_gpu_timeout"
            break

        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run_dir / ".v25_run_meta.json", expected_run_meta)

        print(
            f"[KB250 | {worker_id}] LAUNCH {jid} (w={job_wave} rep={job_rep} seed={run_seed} lvl={lvl} "
            f"ep={episodes_lim} tok={tok_budget/1e6:.1f}M exp={eff_exp} gate={lvl_cfg['hg_gate_mode']} "
            f"cards={active_cards}) on GPU {gpu_idx}",
            flush=True,
        )
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [str(PYTHON), "-u", "-m", "baseline.run", "--batch", batch_name, "--experience", eff_exp],
                cwd=str(V3_PROBE),
                env=run_env,
                timeout=18000,  # 5h outer watchdog prevents single-GPU deadlock over 2-week marathon
            )
            proc_rc = proc.returncode
        except subprocess.TimeoutExpired:
            proc_rc = -124
            error_note = "outer_5h_watchdog_timeout"
        elapsed_s = round(time.monotonic() - t0, 1)
        rf = run_dir / tid / "result.json"
        completed = rf.is_file() and qlib.read_json(rf).get("status") == "completed"
        if completed:
            break

        budget = integrity.agent_budget(run_dir / tid)
        attempt_result = qlib.read_json(rf) if rf.is_file() else {}
        used_tok = int(budget.get("total") or (attempt_result.get("budget") or {}).get("total") or 0)
        store.record_failed_attempt({
            "job_id": jid, "worker_id": worker_id, "attempt": attempt,
            "rc": proc_rc, "used_tokens": used_tok, "ts": iso_now(),
        })
        if not integrity.retry_safe(attempt_result, budget):
            error_note = integrity.usage_issue(attempt_result) or error_note or f"paid_or_unresolved_failure_rc_{proc_rc}"
            break
        if used_tok == 0:
            oom_reason = detect_v0_hw_oom(run_dir / tid)
            if oom_reason:
                error_note = f"a30_24gb_hw_oom({oom_reason[:140]})"
                store.record_oom_exclusion(tid, oom_reason[:140])
                print(f"[KB250 | {worker_id}] FAST-FAIL {jid}: {error_note} (recorded symmetric exclusion)", flush=True)
                break
        if attempt < 3:
            time.sleep(15.0)

    tdir = run_dir / tid
    audit: dict[str, Any] = {"gate_telemetry": camp.summarize_gate_telemetry(tdir)}
    rf = tdir / "result.json"
    if rf.is_file():
        r = qlib.read_json(rf)
        audit["starmind_result"] = {k: r.get(k) for k in (
            "status", "stop_reason", "promotions", "episodes", "optimization_outcome", "usage_status")}
        if isinstance(r.get("budget"), dict):
            audit["starmind_tokens"] = int(r["budget"].get("total") or 0)

    budget_obj = integrity.agent_budget(tdir)
    receipts = budget_obj.get("receipts") or []
    unconfirmed_turns = sum(1 for row in receipts if isinstance(row, dict) and row.get("total") is None)
    response_models = sorted({
        str(((row.get("usage") or {}).get("reportedModel")) or "").strip()
        for row in receipts
        if isinstance(row, dict) and str(((row.get("usage") or {}).get("reportedModel")) or "").strip()
    })
    model_mismatch = bool(
        is_v26 and any(rm.lower() not in ALLOWED_V26_REPORTED_MODELS for rm in response_models)
    )
    audit["unconfirmed_turns"] = unconfirmed_turns
    audit["response_models"] = response_models
    if model_mismatch:
        audit["model_mismatch_values"] = [rm for rm in response_models if rm.lower() not in ALLOWED_V26_REPORTED_MODELS]

    # Strict Post-Audit on exact promoted commit
    out_audit = tdir / "strict_kb250_audit"
    out_audit.mkdir(parents=True, exist_ok=True)
    promoted_py = out_audit / "promoted_kernel.py"
    extracted = extract_promoted_kernel(tdir, promoted_py, allow_head_fallback=(not is_v26))
    strict_pass = False
    strict_correct = False
    fast_102 = False
    static_ok = False
    infra_invalid = False
    starmind_tok = int(audit.get("starmind_tokens") or 0)
    starmind_stop = str((audit.get("starmind_result") or {}).get("stop_reason") or "")
    if not completed or integrity.usage_issue(audit.get("starmind_result") or {}) or model_mismatch:
        infra_invalid = True
        audit["starmind_tokens"] = max(starmind_tok, int(budget_obj.get("total") or 0))
        if model_mismatch and not error_note:
            error_note = f"model_mismatch({','.join(audit.get('model_mismatch_values') or response_models)})"
        elif not error_note:
            error_note = f"agent_run_incomplete(stop={starmind_stop or 'none'},rc={proc_rc})"

    def _run_strict_eval_under_lease(cand_py_path: Path, out_json: Path) -> tuple[bool, dict[str, Any] | None, str]:
        eval_active_f = lease_dir / "eval_active"
        eval_ready_f = lease_dir / "eval_ready"
        use_dyn_audit = False
        try:
            eval_ready_f.unlink(missing_ok=True)
            eval_active_f.write_text(str(os.getpid()), encoding="utf-8")
            dl = time.monotonic() + (30.0 if is_v26 else 10.0)
            while time.monotonic() < dl:
                if eval_ready_f.is_file():
                    use_dyn_audit = True
                    break
                time.sleep(0.05)
        except Exception:
            use_dyn_audit = False
        if not use_dyn_audit:
            eval_active_f.unlink(missing_ok=True)
            audit_shield = int(job.get("audit_shield_mib") or lvl_cfg.get("audit_shield_mib") or lvl_cfg["shield_mib"])
            t2.shield_persistent_lease(lease_dir, audit_shield)
        try:
            ev_env = os.environ.copy()
            ev_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            ev_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            ev_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            if use_dyn_audit:
                ev_env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1"
                ev_env["STARMIND_LEASE_DYNAMIC_DIR"] = str(lease_dir)
                hook_dir = str(V3_PROBE / ".lease_hook")
                prev_pp = ev_env.get("PYTHONPATH", "")
                ev_env["PYTHONPATH"] = f"{hook_dir}:{prev_pp}" if prev_pp else hook_dir
            cmd = [
                str(PYTHON), str(V3_PROBE / "scripts/strict_universal_final_eval.py"),
                "--reference", str(ref_path), "--candidate", str(cand_py_path),
                "--task-id", tid, "--mode", "final", "--seed", "1042",
                "--warmup", "10", "--timing-trials", "100", "--strip-template",
                "--gate-profile", str(lvl_cfg["gate_profile"]),
                "--v33-extra-ood",
                "--output", str(out_json),
            ]
            own_lease_pids: set[int] = set()
            for pf in (lease_dir / "holder.pid", lease_dir / "ready"):
                if pf.is_file():
                    try:
                        own_lease_pids.add(int(pf.read_text(encoding="utf-8").strip().split(":")[0]))
                    except Exception:
                        pass
            last_err = ""
            for _aud_try in range(3):
                pre_ext = camp.safe_compute_processes(gpu_uuid) - own_lease_pids
                if pre_ext:
                    last_err = f"pre_external_pids={sorted(pre_ext)}"
                    time.sleep(5.0)
                    continue
                out_json.unlink(missing_ok=True)
                aud_proc = subprocess.run(cmd, env=ev_env, text=True, capture_output=True, timeout=600)
                post_ext = camp.safe_compute_processes(gpu_uuid) - own_lease_pids
                if out_json.is_file():
                    uf_res_local = qlib.read_json(out_json)
                    clk_dict = uf_res_local.get("gpu_clock") or {}
                    clk_ok, clk_reason = is_audit_clock_healthy(clk_dict)
                    if post_ext or (not clk_ok):
                        audit["audit_interference_retry"] = {
                            "try": _aud_try + 1, "ext_pids": sorted(post_ext), "clock_status": clk_reason,
                        }
                        last_err = f"interference_or_clock(ext={sorted(post_ext)},clk={clk_reason})"
                        time.sleep(5.0)
                        continue
                    return True, uf_res_local, ""
                else:
                    stderr_tail = (aud_proc.stderr or "")[-240:]
                    last_err = f"audit_missing_json(rc={aud_proc.returncode}): {stderr_tail}"
                    if "out of memory" in stderr_tail.lower() or "cudaerrormemoryallocation" in stderr_tail.lower():
                        time.sleep(2.0)
                        continue
                    break
            return False, None, last_err
        except Exception as exc:
            return False, None, f"audit_exception: {type(exc).__name__}: {str(exc)[:180]}"
        finally:
            eval_active_f.unlink(missing_ok=True)
            eval_ready_f.unlink(missing_ok=True)
            t2.resume_persistent_lease(lease_dir)

    if not infra_invalid and extracted is None and int((audit.get("starmind_result") or {}).get("promotions") or 0) > 0:
        infra_invalid = True
        error_note = "missing_promoted_commit"
    if not infra_invalid and extracted is not None and int((audit.get("starmind_result") or {}).get("promotions") or 0) > 0:
        commit_sha, cand_sha = extracted
        audit["final_promotion_commit"] = commit_sha
        audit["final_candidate_sha256"] = cand_sha
        src_bytes = promoted_py.read_bytes()
        static_rej = hg32.hard_gate_v32_extra_rejects(src_bytes)
        lint_rej = hg33.hard_gate_v33_pre_eval_lint(src_bytes)
        audit["hg_v32_static_pass"] = not bool(static_rej)
        audit["hg_v32_static_rejects"] = static_rej
        audit["hg_v33_pre_lint_pass"] = not bool(lint_rej)
        audit["hg_v33_pre_lint_rejects"] = lint_rej
        static_ok = bool(audit["hg_v32_static_pass"]) and bool(audit["hg_v33_pre_lint_pass"])

        oj = out_audit / "universal_final_stripped.json"
        audit_valid_run, uf_res_got, last_aud_err = _run_strict_eval_under_lease(promoted_py, oj)
        if not audit_valid_run or uf_res_got is None:
            infra_invalid = True
            error_note = f"infra_audit_invalid: {last_aud_err[:180]}"
        else:
            audit["universal_final_stripped"] = uf_res_got
            uf_res = uf_res_got
            if not uf_res.get("benchmark_excluded") and (
                uf_res.get("valid") is not True or uf_res.get("contract_id") != integrity.FINAL_AUDIT_CONTRACT
                or uf_res.get("task_id") != tid
            ):
                infra_invalid = True
                error_note = "invalid_final_audit_evidence"
            strict_correct = bool(not infra_invalid and uf_res.get("strict_correct") is True
                                  and uf_res.get("execution_verified") is True and static_ok
                                  and uf_res.get("adv_6dist_passed") is True)
            strict_pass = bool(uf_res.get("all_pass")) and strict_correct
            sp_val = uf_res.get("speedup_eager")
            l3_gate = uf_res.get("l3_fusion_gate") if isinstance(uf_res.get("l3_fusion_gate"), dict) else {}
            l3_ver = True if lvl != "L3" else bool(l3_gate.get("l3_fusion_verified", l3_gate.get("passed", False)))
            fast_102 = bool(
                strict_correct
                and strict_pass
                and l3_ver
                and isinstance(sp_val, (int, float))
                and math.isfinite(float(sp_val))
                and float(sp_val) > 1.02
            )

    # Independent `Recovered` Audit Column (STRICTLY separate from Native; NEVER feeds online evolution!)
    recovered_strict_correct: bool | None = None
    recovered_fast_102: bool | None = None
    recovered_speedup: float | None = None
    recovered_audit: dict[str, Any] | None = None
    if (not infra_invalid) and int((audit.get("starmind_result") or {}).get("promotions") or 0) == 0 and (completed or starmind_tok > 300_000):
        rec_py = out_audit / "recovered_kernel.py"
        salv_meta = extract_best_salvage_kernel(tdir, rec_py, hg32, hg33)
        if salv_meta is not None:
            rec_oj = out_audit / "recovered_universal_final_stripped.json"
            rec_ok, rec_uf, rec_err = _run_strict_eval_under_lease(rec_py, rec_oj)
            if rec_ok and rec_uf is not None:
                rec_adv = bool(rec_uf.get("adv_6dist_passed", True))
                rec_sc = bool(rec_uf.get("strict_correct", rec_uf.get("all_pass"))) and rec_adv
                rec_sp = rec_uf.get("speedup_eager")
                rec_l3g = rec_uf.get("l3_fusion_gate") if isinstance(rec_uf.get("l3_fusion_gate"), dict) else {}
                rec_l3v = True if lvl != "L3" else bool(rec_l3g.get("l3_fusion_verified", rec_l3g.get("passed", False)))
                rec_f102 = bool(rec_sc and rec_l3v and isinstance(rec_sp, (int, float)) and math.isfinite(float(rec_sp)) and float(rec_sp) > 1.02)
                recovered_strict_correct = rec_sc
                recovered_fast_102 = rec_f102
                recovered_speedup = round(float(rec_sp), 4) if (rec_sc and isinstance(rec_sp, (int, float))) else None
                recovered_audit = {"selector": salv_meta, "universal_final_stripped": rec_uf}
            else:
                recovered_audit = {"selector": salv_meta, "error": rec_err}

    # Online v2.4/v2.6 Counterfactual 0-1 Card Distillation (STRICTLY post-audit verified, wave-synchronized!)
    online_evo: dict[str, Any] = {"attempted": False, "admitted_count": 0, "merged_count": 0}
    if (
        is_v24_family
        and arm in ("WIKI_PLUS_EVO", V26_ANCHOR_ARM)
        and job_stage == 1
        and job_rep == 1
        and (not infra_invalid)
        and (not is_v26 or unconfirmed_turns <= 1)
        and fast_102
        and static_ok
    ):
        online_evo["attempted"] = True
        try:
            uf_res = audit.get("universal_final_stripped") or {}
            if arm == V26_ANCHOR_ARM:
                pending_out = store.wave_anchor_pending_dir(job_wave) / f"{tid}.json"
                cur_evo_bank = store.wave_anchor_bank_path(job_wave)
                distill_v26 = False
                distill_min_sp = 1.02
            else:
                pending_out = store.wave_pending_dir(job_wave) / f"{tid}.json"
                cur_evo_bank = store.wave_evo_bank_path(job_wave)
                distill_v26 = is_v26
                distill_min_sp = 1.03 if is_v26 else 1.02
            receipt = ev23.distill_v24_verified_cards(
                run_dir=run_dir,
                task_info=task_info,
                strict_audit=uf_res,
                static_bank_path=store.human_bank,
                evo_bank_path=cur_evo_bank,
                pending_out_path=pending_out,
                hw_scope="nvidia/ampere/a30",
                min_speedup=distill_min_sp,
                v26_mode=distill_v26,
            )
            online_evo["receipt"] = receipt
            online_evo["admitted_count"] = len(receipt.get("admitted") or [])
            online_evo["merged_count"] = len(receipt.get("merged") or [])
            online_evo["rejected_count"] = len(receipt.get("rejected") or [])
            online_evo["pending_out"] = str(pending_out)
            online_evo["bank_size_after"] = int(receipt.get("total_evo_cards") or 0)
        except Exception as exc:
            online_evo["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    elif (not is_v24_family) and arm in ("V23_HYBRID", "V23_SELF_EVO") and (not infra_invalid) and fast_102 and static_ok:
        arm_bank = store.arm_banks[arm]
        bank_lock = store.out_dir / "banks" / f".{arm.lower()}_bank.lock"
        online_evo["attempted"] = True
        try:
            with bank_lock.open("a+") as blf:
                if fcntl is not None:
                    fcntl.flock(blf, fcntl.LOCK_EX)
                uf_res = audit.get("universal_final_stripped") or {}
                receipt = ev23.distill_v24_verified_cards(
                    run_dir=run_dir,
                    task_info=task_info,
                    strict_audit=uf_res,
                    static_bank_path=store.human_bank,
                    evo_bank_path=arm_bank,
                    pending_out_path=None,
                    hw_scope="nvidia/ampere/a30",
                    min_speedup=1.02,
                )
                bank_after = json.loads(arm_bank.read_text(encoding="utf-8"))
                online_evo["receipt"] = receipt
                online_evo["admitted_count"] = len(receipt.get("admitted") or [])
                online_evo["merged_count"] = len(receipt.get("merged") or [])
                online_evo["rejected_count"] = len(receipt.get("rejected") or [])
                online_evo["bank_size_after"] = len(bank_after.get("cards") or {})
        except Exception as exc:
            online_evo["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    exp_usage = summarize_v23_exp_usage(tdir, v22w)
    prom_traj = t2.summarize_promotion_trajectory(tdir)
    rec = {
        **job,
        "worker_revision": integrity.REVISION,
        "executed_wave": job_wave,
        "executed_evo_bank_sha256": expected_evo_sha,
        "protocol_version": "v2.6_kb100_1214" if is_v26 else "v2.5_hardened",
        "model_mismatch": model_mismatch,
        "response_models": response_models,
        "episodes": episodes_lim,
        "token_budget": tok_budget,
        "strict_correct": strict_correct,
        "fast_102": fast_102,
        "recovered_strict_correct": recovered_strict_correct,
        "recovered_fast_102": recovered_fast_102,
        "recovered_speedup": recovered_speedup,
        "recovered_audit": recovered_audit,
        "infra_invalid": infra_invalid,
        "effective_exp_mode": eff_exp,
        "batch_name": batch_name,
        "run_dir": str(run_dir),
        "worker_id": worker_id,
        "gpu_index": gpu_idx,
        "gpu_uuid": gpu_uuid,
        "returncode": proc_rc,
        "elapsed_s": elapsed_s,
        "status": "completed" if completed else "failed",
        "attempts_exhausted": 0 if completed else 1,
        "error_note": error_note,
        "experience_usage": exp_usage,
        "promotion_trajectory": prom_traj,
        "active_inject_cards": active_cards,
        "route_receipt": route_receipt,
        "online_evolution": online_evo,
        "audit": audit,
        "finished_at": iso_now(),
    }
    store.finish_job(jid, rec)
    store.export_dashboard()
    print(
        f"[KB250 | {worker_id}] DONE {jid} status={rec['status']} inv={infra_invalid} "
        f"prom={(audit.get('starmind_result') or {}).get('promotions')} "
        f"strict={strict_correct} fast102={fast_102} sp={(audit.get('universal_final_stripped') or {}).get('speedup_eager')} "
        f"evo_adm={online_evo.get('admitted_count')}/mrg={online_evo.get('merged_count')}",
        flush=True,
    )


def run_worker(
    store: CampaignStore,
    worker_id: str,
    gpu_idx: int,
    vram_mib: int,
    batch_prefix: str,
) -> int:
    rt = _runtime_imports()
    qlib = rt["qlib"]
    vram_mib = max(int(vram_mib), 23500)
    uuid_map = qlib.gpu_index_to_uuid()
    gpu_uuid = uuid_map[gpu_idx]

    claimed = False
    with qlib.CLAIM_LOCK.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        claims = qlib.read_json(qlib.CLAIM_FILE) if qlib.CLAIM_FILE.is_file() else {}
        existing = claims.get(str(gpu_idx))
        if not existing or not qlib.pid_alive(int(existing.get("pid") or -1)):
            claims[str(gpu_idx)] = {"worker": worker_id, "pid": os.getpid(), "ts": time.time()}
            qlib.write_json(qlib.CLAIM_FILE, claims)
            claimed = True
    if not claimed:
        print(f"[KB250 | {worker_id}] GPU {gpu_idx} already claimed; exiting", flush=True)
        return 0

    def _sig_exit(signum, _frame):
        print(f"[KB250 | {worker_id}] Caught signal {signum}; releasing GPU {gpu_idx} lease cleanly", flush=True)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _sig_exit)
    signal.signal(signal.SIGINT, _sig_exit)

    anchor_dir = V3_PROBE / f".gpu_anchor_g{gpu_idx}"
    anchor_pids: set[int] = set()
    if anchor_dir.is_dir():
        # P0-3 Zero-Gap Anchor Handoff: drop anchor slab to ~300 MiB (keeping CUDA context alive),
        # let new worker lease fill ~23 GiB overlapping, then retire anchor with 0.00 ms GPU gap!
        try:
            (anchor_dir / "shield").write_text("0", encoding="utf-8")
            time.sleep(0.35)
        except Exception:
            pass
        for pf_name in ("holder.pid", "supervisor.pid", "ready"):
            pf = anchor_dir / pf_name
            if pf.is_file():
                try:
                    anchor_pids.add(int(pf.read_text(encoding="utf-8").strip().split(":")[0]))
                except Exception:
                    pass

    orig_compute_procs = qlib.compute_processes
    if anchor_pids:
        def _anchor_exempt_compute_processes(uuid_arg: str) -> set[int]:
            return orig_compute_procs(uuid_arg) - anchor_pids
        qlib.compute_processes = _anchor_exempt_compute_processes

    lease = qlib.GpuLease(gpu_idx, gpu_uuid, vram_mib=vram_mib)
    try:
        started_ok = lease.start()
    finally:
        qlib.compute_processes = orig_compute_procs

    if not started_ok:
        qlib.release_gpu(gpu_idx)
        print(f"[KB250 | {worker_id}] Failed to acquire clean GPU {gpu_idx} lease; yielding", flush=True)
        return 1

    # New 23.5 GiB lease is now READY on the card -> retire anchor cleanly (0.00 ms gap!)
    if anchor_dir.is_dir():
        for apid in sorted(anchor_pids):
            if apid > 0 and qlib.pid_alive(apid):
                try:
                    os.kill(apid, signal.SIGTERM)
                except Exception:
                    pass
        time.sleep(0.4)
        for apid in sorted(anchor_pids):
            if apid > 0 and qlib.pid_alive(apid):
                try:
                    os.kill(apid, signal.SIGKILL)
                except Exception:
                    pass
        shutil.rmtree(anchor_dir, ignore_errors=True)
        print(f"[KB250 | {worker_id}] Zero-gap anchor handoff complete on GPU {gpu_idx} (retired anchor PIDs={sorted(anchor_pids)})", flush=True)
    assert lease.lease_dir is not None
    (lease.lease_dir / "gpu_uuid").write_text(gpu_uuid + "\n", encoding="utf-8")
    (lease.lease_dir / "owner.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    drain_self = store.out_dir / f".drain_{worker_id}"
    drain_global = store.out_dir / ".drain"
    drain_campaign = store.out_dir / ".drain_campaign"
    try:
        while True:
            if drain_global.is_file() or drain_campaign.is_file() or drain_self.is_file():
                if drain_self.is_file():
                    drain_self.unlink(missing_ok=True)
                print(f"[KB250 | {worker_id}] Graceful drain marker detected; exiting cleanly between jobs", flush=True)
                break
            bridge_ok, bridge_msg = wait_until_bridge_healthy(store, worker_id, max_hold_s=5400.0)
            if not bridge_ok:
                print(f"[KB250 | {worker_id}] Exiting cleanly before claim ({bridge_msg})", flush=True)
                break
            job = store.claim_next(worker_id, gpu_idx, gpu_uuid)
            if job is None:
                runnable, n_ip, n_done, n_tot, _ = store.counts()
                # If other workers are still finishing jobs that will unlock the next wave, hold lease and wait!
                if n_ip > 0 and n_done < n_tot:
                    m_chk = json.loads(store.manifest_path.read_text(encoding="utf-8")) if store.manifest_path.is_file() else {}
                    if not m_chk.get("cost_fuse_triggered"):
                        time.sleep(5.0)
                        continue
                break
            execute_kb250_job(store, job, worker_id, gpu_idx, gpu_uuid, lease.lease_dir, rt, batch_prefix=batch_prefix)
        return 0
    finally:
        lease.stop()
        qlib.release_gpu(gpu_idx)


def reap_orphan_gpu_leases(qlib: Any) -> list[str]:
    """Reap orphaned `.gpu_lease_gpu*_<owner_pid>` directories & holder processes whose owner worker died."""
    reaped: list[str] = []
    for ldir in sorted(V3_PROBE.glob(".gpu_lease_gpu*_*")):
        if not ldir.is_dir():
            continue
        m = re.search(r"_(\d+)$", ldir.name)
        if not m:
            continue
        owner_pid = int(m.group(1))
        if owner_pid > 0 and qlib.pid_alive(owner_pid):
            continue
        # Owner worker is dead — terminate any orphaned lease holder PIDs and remove lease dir
        for pf_name in ("holder.pid", "ready"):
            pf = ldir / pf_name
            if pf.is_file():
                try:
                    hpid = int(pf.read_text(encoding="utf-8").strip().split(":")[0])
                    if hpid > 0 and qlib.pid_alive(hpid):
                        os.kill(hpid, signal.SIGTERM)
                        time.sleep(0.5)
                        if qlib.pid_alive(hpid):
                            os.kill(hpid, signal.SIGKILL)
                except Exception:
                    pass
        shutil.rmtree(ldir, ignore_errors=True)
        reaped.append(ldir.name)
    return reaped


def run_supervisor(
    store: CampaignStore,
    *,
    max_gpus: int,
    vram_mib: int,
    batch_prefix: str,
    poll_s: float = 10.0,
    exclude_gpus: set[int] | None = None,
    extra_worker_args: list[str] | None = None,
) -> int:
    rt = _runtime_imports()
    qlib = rt["qlib"]
    camp = rt["camp"]
    excluded = set(exclude_gpus or set())
    worker_prefix = f"{batch_prefix}_w"

    store.init_manifest()
    store.export_dashboard()

    workers: dict[str, dict[str, Any]] = {}
    seq = 0
    print(
        f"[KB250 Supervisor] Started PID={os.getpid()} protocol={store.protocol} planned_jobs={len(store.jobs)} "
        f"max_gpus={max_gpus} exclude_gpus={sorted(excluded)} cost_fuse=${store.cost_fuse_usd:.2f} out={store.out_dir}",
        flush=True,
    )

    while True:
        for wid in list(workers.keys()):
            if workers[wid]["proc"].poll() is not None:
                workers.pop(wid, None)

        recov = store.recover_stale_in_progress(qlib)
        if recov:
            print(f"[KB250 Supervisor] Recovered stale in_progress jobs: {recov}", flush=True)
        reaped = reap_orphan_gpu_leases(qlib)
        if reaped:
            print(f"[KB250 Supervisor] Reaped orphan GPU leases: {reaped}", flush=True)

        claims_now = qlib.read_json(qlib.CLAIM_FILE) if qlib.CLAIM_FILE.is_file() else {}
        live_claims = {k: v for k, v in claims_now.items() if qlib.pid_alive(int((v or {}).get("pid") or -1))}
        adopted_workers: dict[str, dict[str, Any]] = {}
        for gstr, cinfo in live_claims.items():
            wname = str((cinfo or {}).get("worker") or "")
            if wname.startswith(worker_prefix):
                adopted_workers[wname] = {"pid": int(cinfo["pid"]), "gpu": int(gstr)}
        for w, info in workers.items():
            adopted_workers[w] = {"pid": info["pid"], "gpu": info["gpu"]}
        active_worker_count = len(adopted_workers)

        drain_active = (store.out_dir / ".drain").is_file() or (store.out_dir / ".drain_campaign").is_file()
        runnable, n_ip, n_done, n_tot, spend = store.counts()
        terminal = (not (runnable or n_ip or active_worker_count)) or (drain_active and n_ip == 0 and active_worker_count == 0)
        outcome = "draining" if drain_active else "running"
        if terminal:
            if drain_active and n_done < n_tot:
                outcome = "drained"
            else:
                outcome = "completed" if n_done == n_tot else (
                    "budget_stopped" if store.cost_fuse_usd > 0 and spend["estimated_usd"] >= store.cost_fuse_usd
                    else "incomplete")
        write_json_atomic(store.state_path, {
            "campaign": batch_prefix,
            "status": outcome,
            "pid": os.getpid(),
            "done": f"{n_done}/{n_tot}",
            "in_progress": n_ip,
            "runnable": runnable,
            "drain_active": drain_active,
            "max_gpus": max_gpus,
            "cost_fuse_usd": store.cost_fuse_usd,
            "spend": spend,
            "live_workers": adopted_workers,
            "updated_at_utc": iso_now(),
        })

        if drain_active and n_ip == 0 and active_worker_count == 0:
            print("[KB250 Supervisor] Drain marker active and all workers finished; exiting cleanly", flush=True)
            break
        if runnable == 0 and n_ip == 0 and active_worker_count == 0:
            break

        if (not drain_active) and runnable > 0 and active_worker_count < max_gpus:
            clean_gpus: list[int] = []
            try:
                for gidx, guuid, gname, mem, util in gpu_inventory():
                    if gidx in excluded:
                        continue
                    if "A30" in gname and str(gidx) not in live_claims and mem < 1000 and util < 15:
                        if camp.safe_compute_processes(guuid) == set():
                            clean_gpus.append(gidx)
            except Exception as exc:
                print(f"[KB250 Supervisor] GPU scan warn: {exc}", flush=True)

            # Prefer GPU 2 & GPU 3 first, then 0
            clean_gpus.sort(key=lambda g: (0 if g in (2, 3) else 1, g))
            for gidx in clean_gpus[: min(runnable, max_gpus - active_worker_count)]:
                seq += 1
                wid = f"{worker_prefix}{seq}_g{gidx}"
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                lf = (LOG_DIR / f"{batch_prefix}_worker_{wid}.log").open("ab")
                cmd = [
                    str(PYTHON), "-u", str(Path(__file__).resolve()),
                    "--worker", "--worker-id", wid,
                    "--gpu-index", str(gidx),
                    "--vram-mib", str(vram_mib),
                    "--out-dir", str(store.out_dir),
                    "--human-bank", str(store.human_bank),
                    "--cost-fuse-usd", str(store.cost_fuse_usd),
                    "--batch-prefix", batch_prefix,
                ] + (extra_worker_args or [])
                pr = subprocess.Popen(
                    cmd,
                    cwd=str(V3_PROBE),
                    stdin=subprocess.DEVNULL,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                lf.close()
                workers[wid] = {"proc": pr, "pid": pr.pid, "gpu": gidx}
                print(f"[KB250 Supervisor] Spawned {wid} (PID={pr.pid}) on GPU {gidx} (vram_lease={vram_mib} MiB)", flush=True)
                time.sleep(2.0)

        time.sleep(poll_s)

    store.export_dashboard()
    print(f"[KB250 Supervisor] {outcome} ({n_done}/{n_tot}), spend=${spend['estimated_usd']:.2f}", flush=True)
    return 0 if outcome == "completed" else 2


def run_preflight(store: CampaignStore) -> int:
    rt = _runtime_imports()
    ev23 = rt["ev23"]
    verify_frozen_integrity()
    store.init_manifest()

    # Validate routing on one L1, one L2, one L3 task across protocol arms (0 GPU, 0 LLM)
    sample_by_lvl: dict[str, dict[str, Any]] = {}
    for j in store.jobs:
        if j["level"] not in sample_by_lvl:
            sample_by_lvl[j["level"]] = j
    is_v26 = store.protocol == "v26_kb100_1214"
    test_arms = V26_ALL_ARMS if is_v26 else (V24_ALL_ARMS if store.protocol == "v24_clean" else ALL_ARMS)
    for lvl, j in sorted(sample_by_lvl.items()):
        ref_p = KB_ROOT / j["rel"]
        ref_src = ref_p.read_text(encoding="utf-8", errors="replace")
        for arm in test_arms:
            use_h = store.human_bank if arm in ("HUMAN_WIKI", "V23_HYBRID", "WIKI_STATIC", "WIKI_PLUS_EVO", V26_ANCHOR_ARM) else None
            if store.protocol in ("v24_clean", "v26_kb100_1214") and arm == "WIKI_PLUS_EVO":
                use_e = store.wave_evo_bank_path(1)
            elif is_v26 and arm == V26_ANCHOR_ARM:
                use_e = store.wave_anchor_bank_path(1)
            elif arm in ("V23_HYBRID", "V23_SELF_EVO"):
                use_e = store.arm_banks[arm]
            else:
                use_e = None
            pre_lvl_cfg = (
                (V24_LEVEL_CONFIG[lvl] if arm == V26_ANCHOR_ARM else V26_LEVEL_CONFIG[lvl])
                if is_v26
                else (V24_LEVEL_CONFIG[lvl] if store.protocol == "v24_clean" else LEVEL_CONFIG[lvl])
            )
            r = ev23.prepare_v23_arm_run(
                arm=arm,
                task_id=j["task_id"],
                run_id=f"_preflight_{j['task_id']}_{arm}",
                ref_source=ref_src,
                hw_scope="nvidia/ampere/a30",
                human_bank_path=use_h,
                self_evo_bank_path=use_e,
                loto=True,
                max_total_cards=int(pre_lvl_cfg["v23_max_total"]),
                out_dir=store.routed_dir,
                v26_mode=bool(is_v26 and arm != V26_ANCHOR_ARM),
            )
            assert "effective_exp_mode" in r
    store.export_dashboard()
    print(
        f"[KB250 Preflight] PASS! protocol={store.protocol} jobs={len(store.jobs)} (L1/L2/L3 verified), "
        f"frozen SHA-256 OK, human_bank={store.human_bank} OK",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="KB250 Unattended Multi-GPU Cross-Task Experience Campaign")
    ap.add_argument("--protocol", choices=("v26_kb100_1214", "v24_clean", "v23_legacy"), default="v24_clean")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--max-waves", type=int, default=12)
    ap.add_argument("--anchor-waves", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--human-bank", type=Path, default=DEFAULT_HUMAN_BANK)
    ap.add_argument("--cost-fuse-usd", type=float, default=255.0, help="Delta USD hard cost fuse (0 disables)")
    ap.add_argument("--max-gpus", type=int, default=3)
    ap.add_argument("--exclude-gpus", default="1", help="Comma-separated GPU indices to NEVER touch (default: 1 for teammate)")
    ap.add_argument("--vram-mib", type=int, default=23500)
    ap.add_argument("--batch-prefix", default="")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task IDs (e.g. L1_P1,L3_P1)")
    ap.add_argument("--arms", default="", help="Optional comma-separated subset of arms (e.g. WIKI_STATIC,WIKI_PLUS_EVO)")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-id", default="")
    ap.add_argument("--gpu-index", type=int, default=-1)
    ap.add_argument("--poll-s", type=float, default=10.0)
    ap.add_argument("--unlock-exp-off-per-wave", action="store_true")
    ap.add_argument("--extend-plan", action="store_true", help="Allow strictly prefix-preserving manifest wave extension")
    args = ap.parse_args()

    out_dir = args.out_dir or (
        V26_DEFAULT_OUT_DIR
        if args.protocol == "v26_kb100_1214"
        else (V24_DEFAULT_OUT_DIR if args.protocol == "v24_clean" else DEFAULT_OUT_DIR)
    )
    batch_prefix = args.batch_prefix or (
        "kb100_v26_1214_20261216"
        if args.protocol == "v26_kb100_1214"
        else ("kb250_v24_20261213" if args.protocol == "v24_clean" else "kb250_20261211")
    )
    exclude_gpus = {int(x.strip()) for x in args.exclude_gpus.split(",") if x.strip()}
    filter_tasks = {t.strip() for t in args.tasks.split(",") if t.strip()} or None
    filter_arms = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    if args.protocol == "v26_kb100_1214":
        jobs = build_v26_kb100_jobs(
            KB_ROOT,
            seed=args.seed,
            max_waves=args.max_waves,
            anchor_waves=args.anchor_waves,
            filter_tasks=filter_tasks,
            filter_arms=filter_arms,
        )
    elif args.protocol == "v24_clean":
        jobs = build_v24_clean_jobs(KB_ROOT, seed=args.seed, filter_tasks=filter_tasks, filter_arms=filter_arms)
    else:
        jobs = build_kb250_jobs(KB_ROOT, filter_tasks=filter_tasks, filter_arms=filter_arms)
    store = CampaignStore(
        out_dir,
        args.human_bank,
        jobs,
        cost_fuse_usd=args.cost_fuse_usd,
        protocol=args.protocol,
        batch_prefix=batch_prefix,
        allow_plan_extension=args.extend_plan,
    )
    if args.unlock_exp_off_per_wave:
        existing_pol = store._schedule_policy()
        if not existing_pol.get("unlock_exp_off_per_wave"):
            write_json_atomic(store.policy_path, {
                "schema": 1,
                "mode": "exp_off_per_completed_wave",
                "unlock_exp_off_per_wave": True,
                "prioritize_unlocked_exp_off": True,
                "activated_at_utc": iso_now(),
            })

    if args.init_only:
        store.init_manifest()
        store.export_dashboard()
        print(f"Initialized KB250 ({args.protocol}) manifest: {len(jobs)} jobs at {store.manifest_path}")
        return 0

    if args.preflight_only:
        return run_preflight(store)

    verify_frozen_integrity()

    if args.worker:
        return run_worker(store, args.worker_id, args.gpu_index, args.vram_mib, batch_prefix)

    extra: list[str] = ["--protocol", args.protocol, "--seed", str(args.seed)]
    if args.protocol == "v26_kb100_1214":
        extra += ["--max-waves", str(args.max_waves), "--anchor-waves", str(args.anchor_waves)]
    if args.tasks:
        extra += ["--tasks", args.tasks]
    if args.arms:
        extra += ["--arms", args.arms]
    return run_supervisor(
        store,
        max_gpus=args.max_gpus,
        vram_mib=args.vram_mib,
        batch_prefix=batch_prefix,
        poll_s=args.poll_s,
        exclude_gpus=exclude_gpus,
        extra_worker_args=extra,
    )


if __name__ == "__main__":
    raise SystemExit(main())
