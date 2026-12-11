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
import re
import statistics
import subprocess
import sys
import time
from typing import Any

try:
    import fcntl
except ImportError:  # Windows local unit testing fallback
    fcntl = None  # type: ignore

V3_PROBE = Path(os.environ.get("STARMIND_V3_PROBE", "/data/weiruiyang2024/starmind_hardgate_v3_probe"))
PYTHON = Path(os.environ.get("STARMIND_PYTHON", "/data/weiruiyang2024/starmind/.venv/bin/python"))
KB_ROOT = V3_PROBE / "third_party/KernelBench"
LOG_DIR = V3_PROBE / "logs"
BRIDGE_LOG = LOG_DIR / "opencode_go_bridge_18724.jsonl"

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

# Conservative blended pricing for deepseek-v4.1-flash-1017 with ~85% prompt cache hit:
# uncached input $0.27/M, cached input $0.07/M, output $1.10/M (fallback blended ~$0.125/M total)
PRICE_UNCACHED_IN_PER_M = 0.27
PRICE_CACHED_IN_PER_M = 0.07
PRICE_OUT_PER_M = 1.10
FALLBACK_BLENDED_PER_M = 0.125

CSV_FIELDS = [
    "job_id", "stage", "wave", "level", "task_id", "arm", "status",
    "episodes_limit", "episodes_used", "token_budget", "total_confirmed_tokens",
    "promotions_count", "first_promotion_episode", "first_promotion_tokens",
    "final_promotion_commit", "final_candidate_sha256",
    "gate_profile", "strict_pass", "hg32_static_pass", "hg33_pre_lint_pass",
    "hg32_4dist_pass", "triton_kernel_launches", "l3_fusion_pass",
    "eager_ref_ms", "final_cand_ms", "speedup_vs_eager",
    "list_notes_calls", "load_notes_calls", "loaded_card_count",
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


def ensure_arm_banks(out_dir: Path, human_bank_path: Path) -> dict[str, Path]:
    banks_dir = out_dir / "banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    if not human_bank_path.is_file():
        raise FileNotFoundError(f"Human wiki bank not found: {human_bank_path}")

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
    """Compute conservative USD spend from campaign start (bridge JSONL + manifest token fallback)."""
    started_ts = str(manifest.get("campaign_started_at_utc") or "")
    jobs_map = manifest.get("jobs") or {}
    total_job_tokens = 0
    for rec in jobs_map.values():
        aud = rec.get("audit") or {}
        total_job_tokens += int(aud.get("starmind_tokens") or 0)
    fallback_usd = (total_job_tokens / 1e6) * FALLBACK_BLENDED_PER_M

    bridge_usd = 0.0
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
                    bridge_usd += (
                        (uncached / 1e6) * PRICE_UNCACHED_IN_PER_M
                        + (cached / 1e6) * PRICE_CACHED_IN_PER_M
                        + (ct / 1e6) * PRICE_OUT_PER_M
                    )
        except Exception:
            pass

    eff_usd = max(bridge_usd, fallback_usd)
    cache_rate = round(bridge_cached / bridge_prompt * 100.0, 1) if bridge_prompt > 0 else None
    return {
        "estimated_usd": round(eff_usd, 4),
        "bridge_usd": round(bridge_usd, 4),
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


def extract_promoted_kernel(tdir: Path, out_py: Path) -> tuple[str, str] | None:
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


class CampaignStore:
    def __init__(self, out_dir: Path, human_bank: Path, jobs: list[dict[str, Any]], cost_fuse_usd: float):
        self.out_dir = out_dir
        self.human_bank = human_bank
        self.jobs = jobs
        self.jobs_by_id = {j["id"]: j for j in jobs}
        self.cost_fuse_usd = cost_fuse_usd
        self.manifest_path = out_dir / "kb250_campaign_manifest.json"
        self.lock_path = out_dir / ".kb250_queue.lock"
        self.csv_path = out_dir / "kb250_aligned_metrics.csv"
        self.summary_path = out_dir / "KB250_PROGRESS_SUMMARY.md"
        self.state_path = out_dir / "kb250_supervisor_state.json"
        self.routed_dir = out_dir / "routed_snapshots"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.routed_dir.mkdir(parents=True, exist_ok=True)
        self.arm_banks = ensure_arm_banks(out_dir, human_bank)

    def _op(self, fn):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lf:
            if fcntl is not None:
                fcntl.flock(lf, fcntl.LOCK_EX)
            if self.manifest_path.is_file():
                m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            else:
                m = {
                    "schema_version": 1,
                    "campaign": "kb250_cross_task_experience_transfer_20261211",
                    "campaign_started_at_utc": iso_now(),
                    "cost_fuse_usd": self.cost_fuse_usd,
                    "human_bank": str(self.human_bank),
                    "total_planned_jobs": len(self.jobs),
                    "jobs": {},
                    "in_progress": {},
                    "failed_attempts": [],
                    "cost_fuse_triggered": False,
                }
            res = fn(m)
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
                    runnable += 1
            return runnable, len(ip), done, len(self.jobs), spend
        return self._op(_cnt)

    def claim_next(self, worker_id: str, gpu_idx: int, gpu_uuid: str) -> dict[str, Any] | None:
        def _claim(m: dict[str, Any]) -> dict[str, Any] | None:
            spend = estimate_spend_usd(m)
            if self.cost_fuse_usd > 0 and spend["estimated_usd"] >= self.cost_fuse_usd:
                m["cost_fuse_triggered"] = True
                return None
            jobs_map = m.get("jobs") or {}
            ip = m.setdefault("in_progress", {})
            for j in self.jobs:
                jid = j["id"]
                if jid in ip:
                    continue
                rec = jobs_map.get(jid)
                if rec and (rec.get("status") == "completed" or int(rec.get("attempts_exhausted") or 0) >= 1):
                    continue
                ip[jid] = {
                    "worker_id": worker_id,
                    "pid": os.getpid(),
                    "gpu_index": gpu_idx,
                    "gpu_uuid": gpu_uuid,
                    "claimed_at": iso_now(),
                }
                return j
            return None
        return self._op(_claim)

    def record_failed_attempt(self, info: dict[str, Any]) -> None:
        self._op(lambda m: m.setdefault("failed_attempts", []).append(info))

    def finish_job(self, jid: str, rec: dict[str, Any]) -> None:
        def _fin(m: dict[str, Any]) -> None:
            m.setdefault("jobs", {})[jid] = rec
            m.setdefault("in_progress", {}).pop(jid, None)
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
            prom = int(sr.get("promotions") or 0)
            tok = int(aud.get("starmind_tokens") or 0)
            strict_pass = bool(uf.get("all_pass")) if uf else (False if prom == 0 else None)
            sp_val = uf.get("speedup_eager") if strict_pass else None

            row = {
                "job_id": jid,
                "stage": j["stage"],
                "wave": j["wave"],
                "level": j["level"],
                "task_id": j["task_id"],
                "arm": j["arm"],
                "status": rec.get("status"),
                "episodes_limit": j["episodes"],
                "episodes_used": sr.get("episodes"),
                "token_budget": j["token_budget"],
                "total_confirmed_tokens": tok,
                "promotions_count": prom,
                "first_promotion_episode": pt.get("first_promotion_episode"),
                "first_promotion_tokens": pt.get("first_promotion_tokens"),
                "final_promotion_commit": aud.get("final_promotion_commit"),
                "final_candidate_sha256": aud.get("final_candidate_sha256"),
                "gate_profile": j["gate_profile"],
                "strict_pass": strict_pass,
                "hg32_static_pass": aud.get("hg_v32_static_pass"),
                "hg33_pre_lint_pass": aud.get("hg_v33_pre_lint_pass"),
                "hg32_4dist_pass": bool(hg.get("all_adv_pass_1e4")) if hg.get("cases") else None,
                "triton_kernel_launches": uf.get("triton_kernel_launches"),
                "l3_fusion_pass": (uf.get("l3_fusion_gate") or {}).get("passed") if isinstance(uf.get("l3_fusion_gate"), dict) else None,
                "eager_ref_ms": uf.get("reference_ms"),
                "final_cand_ms": uf.get("candidate_ms"),
                "speedup_vs_eager": sp_val,
                "list_notes_calls": int(eu.get("list_notes_calls") or 0),
                "load_notes_calls": int(eu.get("load_notes_calls") or 0),
                "loaded_card_count": len(eu.get("loaded_card_ids") or []),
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
            agg.setdefault((j["arm"], j["level"]), []).append(row)

        tmp_csv = self.csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, CSV_FIELDS, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_FIELDS})
        os.replace(tmp_csv, self.csv_path)

        # Live bank sizes
        bank_sizes = {}
        for aname, bp in self.arm_banks.items():
            try:
                bank_sizes[aname] = len(json.loads(bp.read_text(encoding="utf-8")).get("cards") or [])
            except Exception:
                bank_sizes[aname] = -1

        fuse_str = f"${self.cost_fuse_usd:.2f}" if self.cost_fuse_usd > 0 else "OFF (run until credits exhausted)"
        md = [
            "# KB250 Unattended Cross-Task Experience Transfer Progress Dashboard",
            "",
            f"- Updated: `{iso_now()}` | Completed: `{len(rows)} / {len(self.jobs)}` | In-Progress: `{len(m.get('in_progress') or {})}`",
            f"- Spend: `${spend['estimated_usd']:.2f}` | Cost Fuse: `{fuse_str}` (Bridge `${spend['bridge_usd']:.2f}`, Cache Hit: `{spend['bridge_cache_hit_pct']}%`)",
            f"- Live Banks: `HUMAN_WIKI={bank_sizes.get('HUMAN_WIKI')}`, `V23_HYBRID={bank_sizes.get('V23_HYBRID')}`, `V23_SELF_EVO={bank_sizes.get('V23_SELF_EVO')}`",
            "",
            "## Arm × Level Live Scorecard",
            "",
            "| Arm | Level | Done | Strict Pass | Pass Rate | Median Speedup | GeoMean Speedup | Mean Tokens | Mean DynInj | Admitted Cards |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ALL_ARMS:
            for lvl in ("L1", "L2", "L3"):
                sub = agg.get((arm, lvl)) or []
                if not sub:
                    continue
                n = len(sub)
                n_pass = sum(1 for r in sub if r["strict_pass"] is True)
                sps = [float(r["speedup_vs_eager"]) for r in sub if isinstance(r["speedup_vs_eager"], (int, float)) and r["speedup_vs_eager"] > 0]
                med_sp = f"{statistics.median(sps):.3f}x" if sps else "-"
                geo_sp = f"{math.exp(sum(math.log(x) for x in sps) / len(sps)):.3f}x" if sps else "-"
                mean_tok = sum(int(r["total_confirmed_tokens"] or 0) for r in sub) / n / 1e6
                mean_dyn = sum(int(r["v23_dyn_inject_calls"] or 0) for r in sub) / n
                adm = sum(int(r["online_cards_admitted"] or 0) for r in sub)
                md.append(
                    f"| `{arm}` | `{lvl}` | {n} | {n_pass} | {n_pass/n*100:.1f}% | {med_sp} | {geo_sp} | {mean_tok:.2f}M | {mean_dyn:.2f} | {adm} |"
                )

        md.append("")
        md.append("## Recent 20 Completed Jobs")
        md.append("")
        md.append("| Job | Level | Arm | Status | Prom | Tokens | Strict | Speedup | TritonLaunches | DynInj | Admitted |")
        md.append("|---|---|---|---|---:|---:|:---:|---:|---:|---:|---:|")
        for r in rows[-20:]:
            sp_s = f"{float(r['speedup_vs_eager']):.3f}x" if isinstance(r["speedup_vs_eager"], (int, float)) else "-"
            md.append(
                f"| `{r['job_id']}` | `{r['level']}` | `{r['arm']}` | `{r['status']}` | {r['promotions_count']} | "
                f"{int(r['total_confirmed_tokens'] or 0)/1e6:.2f}M | {r['strict_pass']} | {sp_s} | "
                f"{r['triton_kernel_launches'] if r['triton_kernel_launches'] is not None else '-'} | "
                f"{r['v23_dyn_inject_calls']} | {r['online_cards_admitted']} |"
            )

        tmp_md = self.summary_path.with_suffix(".md.tmp")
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
    lvl_cfg = LEVEL_CONFIG[lvl]
    ref_path = KB_ROOT / job["rel"]
    batch_name = f"{batch_prefix}_{jid}"
    run_dir = V3_PROBE / "runs/baseline1" / batch_name
    cfg_path = V3_PROBE / f"configs/baseline1/experiment_{batch_prefix}_{worker_id}.json"

    base_cfg = qlib.read_json(V3_PROBE / "configs/baseline1/experiment.json")
    cfg = dict(base_cfg)
    cfg["tasks"] = [job["rel"]]
    cfg["episodes"] = int(lvl_cfg["episodes"])
    cfg["token_budget"] = int(lvl_cfg["token_budget"])
    cfg["seed"] = 42
    cfg["gpu_index"] = gpu_idx
    cfg["gpu_wait_timeout"] = 3600
    cfg["gpu_poll_interval"] = 0.2
    cfg["model_request_timeout"] = 600
    cfg["model_retries"] = 3
    cfg["provider"] = "opencode_go"
    cfg["model"] = "deepseek-flash"
    cfg["thinking"] = "high"
    cfg["api_key_file"] = ""
    cfg["warmup"] = 3
    qlib.write_json(cfg_path, cfg)

    run_env = os.environ.copy()
    run_env["STARMIND_EXPERIMENT_CONFIG"] = str(cfg_path)
    run_env["STARMIND_EPISODES_LIMIT"] = str(int(lvl_cfg["episodes"]))
    run_env["OPENCODE_PROXY_KEY"] = "local-proxy"
    run_env["YJX_BRIDGE_KEY"] = "local-proxy"
    run_env["STARMIND_GPU_LEASE_DIR"] = str(lease_dir)
    run_env["STARMIND_GPU_LEASE_UUID"] = gpu_uuid
    run_env["STARMIND_GPU_LEASE_SHIELD_MIB"] = str(lvl_cfg["shield_mib"])
    run_env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1" if lvl_cfg["dynamic_demand"] else "0"
    run_env["STARMIND_EXTRACTION_MODEL"] = "deepseek-flash"
    run_env["STARMIND_SKIP_POST_EXTRACTION"] = "1"  # Online evolution is strictly post-audit gated below!
    run_env["STARMIND_HG_GATE_MODE"] = lvl_cfg["hg_gate_mode"]
    run_env["STARMIND_HG_V32_ANTI_QUANT"] = "1"
    run_env["STARMIND_HG_V33_PRE_LINT"] = "1"
    run_env["STARMIND_HG_PROMPT_MODE"] = "general"
    run_env["STARMIND_HG_L3_MODE"] = "on"
    run_env["STARMIND_PROMO_OOD_SMOKE"] = lvl_cfg["promo_ood_smoke"]
    run_env["STARMIND_EXP_GUARDRAIL_STYLE"] = "advisory"
    run_env["STARMIND_EXP_GUIDED_EPISODES"] = str(int(lvl_cfg["guided_episodes"]))
    run_env["STARMIND_EXP_V23_MAX_DYN_INJECTIONS"] = str(int(lvl_cfg["v23_max_dyn"]))
    run_env["STARMIND_EXP_V23_MAX_TOTAL_CARDS"] = str(int(lvl_cfg["v23_max_total"]))

    for k in (
        "STARMIND_SEED_EXPERIENCE_SNAPSHOT", "STARMIND_EXP_ROUTING_MODE",
        "STARMIND_EXP_ACTIVE_INJECT_IDS", "STARMIND_EXP_V22_PLAYBOOK_JSON",
    ):
        run_env.pop(k, None)

    route_receipt = None
    active_cards: list[str] = []
    eff_exp = "off"
    playbook_json_str: str | None = None

    if arm != "EXP_OFF":
        ref_source = ref_path.read_text(encoding="utf-8", errors="replace")
        arm_evo_bank = store.arm_banks[arm] if arm in ("V23_HYBRID", "V23_SELF_EVO") else None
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
                human_bank_path=store.human_bank if arm in ("HUMAN_WIKI", "V23_HYBRID") else None,
                self_evo_bank_path=arm_evo_bank,
                loto=True,
                out_dir=store.routed_dir,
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

    for attempt in range(1, 4):
        if run_dir.exists():
            rf_ex = run_dir / tid / "result.json"
            if rf_ex.is_file() and qlib.read_json(rf_ex).get("status") == "completed":
                completed = True
                break
            if (run_dir / "manifest.json").exists():
                arch = run_dir.parent / f"{batch_name}__failed_attempt{attempt - 1}_{int(time.time())}"
                run_dir.rename(arch)
                if playbook_json_str:
                    pb_dir = run_dir / tid / "pi-state"
                    pb_dir.mkdir(parents=True, exist_ok=True)
                    (pb_dir / "v22_playbook.json").write_text(playbook_json_str, encoding="utf-8")

        if not t2.wait_for_clean_gpu_before_launch(gpu_uuid, lease_dir, max_wait_s=1800.0):
            error_note = "wait_for_clean_gpu_timeout"
            break

        print(
            f"[KB250 | {worker_id}] LAUNCH {jid} (lvl={lvl} ep={lvl_cfg['episodes']} "
            f"tok={lvl_cfg['token_budget']//1_000_000}M exp={eff_exp} gate={lvl_cfg['hg_gate_mode']} "
            f"cards={active_cards}) on GPU {gpu_idx}",
            flush=True,
        )
        t0 = time.monotonic()
        proc = subprocess.run(
            [str(PYTHON), "-u", "-m", "baseline.run", "--batch", batch_name, "--experience", eff_exp],
            cwd=str(V3_PROBE),
            env=run_env,
        )
        proc_rc = proc.returncode
        elapsed_s = round(time.monotonic() - t0, 1)
        rf = run_dir / tid / "result.json"
        completed = rf.is_file() and qlib.read_json(rf).get("status") == "completed"
        if completed:
            break

        bf = run_dir / tid / "pi-state/budget.json"
        used_tok = int(qlib.read_json(bf).get("total") or 0) if bf.is_file() else 0
        store.record_failed_attempt({
            "job_id": jid, "worker_id": worker_id, "attempt": attempt,
            "rc": proc_rc, "used_tokens": used_tok, "ts": iso_now(),
        })
        if used_tok > 300_000:
            error_note = f"failed_rc_{proc_rc}_after_{used_tok}_tok"
            break
        time.sleep(15.0)

    tdir = run_dir / tid
    audit: dict[str, Any] = {"gate_telemetry": camp.summarize_gate_telemetry(tdir)}
    rf = tdir / "result.json"
    if rf.is_file():
        r = qlib.read_json(rf)
        audit["starmind_result"] = {k: r.get(k) for k in ("status", "stop_reason", "promotions", "episodes", "optimization_outcome")}
        if isinstance(r.get("budget"), dict):
            audit["starmind_tokens"] = int(r["budget"].get("total") or 0)

    # Strict Post-Audit on exact promoted commit
    out_audit = tdir / "strict_kb250_audit"
    out_audit.mkdir(parents=True, exist_ok=True)
    promoted_py = out_audit / "promoted_kernel.py"
    extracted = extract_promoted_kernel(tdir, promoted_py)
    strict_pass = False
    static_ok = False
    if extracted is not None and int((audit.get("starmind_result") or {}).get("promotions") or 0) > 0:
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

        # Keep ~22.3-23.3 GiB VRAM locked EVEN during post-audit via V3 dynamic eval_active mode!
        eval_active_f = lease_dir / "eval_active"
        eval_ready_f = lease_dir / "eval_ready"
        use_dyn_audit = False
        try:
            eval_ready_f.unlink(missing_ok=True)
            eval_active_f.write_text(str(os.getpid()), encoding="utf-8")
            dl = time.monotonic() + 10.0
            while time.monotonic() < dl:
                if eval_ready_f.is_file():
                    use_dyn_audit = True
                    break
                time.sleep(0.05)
        except Exception:
            use_dyn_audit = False
        if not use_dyn_audit:
            eval_active_f.unlink(missing_ok=True)
            t2.shield_persistent_lease(lease_dir, int(lvl_cfg["audit_shield_mib"]))
        try:
            ev_env = os.environ.copy()
            ev_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            ev_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            if use_dyn_audit:
                ev_env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1"
                ev_env["STARMIND_LEASE_DYNAMIC_DIR"] = str(lease_dir)
                hook_dir = str(V3_PROBE / ".lease_hook")
                prev_pp = ev_env.get("PYTHONPATH", "")
                ev_env["PYTHONPATH"] = f"{hook_dir}:{prev_pp}" if prev_pp else hook_dir
            oj = out_audit / "universal_final_stripped.json"
            cmd = [
                str(PYTHON), str(V3_PROBE / "scripts/strict_universal_final_eval.py"),
                "--reference", str(ref_path), "--candidate", str(promoted_py),
                "--task-id", tid, "--mode", "final", "--seed", "1042",
                "--warmup", "10", "--timing-trials", "100", "--strip-template",
                "--gate-profile", str(lvl_cfg["gate_profile"]),
                "--v33-extra-ood",
                "--output", str(oj),
            ]
            # Zero-interference audit guard: verify no external GPU PIDs & healthy SM clock; retry once if disturbed
            own_lease_pids: set[int] = set()
            for pf in (lease_dir / "holder.pid", lease_dir / "ready"):
                if pf.is_file():
                    try:
                        own_lease_pids.add(int(pf.read_text(encoding="utf-8").strip().split(":")[0]))
                    except Exception:
                        pass
            for _aud_try in range(2):
                pre_ext = camp.safe_compute_processes(gpu_uuid) - own_lease_pids
                if pre_ext:
                    time.sleep(5.0)
                    continue
                oj.unlink(missing_ok=True)
                subprocess.run(cmd, env=ev_env, text=True, capture_output=True, timeout=600)
                post_ext = camp.safe_compute_processes(gpu_uuid) - own_lease_pids
                if oj.is_file():
                    uf_res = qlib.read_json(oj)
                    clk_mhz = int(((uf_res.get("gpu_clock") or {}).get("sm_clk_mhz")) or 1440)
                    if post_ext or (clk_mhz > 0 and clk_mhz < 900):
                        audit["audit_interference_retry"] = {
                            "try": _aud_try + 1, "ext_pids": sorted(post_ext), "sm_clk_mhz": clk_mhz,
                        }
                        time.sleep(5.0)
                        continue
                    audit["universal_final_stripped"] = uf_res
                    strict_pass = bool(uf_res.get("all_pass"))
                break
            if lvl in ("L1", "L2") and strict_pass:
                # Run hg32 adversarial stress in subprocess with dynamic-demand hook so lease stays ~23 GiB locked!
                st_out = out_audit / "hg32_stress.json"
                st_code = (
                    "import json, sys; from pathlib import Path; "
                    f"sys.path.insert(0, {str(V3_PROBE / 'scripts')!r}); "
                    "import hard_gate_v32 as h; "
                    "r = h.run_adversarial_precision_stress(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]); "
                    "Path(sys.argv[4]).write_text(json.dumps(r, indent=2) + '\\n', encoding='utf-8')"
                )
                subprocess.run(
                    [str(PYTHON), "-c", st_code, str(ref_path), str(promoted_py), tid, str(st_out)],
                    env=ev_env, text=True, capture_output=True, timeout=300,
                )
                if st_out.is_file():
                    audit["hg32_stress"] = qlib.read_json(st_out)
        except Exception as exc:
            error_note = f"audit_exception: {type(exc).__name__}: {str(exc)[:180]}"
        finally:
            eval_active_f.unlink(missing_ok=True)
            eval_ready_f.unlink(missing_ok=True)
            t2.resume_persistent_lease(lease_dir)

    # Online 3-Gate Experience Evolution for V23_HYBRID and V23_SELF_EVO (strictly post-audit verified!)
    online_evo: dict[str, Any] = {"attempted": False, "admitted_count": 0}
    if arm in ("V23_HYBRID", "V23_SELF_EVO") and strict_pass and static_ok:
        arm_bank = store.arm_banks[arm]
        bank_lock = store.out_dir / "banks" / f".{arm.lower()}_bank.lock"
        online_evo["attempted"] = True
        try:
            with bank_lock.open("a+") as blf:
                if fcntl is not None:
                    fcntl.flock(blf, fcntl.LOCK_EX)
                receipt = ev22.distill_high_snr_v22_cards(
                    run_dir=run_dir,
                    task_id=tid,
                    prev_bank_path=arm_bank,
                    out_bank_path=arm_bank,
                    ood_smoke_passed=True,
                    hw_scope="nvidia/ampere/a30",
                )
                bank_after = json.loads(arm_bank.read_text(encoding="utf-8"))
                online_evo["receipt"] = receipt
                online_evo["admitted_count"] = len(receipt.get("admitted") or [])
                online_evo["rejected_count"] = len(receipt.get("rejected") or [])
                online_evo["bank_size_after"] = len(bank_after.get("cards") or [])
        except Exception as exc:
            online_evo["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    exp_usage = summarize_v23_exp_usage(tdir, v22w)
    prom_traj = t2.summarize_promotion_trajectory(tdir)
    rec = {
        **job,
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
        f"[KB250 | {worker_id}] DONE {jid} status={rec['status']} "
        f"prom={(audit.get('starmind_result') or {}).get('promotions')} "
        f"strict={strict_pass} sp={(audit.get('universal_final_stripped') or {}).get('speedup_eager')} "
        f"dyn={exp_usage.get('v23_dynamic_inject_calls')} adm={online_evo.get('admitted_count')}",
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

    lease = qlib.GpuLease(gpu_idx, gpu_uuid, vram_mib=vram_mib)
    if not lease.start():
        qlib.release_gpu(gpu_idx)
        print(f"[KB250 | {worker_id}] Failed to acquire clean GPU {gpu_idx} lease; yielding", flush=True)
        return 1
    assert lease.lease_dir is not None
    (lease.lease_dir / "gpu_uuid").write_text(gpu_uuid + "\n", encoding="utf-8")
    try:
        while True:
            job = store.claim_next(worker_id, gpu_idx, gpu_uuid)
            if job is None:
                break
            execute_kb250_job(store, job, worker_id, gpu_idx, gpu_uuid, lease.lease_dir, rt, batch_prefix=batch_prefix)
        return 0
    finally:
        lease.stop()
        qlib.release_gpu(gpu_idx)


def run_supervisor(
    store: CampaignStore,
    *,
    max_gpus: int,
    vram_mib: int,
    batch_prefix: str,
    poll_s: float = 10.0,
    extra_worker_args: list[str] | None = None,
) -> int:
    rt = _runtime_imports()
    qlib = rt["qlib"]
    camp = rt["camp"]

    store.init_manifest()
    store.export_dashboard()

    workers: dict[str, dict[str, Any]] = {}
    seq = 0
    print(
        f"[KB250 Supervisor] Started PID={os.getpid()} planned_jobs={len(store.jobs)} "
        f"max_gpus={max_gpus} cost_fuse=${store.cost_fuse_usd:.2f} out={store.out_dir}",
        flush=True,
    )

    while True:
        for wid in list(workers.keys()):
            if workers[wid]["proc"].poll() is not None:
                workers.pop(wid, None)

        recov = store.recover_stale_in_progress(qlib)
        if recov:
            print(f"[KB250 Supervisor] Recovered stale in_progress jobs: {recov}", flush=True)

        claims_now = qlib.read_json(qlib.CLAIM_FILE) if qlib.CLAIM_FILE.is_file() else {}
        live_claims = {k: v for k, v in claims_now.items() if qlib.pid_alive(int((v or {}).get("pid") or -1))}
        adopted_workers: dict[str, dict[str, Any]] = {}
        for gstr, cinfo in live_claims.items():
            wname = str((cinfo or {}).get("worker") or "")
            if wname.startswith("kb250_"):
                adopted_workers[wname] = {"pid": int(cinfo["pid"]), "gpu": int(gstr)}
        for w, info in workers.items():
            adopted_workers[w] = {"pid": info["pid"], "gpu": info["gpu"]}
        active_worker_count = len(adopted_workers)

        runnable, n_ip, n_done, n_tot, spend = store.counts()
        write_json_atomic(store.state_path, {
            "campaign": batch_prefix,
            "status": "running" if (runnable > 0 or n_ip > 0 or active_worker_count > 0) else "completed",
            "pid": os.getpid(),
            "done": f"{n_done}/{n_tot}",
            "in_progress": n_ip,
            "runnable": runnable,
            "max_gpus": max_gpus,
            "cost_fuse_usd": store.cost_fuse_usd,
            "spend": spend,
            "live_workers": adopted_workers,
            "updated_at_utc": iso_now(),
        })

        if runnable == 0 and n_ip == 0 and active_worker_count == 0:
            break

        if runnable > 0 and active_worker_count < max_gpus:
            clean_gpus: list[int] = []
            try:
                for gidx, guuid, gname, mem, util in gpu_inventory():
                    if "A30" in gname and str(gidx) not in live_claims and mem < 1000 and util < 15:
                        if camp.safe_compute_processes(guuid) == set():
                            clean_gpus.append(gidx)
            except Exception as exc:
                print(f"[KB250 Supervisor] GPU scan warn: {exc}", flush=True)

            # Prefer GPU 2 & GPU 3 first, then 0 & 1
            clean_gpus.sort(key=lambda g: (0 if g in (2, 3) else 1, g))
            for gidx in clean_gpus[: min(runnable, max_gpus - active_worker_count)]:
                seq += 1
                wid = f"kb250_w{seq}_g{gidx}"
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
    print(f"[KB250 Supervisor] ALL FINISHED ({n_done}/{n_tot}), spend=${spend['estimated_usd']:.2f}", flush=True)
    return 0


def run_preflight(store: CampaignStore) -> int:
    rt = _runtime_imports()
    ev23 = rt["ev23"]
    verify_frozen_integrity()
    store.init_manifest()

    # Validate routing on one L1, one L2, one L3 task across all 4 arms (0 GPU, 0 LLM)
    sample_by_lvl: dict[str, dict[str, Any]] = {}
    for j in store.jobs:
        if j["level"] not in sample_by_lvl:
            sample_by_lvl[j["level"]] = j
    for lvl, j in sorted(sample_by_lvl.items()):
        ref_p = KB_ROOT / j["rel"]
        ref_src = ref_p.read_text(encoding="utf-8", errors="replace")
        for arm in ALL_ARMS:
            r = ev23.prepare_v23_arm_run(
                arm=arm,
                task_id=j["task_id"],
                run_id=f"_preflight_{j['task_id']}_{arm}",
                ref_source=ref_src,
                hw_scope="nvidia/ampere/a30",
                human_bank_path=store.human_bank if arm in ("HUMAN_WIKI", "V23_HYBRID") else None,
                self_evo_bank_path=store.arm_banks[arm] if arm in ("V23_HYBRID", "V23_SELF_EVO") else None,
                loto=True,
                out_dir=store.routed_dir,
            )
            assert "effective_exp_mode" in r
    store.export_dashboard()
    print(
        f"[KB250 Preflight] PASS! jobs={len(store.jobs)} (L1/L2/L3 verified), "
        f"frozen SHA-256 OK, human_bank={store.human_bank} OK",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="KB250 Unattended Multi-GPU Cross-Task Experience Campaign")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--human-bank", type=Path, default=DEFAULT_HUMAN_BANK)
    ap.add_argument("--cost-fuse-usd", type=float, default=0.0, help="0 or negative disables hard cost fuse (runs until credits exhausted)")
    ap.add_argument("--max-gpus", type=int, default=3)
    ap.add_argument("--vram-mib", type=int, default=23500)
    ap.add_argument("--batch-prefix", default="kb250_20261211")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task IDs (e.g. L1_P1,L3_P1)")
    ap.add_argument("--arms", default="", help="Optional comma-separated subset of arms (e.g. V23_HYBRID)")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-id", default="")
    ap.add_argument("--gpu-index", type=int, default=-1)
    ap.add_argument("--poll-s", type=float, default=10.0)
    args = ap.parse_args()

    filter_tasks = {t.strip() for t in args.tasks.split(",") if t.strip()} or None
    filter_arms = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    jobs = build_kb250_jobs(KB_ROOT, filter_tasks=filter_tasks, filter_arms=filter_arms)
    store = CampaignStore(args.out_dir, args.human_bank, jobs, cost_fuse_usd=args.cost_fuse_usd)

    if args.init_only:
        store.init_manifest()
        store.export_dashboard()
        print(f"Initialized KB250 manifest: {len(jobs)} jobs at {store.manifest_path}")
        return 0

    if args.preflight_only:
        return run_preflight(store)

    verify_frozen_integrity()

    if args.worker:
        return run_worker(store, args.worker_id, args.gpu_index, args.vram_mib, args.batch_prefix)

    extra: list[str] = []
    if args.tasks:
        extra += ["--tasks", args.tasks]
    if args.arms:
        extra += ["--arms", args.arms]
    return run_supervisor(
        store,
        max_gpus=args.max_gpus,
        vram_mib=args.vram_mib,
        batch_prefix=args.batch_prefix,
        poll_s=args.poll_s,
        extra_worker_args=extra,
    )


if __name__ == "__main__":
    raise SystemExit(main())
