#!/usr/bin/env python3
"""Read-only KB250 integrity check. Never creates a CampaignStore or writes into an experiment."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
GATE_DIR = HERE.parents[1] / "starmind_v22_hg32/hardgate"
if GATE_DIR.is_dir():
    sys.path.insert(0, str(GATE_DIR))
from hard_gate_v33 import FINAL_AUDIT_CONTRACT, KB250_EXCLUDED_TASKS

ARMS = ("WIKI_STATIC", "WIKI_PLUS_EVO")
UNRESOLVED = ("retry_exhausted", "inflight", "retry_pending")
REVISION = "kb250-integrity-1"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _optional(path):
    return _read(path) if path.is_file() else {}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usage_issue(result):
    status = result.get("usage_status")
    stop = str(result.get("stop_reason") or "")
    if status in UNRESOLVED or stop.startswith("model_usage_"):
        return stop if stop.startswith("model_usage_") else "model_usage_" + status
    return None


def agent_budget(task_dir):
    """The root ledger is authoritative; do not retry a paid job on a missing mirror."""
    for f in (task_dir / "budget.json", task_dir / "pi-state/budget.json"):
        if f.is_file():
            return _read(f)
    return {}


def retry_safe(result, budget):
    if usage_issue(result) or any(budget.get(k) for k in (*UNRESOLVED, "unknown")):
        return False
    return not (budget.get("total") or (result.get("budget") or {}).get("total"))


def loaded_ids(usage):
    return sorted({str(cid).split("@", 1)[0] for cid in (
        usage.get("loaded_cards") or usage.get("loaded_card_ids") or []) if cid})


def publication_ok(job, record):
    """Only a completed native run with matching task, wave and snapshot can publish."""
    audit = record.get("audit") or {}
    source = audit.get("universal_final_stripped") or {}
    receipt = record.get("route_receipt") or {}
    sr = audit.get("starmind_result") or {}
    is_v26 = record.get("protocol_version") == "v2.6_kb100_1214"
    if is_v26:
        if int(audit.get("unconfirmed_turns") or 0) > 1:
            return False
        if "starmind_tokens" in audit and int(audit.get("starmind_tokens") or 0) <= 0:
            return False
        if record.get("model_mismatch"):
            return False
    return (record.get("status") == "completed" and not record.get("infra_invalid")
            and record.get("fast_102") is True and not usage_issue(sr)
            and source.get("task_id") == job["task_id"] and source.get("contract_id") == FINAL_AUDIT_CONTRACT
            and job["stage"] == job["rep"] == 1 and job["arm"] in (ARMS[1], "WIKI_PLUS_EVO_V25")
            and record.get("executed_wave") == job["wave"]
            and bool(receipt.get("evo_bank_sha256"))
            and record.get("executed_evo_bank_sha256") == receipt.get("evo_bank_sha256"))


def exposure(record, cards, static_ids, snapshot):
    receipt = record.get("route_receipt") or {}
    selected = set(receipt.get("selected_from_evo") or [])
    loaded = set(loaded_ids(record.get("experience_usage") or {}))
    visible = set(snapshot["cards"]) - static_ids if "cards" in snapshot else None
    return {
        "visible": sorted(visible) if visible is not None else None,
        "selected": sorted(selected),
        "loaded": sorted(loaded & (visible if visible is not None else set(cards))),
        "unknown_origin": sorted((loaded | selected) - static_ids - set(cards)),
    }


def classify(record, usage_status, excluded):
    tid = record["task_id"]
    audit = record.get("audit") or {}
    sr = audit.get("starmind_result") or {}
    uf = audit.get("universal_final_stripped") or {}
    if tid in KB250_EXCLUDED_TASKS or uf.get("benchmark_excluded"):
        return "degenerate"
    if tid in excluded or "a30_24gb_hw_oom" in str(record.get("error_note", "")):
        return "hardware_oom"
    if usage_issue({**sr, "usage_status": usage_status}):
        return "receipt_unresolved"
    if record.get("infra_invalid") or uf.get("valid") is False:
        return "infra_invalid"
    if record.get("status") != "completed" or sr.get("status") != "completed":
        return "incomplete"
    if sr.get("promotions", 0) and not uf:
        return "missing_final_audit"
    if record.get("fast_102"):
        sp = uf.get("speedup_eager")
        if not (sr.get("promotions", 0) > 0 and uf.get("strict_correct") is True
                and uf.get("all_pass") is True and uf.get("adv_6dist_passed") is True
                and type(sp) in (float, int) and math.isfinite(sp) and sp > 1.02
                and uf.get("task_id") == tid and audit.get("hg_v32_static_pass") is True
                and audit.get("hg_v33_pre_lint_pass") is True):
            return "conflicting_success"
        if uf.get("contract_id") == FINAL_AUDIT_CONTRACT:
            replay = uf.get("replay") or {}
            if not (uf.get("execution_verified") and (uf.get("canonical_triton_launches") or 0) > 0
                    and replay.get("passed") and (replay.get("triton_launches") or 0) > 0
                    and (uf.get("adv_cases_executed") or 0) > 0
                    and uf.get("adv_cases_executed") == uf.get("adv_cases_passed")):
                return "conflicting_success"
    return "eligible"


def _cohort(rec, cutover):
    uf = (rec.get("audit") or {}).get("universal_final_stripped") or {}
    if rec["id"] in cutover.get("active_jobs_at_cutover", []):
        return "transition"
    if rec.get("protocol_version") == "v2.6_kb100_1214" and not cutover.get("activated_at"):
        if uf and uf.get("contract_id") != FINAL_AUDIT_CONTRACT:
            return "old_audit_after_cutover"
        return "current"
    if not cutover.get("activated_at") or not rec.get("finished_at"):
        return "unknown"
    when = datetime.fromisoformat(rec["finished_at"].replace("Z", "+00:00"))
    activated = datetime.fromisoformat(cutover["activated_at"].replace("Z", "+00:00"))
    # No-promotion runs have no final audit and still belong in their time cohort.
    if when < activated:
        return "earlier"
    if uf and uf.get("contract_id") != FINAL_AUDIT_CONTRACT:
        return "old_audit_after_cutover"
    return "current" if rec.get("protocol_version") in ("v2.5_hardened", "v2.6_kb100_1214") else "unknown"


def pairs(rows, *, primary, arms=ARMS, confirmed_only=False, allow_cross_stage=False):
    groups = defaultdict(dict)
    for r in rows:
        stage_ok = (r["rep"] == 1) if allow_cross_stage else (r["stage"] == r["rep"] == 1)
        if stage_ok and r["arm"] in arms:
            groups[r["task_id"]][r["arm"]] = r
    counts = Counter()
    tasks = {}
    for tid, arm_map in sorted(groups.items()):
        if not all(a in arm_map for a in arms):
            continue
        w, e = (arm_map[a] for a in arms)
        if any(r["classification"] != "eligible" or r["flags"] for r in (w, e)):
            continue
        if confirmed_only and any(r.get("usage") != "confirmed" for r in (w, e)):
            continue
        if primary and any(r["cohort"] != "current" for r in (w, e)):
            continue
        if any(w.get(k) != e.get(k) for k in ("wave", "seed", "token_budget", "episodes", "gate_profile")):
            continue
        outcome = {(True, True): "both", (True, False): "static_only",
                   (False, True): "evo_only", (False, False): "neither"}[w["fast"], e["fast"]]
        counts[outcome] += 1
        tasks[tid] = outcome
    n = len(tasks)
    return {"n": n, "both": counts["both"], "neither": counts["neither"],
            "static_only": counts["static_only"], "evo_only": counts["evo_only"],
            "delta_pp": round(100 * (counts["evo_only"] - counts["static_only"]) / n, 3) if n else None,
            "tasks": tasks}


def build_report(root, activation):
    m = _read(root / "kb250_campaign_manifest.json")
    state = _optional(root / "kb250_supervisor_state.json")
    excluded = _optional(root / "a30_24gb_v0_oom_exclusions.json").get("excluded_tasks", {})
    human = Path(m["human_bank"])
    static_sha = _sha(human)
    static_ids = set(_read(human)["cards"])
    banks = {}
    alerts = []
    if activation.get("human_bank_sha256", static_sha) != static_sha:
        alerts.append("human_bank_changed")
    for f in sorted((root / "banks").glob("evo_bank_wave_*.json")):
        wave = int(f.stem.rsplit("_", 1)[-1])
        cards = _read(f)["cards"]
        bank_sha = _sha(f)
        banks[wave] = bank_sha, cards
        recorded = (m.get("wave_commits", {}).get(str(wave - 1)) or {}).get("next_bank_sha256")
        original = activation.get("banks_at_cutover", {}).get(f.name)
        if (recorded and recorded != bank_sha) or (original and original != bank_sha):
            alerts.append(f"bank_sha_changed:wave_{wave}")
        for cid, card in cards.items():
            sources = set(card.get("v2_meta", {}).get("source_tasks", []))
            if sources.intersection(KB250_EXCLUDED_TASKS):
                alerts.append(f"degenerate_bank_source:wave_{wave}:{cid}")
    pending = []
    for path in sorted((root / "banks").glob("pending_wave_*/*.json")):
        wave = int(path.parent.name.rsplit("_", 1)[-1])
        if wave + 1 in banks:
            continue
        job = m["jobs"].get(path.stem + "__WIKI_PLUS_EVO", {})
        uf = (job.get("audit") or {}).get("universal_final_stripped") or {}
        if not job and path.stem + "__WIKI_PLUS_EVO" in m.get("in_progress", {}):
            continue
        if not (job and job.get("wave") == wave and classify(job, None, excluded) == "eligible"
                and job.get("fast_102") is True and uf.get("canonical_triton_launches", 0) > 0):
            alerts.append(f"unverified_pending:{path.stem}")
        pending.append({"wave": wave, "task_id": path.stem, "contract": uf.get("contract_id")})
    rows = []
    for jid, rec in m["jobs"].items():
        tid = rec["task_id"]
        audit = rec.get("audit") or {}
        sr = audit.get("starmind_result") or {}
        uf = audit.get("universal_final_stripped") or {}
        rr = rec.get("route_receipt") or {}
        traj = rec.get("promotion_trajectory") or {}
        eps = traj.get("episode_breakdown") or []
        usage = sr.get("usage_status")
        if rec.get("run_dir") and not usage and not rec.get("infra_invalid"):
            usage = _optional(Path(rec["run_dir"]) / tid / "result.json").get("usage_status")
        cls = classify(rec, usage, excluded)
        flags = []
        ex = None
        if cls == "eligible":
            if jid != rec.get("id") or rec.get("executed_wave", rec["wave"]) != rec["wave"]:
                flags.append("job_or_wave_mismatch")
            if rec["arm"] in ARMS and rr.get("human_bank_sha256") != static_sha:
                flags.append("human_bank_mismatch")
            if rec["arm"] == ARMS[1]:
                expected, cards = banks.get(rec["wave"], (None, {}))
                if not expected or expected != rr.get("evo_bank_sha256"):
                    flags.append("evo_bank_mismatch")
                snap = _optional(root / "routed_snapshots" / (rec["batch_name"] + "_v23_snapshot.json"))
                ex = exposure(rec, cards, static_ids, snap)
                if ex["visible"] is None:
                    flags.append("missing_snapshot")
                elif not set(ex["visible"]) <= set(cards) or not set(ex["selected"]) <= set(ex["visible"]):
                    flags.append("exposure_mismatch")
                if ex["unknown_origin"]:
                    flags.append("unknown_origin")
                if any(tid in cards[cid].get("v2_meta", {}).get("source_tasks", [])
                       for cid in ex["visible"] or [] if cid in cards):
                    flags.append("source_leak")
            if rec["arm"] == ARMS[0] and (rr.get("evo_bank_sha256") or rr.get("selected_from_evo")
                                          or set(loaded_ids(rec.get("experience_usage") or {})) - static_ids):
                flags.append("static_received_evo")
        cohort = _cohort(rec, activation)
        if cohort == "old_audit_after_cutover":
            flags.append(cohort)
        row = {k: rec.get(k) for k in ("task_id", "arm", "wave", "stage", "rep", "seed",
                "token_budget", "episodes", "gate_profile", "protocol_version")}
        row.update(id=jid, cohort=cohort, classification=cls, flags=flags, exposure=ex,
                   fast=rec.get("fast_102") is True, contract=uf.get("contract_id"),
                   usage=usage, confirmed_tokens=audit.get("starmind_tokens"),
                   loaded_count=len(loaded_ids(rec.get("experience_usage") or {})),
                   stop=sr.get("stop_reason"), promotions=sr.get("promotions"),
                   invalid_handoffs=sum(ep.get("status") == "invalid_handoff" for ep in eps),
                   episode_count=len(eps), recovered=rec.get("recovered_fast_102"),
                   candidate_sha256=audit.get("final_candidate_sha256"),
                   bank_sha256=rr.get("evo_bank_sha256"))
        rows.append(row)
        if flags or cls in ("receipt_unresolved", "incomplete", "conflicting_success", "missing_final_audit"):
            alerts.append(f"{jid}:{cls}:{','.join(flags)}")
    expected_plan = activation.get("plan_sha256")
    if expected_plan and expected_plan != m.get("plan_sha256"):
        alerts.append("plan_integrity_failure")
    active = list(m.get("in_progress", {}))
    active_status = {}
    for jid in active:
        ip_info = (m.get("in_progress") or {}).get(jid) or {}
        bname = ip_info.get("batch_name") or (root.name + "_" + jid)
        base = root.parent.parent / "runs/baseline1" / bname / jid.split("__")[0]
        budget = _optional(base / "budget.json")
        active_status[jid] = {k: budget.get(k) for k in ("total", "limit", "usage_retries", "retry_exhausted")}
        if budget.get("retry_exhausted"):
            alerts.append(f"active_retry_exhausted:{jid}")
    if set(active).intersection(m["jobs"]):
        alerts.append("active_terminal_overlap")
    if m.get("cost_fuse_triggered"):
        alerts.append("budget_fuse")
    if state.get("status") == "completed" and len(rows) < m["total_planned_jobs"]:
        alerts.append("incomplete_campaign")
    blocked = any(a.startswith(("human_bank_changed", "plan_integrity_failure", "bank_sha_changed:",
                                "degenerate_bank_source:", "active_terminal_overlap")) for a in alerts)
    primary = None if blocked else pairs(rows, primary=True)
    primary_confirmed = None if blocked else pairs(rows, primary=True, confirmed_only=True)
    v25_anchor = None if blocked else pairs(rows, primary=True, arms=("WIKI_PLUS_EVO_V25", "WIKI_PLUS_EVO"))
    off_vs_evo = None if blocked else pairs(rows, primary=True, arms=("EXP_OFF", "WIKI_PLUS_EVO"), allow_cross_stage=True)
    off_vs_static = None if blocked else pairs(rows, primary=True, arms=("EXP_OFF", "WIKI_STATIC"), allow_cross_stage=True)
    return {"captured_at": datetime.now(timezone.utc).isoformat(), "manifest_at": m.get("updated_at_utc"),
            "planned": m["total_planned_jobs"], "records": len(rows), "active": active,
            "active_status": active_status, "pending": pending, "primary_blocked": blocked,
            "plan_sha256": m.get("plan_sha256"), "spend_estimate": state.get("spend", {}).get("estimated_usd"),
            "cost_fuse": m.get("cost_fuse_usd"), "classes": dict(Counter(r["classification"] for r in rows)),
            "usage": dict(Counter(r["usage"] or "unavailable" for r in rows)),
            "eligibility_warnings": alerts, "primary_after_cutover": primary,
            "primary_confirmed_only": primary_confirmed,
            "v25_anchor_vs_v26": v25_anchor,
            "exp_off_vs_v26": off_vs_evo,
            "exp_off_vs_static": off_vs_static,
            "exploratory_mixed_versions": pairs(rows, primary=False), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--until", help="Optional ISO timestamp with timezone for a bounded independent check")
    args = parser.parse_args()
    if args.output_dir:
        dest = args.output_dir.resolve()
        if dest == args.campaign.resolve() or args.campaign.resolve() in dest.parents:
            parser.error("Use a separate output directory")
        dest.mkdir(parents=True, exist_ok=True)
    until = datetime.fromisoformat(args.until) if args.until else None
    if until and (not until.tzinfo or not args.output_dir):
        parser.error("--until requires a timezone and a separate --output-dir")
    previous = None
    while True:
        try:
            report = build_report(args.campaign, _read(args.activation))
            brief = {k: v for k, v in report.items() if k != "rows"}
            if args.output_dir:
                tmp = dest / f".report.{os.getpid()}.tmp"
                tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
                tmp.replace(dest / "report.json")
            if previous != (report["records"], report["eligibility_warnings"]):
                print(json.dumps(brief, ensure_ascii=False), flush=True)
                previous = report["records"], report["eligibility_warnings"]
            if not report["active"] and report["records"] >= report["planned"]:
                break
        except (OSError, ValueError, KeyError) as exc:
            if not until:
                raise
            print(f"{datetime.now(timezone.utc).isoformat()} check failed: {exc}", file=sys.stderr, flush=True)
        if not until or datetime.now(timezone.utc) >= until:
            break
        time.sleep(min(180, max(0, (until - datetime.now(timezone.utc)).total_seconds())))


if __name__ == "__main__":
    main()
