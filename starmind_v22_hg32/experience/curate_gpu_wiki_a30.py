#!/usr/bin/env python3
"""Curate & adapt the 851-record ATREX gpu-wiki into a clean, Ampere A30 Pure-FP32 Triton
human experience bank (`human_wiki_a30_triton_v1.json`) for Experience v2.3.

Two-stage pipeline with full checkpoint/resume and zero-tolerance post-filtering:
  Stage 1 (0-token deterministic pre-filter):
    Drops strictly non-transferable AMD CDNA/RDNA, FlyDSL, CuteDSL, Gluon-only,
    Blackwell-only tcgen05/FP4/TMEM, and low-precision quantization records while
    preserving generic + transferable NVIDIA/Triton GPU optimization wisdom.
  Stage 2 (OpenAI strong-model batch curation via `codex exec --output-schema`):
    Audits, deduplicates, and rewrites each kept candidate into a concise,
    hardware-parametric, pure-FP32 Triton card tagged with `level_scope` (L1/L2/L3),
    `op_families`, and `card_layer` (`algorithmic_invariant` vs `microarch_schedule`).
  Stage 3 (0-token HardGate anti-contamination check):
    Enforces zero INT8/FP8/FP4/TF32/ATen-fallback leakage into the final bank.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

# HardGate-aligned anti-contamination patterns
FORBIDDEN_LOW_PREC_RE = re.compile(
    r"\b(?:int8|uint8|qint8|quint8|fp8|fp4|nvfp4|mxfp4|mxfp8|e4m3|e5m2|imma|dp4a|two[-_ ]?limb|tcgen05|wgmma)\b"
    r"|tl\.int8|torch\.int8|tl\.uint8|torch\.uint8|allow_tf32\s*=\s*True",
    re.IGNORECASE,
)
FORBIDDEN_FALLBACK_RE = re.compile(
    r"(?:torch\.(?:argmax|argmin|mean|sum|max|min|matmul|mm|bmm)|F\.(?:linear|softmax|gelu)|@triton\.autotune)\s*\(",
)

# Pre-filter patterns for strictly non-Ampere-Triton records
NON_TRANSFERABLE_VENDOR = {"amd", "huawei", "intel"}
NON_TRANSFERABLE_DSL = {"gluon", "cutedsl", "flydsl"}
HW_LOCKED_TITLE_RE = re.compile(
    r"\b(?:tcgen05|tmem|nvfp4|mxfp4|mxfp8|fp4|fp8|sm100|sm120|b200|gb200|blackwell[- ]?only|"
    r"wgmma|clc|pdl|gdc|cdna3|cdna4|mi300|mi308|mi325|mi350|gfx942|gfx950|rdna4|flydsl|cutedsl|gluon|2sm[- ]?cooperative|"
    r"cta[- ]?cluster|cluster_dims|tma[- ]?descriptor|make_tensor_descriptor)\b",
    re.IGNORECASE,
)
TRANSFERABLE_CONCEPT_RE = re.compile(
    r"\b(?:triton|split[-_ ]?k|coalesc|shared memory|smem|bank conflict|register|occupancy|"
    r"warp|reduction|softmax|layernorm|rmsnorm|gemm|matmul|conv|pool|attention|flash|"
    r"swizzl|l2|cache|evict|mask|stride|int64|num_stages|num_warps|pipeline|prefetch|"
    r"epilogue|fus(?:e|ion)|vectoriz|memory[- ]?bound|compute[- ]?bound|roofline|nan|exp2|welford|atomic)\b",
    re.IGNORECASE,
)

ALLOWED_OP_FAMILIES = [
    "reduction",
    "row_reduction",
    "softmax",
    "normalization",
    "elementwise",
    "pooling",
    "matmul_fusion",
    "gemm_epilogue",
    "conv_fusion",
    "attention",
    "memory_layout",
    "general_triton",
]

BATCH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "source_wiki_id",
                    "keep",
                    "drop_reason",
                    "card_id",
                    "title",
                    "summary",
                    "body",
                    "preconditions",
                    "stop_conditions",
                    "role",
                    "card_layer",
                    "level_scope",
                    "op_families",
                    "arch_scope",
                    "priority",
                ],
                "properties": {
                    "source_wiki_id": {"type": "string"},
                    "keep": {"type": "boolean"},
                    "drop_reason": {"type": "string"},
                    "card_id": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "body": {"type": "string"},
                    "preconditions": {"type": "array", "items": {"type": "string"}},
                    "stop_conditions": {"type": "array", "items": {"type": "string"}},
                    "role": {"type": "string", "enum": ["technique", "anti_strategy", "symptom"]},
                    "card_layer": {"type": "string", "enum": ["algorithmic_invariant", "microarch_schedule"]},
                    "level_scope": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["L1", "L2", "L3"]},
                    },
                    "op_families": {
                        "type": "array",
                        "items": {"type": "string", "enum": ALLOWED_OP_FAMILIES},
                    },
                    "arch_scope": {
                        "type": "string",
                        "enum": ["nvidia/generic", "nvidia/ampere/a30"],
                    },
                    "priority": {"type": "integer", "minimum": 1, "maximum": 10},
                },
            },
        }
    },
}


def extract_record_text(rec: dict[str, Any]) -> str:
    payload = rec.get("payload") or {}
    parts: list[str] = [str(rec.get("id") or ""), str(rec.get("type") or "")]
    for k in ("goal", "title", "summary", "lesson", "established_fact", "root_cause", "verdict", "content", "body", "guidance", "description"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(f"{k}: {v.strip()}")
        elif isinstance(v, (dict, list)):
            parts.append(f"{k}: {json.dumps(v, ensure_ascii=False)[:600]}")
    prob = payload.get("problem")
    if isinstance(prob, dict):
        parts.append(f"problem: {json.dumps(prob, ensure_ascii=False)[:400]}")
    elif isinstance(prob, str):
        parts.append(f"problem: {prob[:400]}")
    return "\n".join(parts)


def prefilter_wiki_record(rec: dict[str, Any]) -> tuple[bool, str]:
    """Deterministic 0-token pre-filter before sending candidates to OpenAI."""
    rel = str(rec.get("_relpath") or "")
    scope = ((rec.get("retrieval") or {}).get("scope") or {})
    vendor = str(scope.get("vendor") or "").lower()
    arch = str(scope.get("arch") or "").lower()
    dsl = str(scope.get("dsl") or "").lower()
    rec_type = str(rec.get("type") or "").lower()

    if dsl in NON_TRANSFERABLE_DSL:
        return False, f"non_triton_dsl:{dsl}"

    blob = extract_record_text(rec)
    head = f"{rec.get('id','')} {rel}"

    # Hard reject AMD/non-NVIDIA unless explicitly generic GPU concept with zero AMD hardware lock
    if vendor in NON_TRANSFERABLE_VENDOR:
        if arch != "generic":
            return False, f"non_nvidia_arch:{vendor}/{arch}"
        if re.search(r"\b(?:rocm|hip|cdna|gfx9|wavefront|mfma|mi300|mi308)\b", blob, re.I):
            return False, "amd_specific_generic_doc"

    # Drop hardware-locked Blackwell/Hopper/FP4/FP8/TMA records unless strong transferable Triton concept
    if arch in ("blackwell", "blackwell-geforce", "blackwell-ultra", "hopper", "zwm890p"):
        if dsl not in ("triton", "any"):
            return False, f"nextgen_non_triton:{arch}/{dsl}"
        if HW_LOCKED_TITLE_RE.search(head) and not TRANSFERABLE_CONCEPT_RE.search(head):
            return False, f"nextgen_hw_locked:{arch}"

    # Drop pure quantization/FP4/FP8/INT8 records upfront
    if re.search(r"\b(?:nvfp4|mxfp4|mxfp8|fp4|fp8|int8|quantiz)\b", head, re.I):
        return False, "low_precision_quant_topic"

    # Drop raw low-signal docs without actionable GPU/Triton content
    if rec_type == "doc" and not TRANSFERABLE_CONCEPT_RE.search(blob):
        return False, "non_actionable_doc"

    return True, "candidate_for_llm"


def postcheck_curated_card(card: dict[str, Any]) -> tuple[bool, str]:
    """0-token HardGate anti-contamination gate for every LLM-curated card."""
    if not card.get("keep"):
        return False, str(card.get("drop_reason") or "llm_dropped")
    blob = "\n".join([
        str(card.get("card_id") or ""),
        str(card.get("title") or ""),
        str(card.get("summary") or ""),
        str(card.get("body") or ""),
        " ".join(card.get("preconditions") or []),
        " ".join(card.get("stop_conditions") or []),
    ])
    if len(str(card.get("body") or "").strip()) < 60:
        return False, "body_too_short"
    m_low = FORBIDDEN_LOW_PREC_RE.search(blob)
    if m_low:
        return False, f"forbidden_low_precision_leak:{m_low.group(0)}"
    m_fb = FORBIDDEN_FALLBACK_RE.search(blob)
    if m_fb:
        return False, f"forbidden_fallback_leak:{m_fb.group(0)}"
    if not card.get("op_families"):
        return False, "empty_op_families"
    if not card.get("level_scope"):
        return False, "empty_level_scope"
    return True, "clean_fp32_a30_triton"


def build_batch_prompt(batch: list[dict[str, Any]]) -> str:
    items = []
    for rec in batch:
        scope = ((rec.get("retrieval") or {}).get("scope") or {})
        items.append({
            "source_wiki_id": str(rec.get("id") or ""),
            "type": str(rec.get("type") or ""),
            "vendor": str(scope.get("vendor") or ""),
            "arch": str(scope.get("arch") or ""),
            "dsl": str(scope.get("dsl") or ""),
            "text": extract_record_text(rec)[:1800],
        })
    return (
        "You are an expert GPU systems & Triton compiler architect curating a high-signal, "
        "STRICT PURE-FP32 (allow_tf32=False, zero INT8/FP8/FP4) Triton experience bank for NVIDIA Ampere A30 (SM 8.0: "
        "56 SMs, 933 GB/s HBM2, 10.32 TFLOPS FP32, 24 MiB L2, 164 KiB max SMEM/block, has cp.async, NO TMA/WGMMA/tcgen05).\n\n"
        "Audit EVERY item in the JSON array below and return a JSON object matching the output schema.\n"
        "STRICT RULES:\n"
        "1. Set keep=false if the record depends on Blackwell/Hopper-only features (TMA, WGMMA, tcgen05, TMEM, CTA clusters, FP4/FP8), "
        "AMD CDNA/ROCm, Gluon/CuteDSL/FlyDSL/CUDA-C-only syntax, reduced precision (INT8/FP8/FP4/TF32), @triton.autotune, "
        "or is generic fluff without concrete Triton optimization value.\n"
        "2. Set keep=true ONLY if it provides concrete, transferable GPU/Triton optimization or pitfall-avoidance wisdom valid on Ampere A30 Pure-FP32 Triton "
        "(e.g., Split-K on SM-starved grids, coalesced loads, int64 strides/masks, online softmax NaN guards, Welford variance, "
        "L2 swizzling, epilogue fusion, register/SMEM occupancy tradeoffs, eliminating scalar `if` in pipelined loops, profiling diagnostics).\n"
        "3. When keep=true:\n"
        "   - Rewrite cleanly into concise, actionable Triton guidance (150-550 chars body).\n"
        "   - NEVER mention INT8, UINT8, FP8, FP4, TF32=True, tcgen05, wgmma, @triton.autotune, or PyTorch fallback calls (torch.sum/mean/matmul/etc.).\n"
        "   - Replace hardcoded GPU constants (like B200 SM counts or H100 sizes) with hardware-parametric expressions (SM, L2_MIB, HBM_GBPS, MAX_SMEM_KIB, AI_RIDGE).\n"
        "   - Use card_id prefixed with 'human-wiki-' (lowercase alphanumeric + hyphens, <= 64 chars).\n"
        "   - Classify card_layer='algorithmic_invariant' (cross-GPU math/memory-layout invariant) or 'microarch_schedule' (tile/pipeline/L2 schedule).\n"
        "   - Tag level_scope accurately across L1 (single op), L2 (2-4 op fusion), L3 (multi-layer subnetwork fusion).\n"
        "4. When keep=false, provide a short drop_reason and set card_id/title/summary/body to empty strings, arrays to [], role='technique', card_layer='algorithmic_invariant', arch_scope='nvidia/generic', priority=1.\n\n"
        "INPUT_RECORDS:\n" + json.dumps(items, ensure_ascii=False)
    )


def call_codex_batch(
    batch: list[dict[str, Any]],
    schema_path: Path,
    *,
    model: str,
    ignore_user_config: bool,
    reasoning_effort: str,
    timeout: int = 180,
) -> dict[str, Any]:
    codex_bin = shutil.which("codex.cmd") or shutil.which("codex")
    if not codex_bin:
        raise RuntimeError("codex CLI not found on PATH")
    prompt = build_batch_prompt(batch)
    with tempfile.TemporaryDirectory(prefix="wiki_curate_") as td:
        out_file = Path(td) / "result.json"
        cmd = [
            codex_bin, "exec",
            "--ephemeral",
            "-s", "read-only",
            "--skip-git-repo-check",
            "--output-schema", str(schema_path),
            "-o", str(out_file),
            "-m", model,
            "-c", f'model_reasoning_effort="{reasoning_effort}"',
        ]
        if ignore_user_config:
            cmd.append("--ignore-user-config")
        cmd.append("-")  # read prompt from stdin
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout,
        )
        if proc.returncode != 0 or not out_file.is_file():
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-500:]
            raise RuntimeError(f"codex exec failed (rc={proc.returncode}): {err_tail}")
        raw_txt = out_file.read_text(encoding="utf-8").strip()
        return json.loads(raw_txt)


def assemble_final_bank(
    all_raw: list[dict[str, Any]],
    prefilter_drops: dict[str, str],
    llm_decisions: dict[str, dict[str, Any]],
    out_bank_path: Path,
    out_audit_path: Path,
) -> dict[str, Any]:
    cards: dict[str, Any] = {}
    post_rejected: list[dict[str, Any]] = []
    llm_dropped: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for wid, dec in sorted(llm_decisions.items()):
        ok, reason = postcheck_curated_card(dec)
        if not ok:
            if dec.get("keep"):
                post_rejected.append({"source_wiki_id": wid, "reason": reason, "title": dec.get("title", "")})
            else:
                llm_dropped.append({"source_wiki_id": wid, "reason": reason})
            continue

        norm_title = re.sub(r"\W+", " ", str(dec.get("title") or "").lower()).strip()
        if norm_title in seen_titles:
            post_rejected.append({"source_wiki_id": wid, "reason": "duplicate_title", "title": dec.get("title", "")})
            continue
        seen_titles.add(norm_title)

        cid = re.sub(r"[^a-z0-9-]+", "-", str(dec.get("card_id") or "").lower()).strip("-")
        if not cid.startswith("human-wiki-"):
            cid = "human-wiki-" + cid
        cid = cid[:64].rstrip("-")
        if cid in cards:
            cid = f"{cid[:58]}-{len(cards)}"

        cards[cid] = {
            "id": cid,
            "version": 1,
            "title": str(dec["title"]).strip()[:140],
            "summary": str(dec["summary"]).strip()[:280],
            "preconditions": [str(x).strip() for x in (dec.get("preconditions") or []) if str(x).strip()][:3],
            "stop_conditions": [str(x).strip() for x in (dec.get("stop_conditions") or []) if str(x).strip()][:3],
            "body": str(dec["body"]).strip()[:1800],
            "v2_meta": {
                "role": dec["role"],
                "card_layer": dec["card_layer"],
                "level_scope": sorted(set(dec["level_scope"])),
                "op_families": sorted(set(dec["op_families"])),
                "arch_scope": dec["arch_scope"],
                "priority": int(dec.get("priority") or 5),
                "source_origin": "human_gpu_wiki",
                "source_wiki_id": wid,
                "source_tasks": [],
                "fp32_clean_verified": True,
            },
        }

    bank = {
        "schema": 1,
        "v2_schema": "2.3-human-gpu-wiki-fp32-clean",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S +0800"),
        "round": 0,
        "cards": cards,
        "sources": {"gpu_wiki_total_raw": len(all_raw)},
        "materials": {},
    }
    out_bank_path.parent.mkdir(parents=True, exist_ok=True)
    out_bank_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    audit = {
        "generated_at": bank["generated_at"],
        "total_raw": len(all_raw),
        "prefilter_dropped_count": len(prefilter_drops),
        "llm_evaluated_count": len(llm_decisions),
        "llm_dropped_count": len(llm_dropped),
        "postcheck_rejected_count": len(post_rejected),
        "final_clean_cards_count": len(cards),
        "prefilter_drop_summary": _count_reasons(prefilter_drops.values()),
        "postcheck_rejected": post_rejected,
        "llm_dropped_sample": llm_dropped[:40],
    }
    out_audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def _count_reasons(reasons) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in reasons:
        out[r] = out.get(r, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-json", type=Path, required=True, help="Cached list of raw gpu-wiki JSON records")
    ap.add_argument("--out-bank", type=Path, required=True)
    ap.add_argument("--out-audit", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--ignore-user-config", action="store_true")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefilter-only", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0, help="0 means all batches")
    args = ap.parse_args()

    all_raw: list[dict[str, Any]] = json.loads(args.raw_json.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = []
    prefilter_drops: dict[str, str] = {}
    for rec in all_raw:
        ok, reason = prefilter_wiki_record(rec)
        wid = str(rec.get("id") or rec.get("_relpath") or "")
        if ok:
            candidates.append(rec)
        else:
            prefilter_drops[wid] = reason

    print(
        f"[PreFilter] total={len(all_raw)} -> candidates={len(candidates)}, dropped={len(prefilter_drops)} "
        f"| reasons={_count_reasons(prefilter_drops.values())}",
        flush=True,
    )
    if args.prefilter_only:
        return 0

    llm_decisions: dict[str, dict[str, Any]] = {}
    if args.checkpoint.is_file():
        try:
            llm_decisions = json.loads(args.checkpoint.read_text(encoding="utf-8"))
            print(f"[Resume] Loaded {len(llm_decisions)} prior decisions from {args.checkpoint}", flush=True)
        except Exception as e:
            print(f"[Resume] Warning: failed to read checkpoint ({e}), starting fresh", flush=True)

    todo = [r for r in candidates if str(r.get("id") or "") not in llm_decisions]
    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    if args.max_batches > 0:
        batches = batches[: args.max_batches]

    print(f"[LLM Curate] remaining={len(todo)} records -> {len(batches)} batches (bs={args.batch_size}, workers={args.workers}, model={args.model})", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    schema_path = args.checkpoint.parent / "curate_batch_schema.json"
    schema_path.write_text(json.dumps(BATCH_OUTPUT_SCHEMA, indent=2), encoding="utf-8")

    done_batches = 0
    failed_batches = 0

    def _run_one(b_idx: int, batch: list[dict[str, Any]]):
        t0 = time.time()
        last_err = None
        for attempt in range(1, 4):
            try:
                res = call_codex_batch(
                    batch,
                    schema_path,
                    model=args.model,
                    ignore_user_config=args.ignore_user_config,
                    reasoning_effort=args.reasoning_effort,
                )
                return b_idx, res, time.time() - t0, None
            except Exception as e:
                last_err = str(e)
                time.sleep(3 * attempt)
        return b_idx, None, time.time() - t0, last_err

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_run_one, idx, b) for idx, b in enumerate(batches, start=1)]
        for fut in concurrent.futures.as_completed(futs):
            b_idx, res, dt, err = fut.result()
            if err or not res:
                failed_batches += 1
                print(f"[Batch {b_idx}/{len(batches)}] FAILED in {dt:.1f}s: {err}", flush=True)
                continue
            decs = res.get("decisions") or []
            kept_n = 0
            for d in decs:
                wid = str(d.get("source_wiki_id") or "")
                if wid:
                    llm_decisions[wid] = d
                    if d.get("keep"):
                        kept_n += 1
            done_batches += 1
            # Atomic checkpoint save
            tmp_cp = args.checkpoint.with_suffix(".tmp")
            tmp_cp.write_text(json.dumps(llm_decisions, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_cp.replace(args.checkpoint)
            print(
                f"[Batch {b_idx}/{len(batches)}] OK in {dt:.1f}s | kept={kept_n}/{len(decs)} | total_done={len(llm_decisions)}/{len(candidates)}",
                flush=True,
            )

    audit = assemble_final_bank(all_raw, prefilter_drops, llm_decisions, args.out_bank, args.out_audit)
    print(
        f"[DONE] clean_cards={audit['final_clean_cards_count']} | llm_eval={audit['llm_evaluated_count']}/{len(candidates)} "
        f"| postcheck_rejected={audit['postcheck_rejected_count']} | failed_batches={failed_batches}",
        flush=True,
    )
    return 0 if failed_batches == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
