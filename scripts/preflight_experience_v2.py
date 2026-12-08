"""Pre-run gate for C1/C2/C3 experience stores and fixed-length retrieval."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.experience import (  # noqa: E402
    DEFAULT_MAX_FIELD_CHARS,
    PADDING_RESERVE_TOKENS,
    get_token_counter,
    load_store,
    resolve_experience_budget,
)
from memory import FixedLengthProtocol, preflight_fixed_pool, prepare_pool, retrieve  # noqa: E402


def _card_ids(injection):
    return [item["record_id"] for item in injection.audit.get("prepared_records", [])]


def _has_substantive_fields(injection):
    cards = injection.audit.get("retained_cards") or []
    if not cards:
        return False
    for card in cards:
        fields = {entry["field"]: entry["value"] for entry in card.get("text", [])}
        has_text = any(
            isinstance(fields.get(name), str) and len(fields[name].strip()) >= 20
            for name in ("failure.lesson", "code_diff.summary", "profiling.summary", "code_diff.patch")
        )
        if not has_text:
            return False
    return True


def evaluate_preflight(
    *,
    store_dir: Path,
    c1_store_dir: Path | None = None,
    targets: list[dict],
    top_k: int = 3,
    token_budget_exp: int | str = "auto",
    order: str = "Preflight",
    min_c2_c3_diff_rate: float = 0.5,
    min_c1_c2_diff_rate: float = 0.5,
    min_non_empty_rate: float = 1.0,
    max_padding_fraction: float = 0.50,
) -> dict:
    _store, snapshot = load_store(store_dir, success_only=False, freeze=True)
    if c1_store_dir is not None:
        _c1_store, c1_snapshot = load_store(c1_store_dir, success_only=True, freeze=True)
    else:
        c1_snapshot = snapshot
    records = snapshot.records(active_only=True)
    outcome_counts = Counter(row["outcome"] for row in records)
    family_outcome_counts = Counter((row["family"], row["outcome"]) for row in records)
    counter, binding = get_token_counter()

    per_target = []
    with tempfile.TemporaryDirectory(prefix="preflight-exp-") as tmp:
        tmp_dir = Path(tmp)
        for item in targets:
            task_id = item["task_id"]
            family = item["family"]
            resolved_budget, complexity_tier = resolve_experience_budget(
                task_id, token_budget_exp, top_k=top_k, family=family,
            )
            reserve = min(PADDING_RESERVE_TOKENS, max(32, resolved_budget // 16))
            protocol = FixedLengthProtocol(
                target_tokens=resolved_budget,
                content_token_budget=max(1, resolved_budget - reserve),
                max_field_chars=DEFAULT_MAX_FIELD_CHARS,
            )
            pool = prepare_pool(snapshot, current_task_id=task_id, family=family)
            header_check = preflight_fixed_pool(pool, protocol=protocol, counter=counter, max_cards=top_k)

            c1_pool = prepare_pool(
                c1_snapshot, current_task_id=task_id, family=family,
            )
            c1_inj = retrieve(
                c1_pool, "C1", token_budget=resolved_budget,
                audit_path=tmp_dir / f"{task_id}-c1.jsonl",
                counter=counter, max_cards=top_k, mode="fixed",
                protocol=protocol, tokenizer_binding=binding,
            )
            c2_inj = retrieve(
                pool, "C2", token_budget=resolved_budget,
                audit_path=tmp_dir / f"{task_id}-c2.jsonl",
                counter=counter, max_cards=top_k, mode="fixed",
                protocol=protocol, tokenizer_binding=binding,
            )
            seed = int.from_bytes(hashlib.sha256(f"{order}:{task_id}:C3".encode()).digest()[:8], "big")
            c3_inj = retrieve(
                pool, "C3", token_budget=resolved_budget,
                audit_path=tmp_dir / f"{task_id}-c3.jsonl",
                counter=counter, max_cards=top_k, seed=seed, reference=c2_inj,
                mode="fixed", protocol=protocol, tokenizer_binding=binding,
            )
            c1_ids = _card_ids(c1_inj)
            c2_ids = _card_ids(c2_inj)
            c3_ids = _card_ids(c3_inj)
            pad_frac = c2_inj.audit["padding"]["fraction_of_target"]
            per_target.append({
                "task_id": task_id,
                "family": family,
                "complexity_tier": complexity_tier,
                "resolved_token_budget_exp": resolved_budget,
                "eligible_count": len(pool.to_dict()["eligible_records"]),
                "all_headers_fit": header_check["all_headers_fit"],
                "c1_cards": c1_ids,
                "c2_cards": c2_ids,
                "c3_cards": c3_ids,
                "c2_non_empty": len(c2_ids) > 0,
                "c2_c3_different_set": set(c2_ids) != set(c3_ids),
                "c1_c2_different_text": c1_inj.text != c2_inj.text,
                "c2_padding_fraction": round(pad_frac, 4),
                "c2_substantive": _has_substantive_fields(c2_inj),
            })

    n = max(1, len(per_target))
    non_empty_rate = sum(x["c2_non_empty"] for x in per_target) / n
    c2_c3_diff_rate = sum(x["c2_c3_different_set"] for x in per_target) / n
    c1_c2_diff_rate = sum(x["c1_c2_different_text"] for x in per_target) / n
    substantive_rate = sum(x["c2_substantive"] for x in per_target) / n
    max_pad = max((x["c2_padding_fraction"] for x in per_target if x["c2_non_empty"]), default=1.0)
    headers_ok = all(x["all_headers_fit"] for x in per_target)

    failures = []
    if outcome_counts.get("success", 0) < 1:
        failures.append("no_success_cards_in_store")
    if outcome_counts.get("failure", 0) < 1:
        failures.append("no_failure_cards_in_store")
    if not headers_ok:
        failures.append("protected_headers_exceed_content_budget")
    if non_empty_rate < min_non_empty_rate:
        failures.append(f"c2_non_empty_rate {non_empty_rate:.2f} < {min_non_empty_rate:.2f}")
    if c2_c3_diff_rate < min_c2_c3_diff_rate:
        failures.append(f"c2_c3_different_set_rate {c2_c3_diff_rate:.2f} < {min_c2_c3_diff_rate:.2f}")
    if c1_c2_diff_rate < min_c1_c2_diff_rate:
        failures.append(f"c1_c2_different_text_rate {c1_c2_diff_rate:.2f} < {min_c1_c2_diff_rate:.2f}")
    if substantive_rate < min_non_empty_rate:
        failures.append(f"c2_substantive_content_rate {substantive_rate:.2f} < {min_non_empty_rate:.2f}")
    if max_pad > max_padding_fraction:
        failures.append(f"max_padding_fraction {max_pad:.2f} > {max_padding_fraction:.2f}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "store_dir": str(Path(store_dir).resolve()),
        "snapshot_id": snapshot.snapshot_id,
        "store_counts": dict(outcome_counts),
        "family_outcome_counts": {f"{fam}:{out}": cnt for (fam, out), cnt in sorted(family_outcome_counts.items())},
        "metrics": {
            "targets": len(per_target),
            "non_empty_rate": round(non_empty_rate, 4),
            "c2_c3_different_set_rate": round(c2_c3_diff_rate, 4),
            "c1_c2_different_text_rate": round(c1_c2_diff_rate, 4),
            "substantive_rate": round(substantive_rate, 4),
            "max_padding_fraction": round(max_pad, 4),
        },
        "per_target": per_target,
    }


def main():
    parser = argparse.ArgumentParser(description="Preflight gate for experience store & C1/C2/C3 separation.")
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--c1-store-dir", type=Path, default=None)
    parser.add_argument("--targets-json", type=Path, help="JSON list of {task_id, family}; defaults to registered held-out tasks.")
    parser.add_argument("--tasks", nargs="+", help="Task IDs to evaluate preflight against (resolves family from task_registry).")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--token-budget-exp", default="auto")
    parser.add_argument("--order", default="Order_A")
    parser.add_argument("--min-c2-c3-diff-rate", type=float, default=0.5)
    parser.add_argument("--min-c1-c2-diff-rate", type=float, default=0.5)
    parser.add_argument("--min-non-empty-rate", type=float, default=1.0)
    parser.add_argument("--max-padding-fraction", type=float, default=0.50)
    args = parser.parse_args()

    if args.targets_json:
        targets = json.loads(args.targets_json.read_text(encoding="utf-8"))
    elif args.tasks:
        from harness.task_registry import get_task_definition
        targets = [
            {"task_id": tid, "family": get_task_definition(tid)["family"]}
            for tid in args.tasks
        ]
    else:
        from harness.task_registry import TASK_DEFINITIONS
        targets = [
            {"task_id": tid, "family": info["family"]}
            for tid, info in sorted(TASK_DEFINITIONS.items())
            if info.get("role") == "held_out"
        ]

    report = evaluate_preflight(
        store_dir=args.store_dir,
        c1_store_dir=args.c1_store_dir,
        targets=targets,
        top_k=args.top_k,
        token_budget_exp=args.token_budget_exp,
        order=args.order,
        min_c2_c3_diff_rate=args.min_c2_c3_diff_rate,
        min_c1_c2_diff_rate=args.min_c1_c2_diff_rate,
        min_non_empty_rate=args.min_non_empty_rate,
        max_padding_fraction=args.max_padding_fraction,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

