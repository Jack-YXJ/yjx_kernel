"""CPU-only executable protocol demo. All records and tokens are explicit test fixtures."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

from . import (FixedLengthProtocol, FrozenError, MemoryStore, TokenCounter, TokenizerBinding,
               make_record, prepare_pool, preflight_fixed_pool, retrieve)
from .schema import canonical, digest


def _pin(path, value):
    text = canonical(value) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as output:
            output.write(text)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != text:
            raise FrozenError(f"Demo registration changed: {path}")


def main():
    root = Path(__file__).resolve().parent
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(root.glob("*.py"))}
    source_id = digest(canonical(sources))
    output_base = root / "fixed_demo_artifacts"
    output = output_base / source_id[:16]
    output.mkdir(parents=True, exist_ok=True)
    seed, cap = 17, 2  # Registered before selection, never changed to obtain a match.
    protocol = FixedLengthProtocol(target_tokens=4096, content_token_budget=3000, max_field_chars=96)
    counter = TokenCounter("test-only/utf8-byte-symbols-v1", lambda text: len(text.encode("utf-8")))
    binding = TokenizerBinding(kind="test", tokenizer_revision="byte-symbols-v1",
                               tokenizer_source="memory/fixed_demo.py; one UTF-8 byte per test symbol")
    protocol.save(output / "protocol.json")
    _pin(output / "registration.json", {
        "kind": "CPU protocol demo, not an experiment", "seed": seed, "max_cards": cap,
        "token_budget": 4096, "protocol_id": protocol.protocol_id,
        "tokenizer_id": counter.tokenizer_id, "tokenizer_binding": binding.to_dict(),
    })
    store = MemoryStore()
    for ident, family, lesson in (
        ("demo-a", "reduction", "Synthetic short lesson; not a measured result."),
        ("demo-b", "reduction", "合成的长说明🙂；仅演示截断和计数。" * 80),
        ("demo-c", "matmul", "Synthetic unrelated-family note. " * 12),
    ):
        store.add(make_record(ident, source_task_ids=[f"demo-source/{ident}"], lineage=[],
                              family=family, outcome="failure", prerequisites=[],
                              failure={"reason": "Synthetic fixture, no kernel was run", "lesson": lesson},
                              provenance={"producer": "memory.fixed_demo: synthetic CPU-only fixture"}))
    snapshot = store.freeze()
    snapshot.save(output / "snapshot.json")
    pool = prepare_pool(snapshot, current_task_id="demo-heldout", family="reduction")
    preflight = preflight_fixed_pool(pool, protocol=protocol, counter=counter, max_cards=cap)
    _pin(output / "preflight.json", preflight)
    if not preflight["all_headers_fit"]:
        raise RuntimeError("Registered demo budget cannot cover all eligible protected headers")
    options = dict(mode="fixed", protocol=protocol, counter=counter, tokenizer_binding=binding,
                   max_cards=cap, token_budget=4096, audit_path=output / "audit.jsonl")
    c2 = retrieve(pool, "C2", **options)
    c3 = retrieve(pool, "C3", seed=seed, reference=c2, **options)
    _pin(output / "receipts.json", {"C2": c2.audit, "C3": c3.audit})
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root.parent,
                         text=True, capture_output=True, check=False)
    summary = {
        "kind": "CPU-only protocol verification; no model request or GPU measurement",
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.orig_argv[1:]], "cwd": str(Path.cwd()),
        "python": platform.python_version(), "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "model": None, "model_parameters": None, "gpu": None, "paid_llm_calls": 0,
        "protocol_id": protocol.protocol_id, "pool_id": pool.pool_id, "snapshot_id": snapshot.snapshot_id,
        "seed": seed, "tokenizer_id": counter.tokenizer_id, "tokenizer_binding": binding.to_dict(),
        "provider_input_token_equality_verified": False,
        "paired_counts_equal": c2.token_count == c3.token_count == protocol.target_tokens,
        "conditions": {
            name: {"selected_ids": [r["record_id"] for r in result.audit["prepared_records"]],
                   "whole_block_tokens": result.token_count,
                   "empty_padding_tokens": result.audit["padding"]["empty_padding_token_count"],
                   "padding_token_delta": result.audit["padding"]["token_delta"],
                   "padding_standalone_tokens": result.audit["padding"]["standalone_token_count"],
                   "padding_fraction": result.audit["padding"]["fraction_of_target"],
                   "truncated_fields": sum(item["truncated"] for item in result.audit["field_transformations"])}
            for name, result in (("C2", c2), ("C3", c3))
        },
        "source_sha256": sources, "source_id": source_id,
        "actual_model_injections": 0, "artifact_directory": str(output),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_base / "latest.json").write_text(canonical({"source_id": source_id,
                                                      "summary_path": str(output / "summary.json")}) + "\n",
                                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0 if summary["paired_counts_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
