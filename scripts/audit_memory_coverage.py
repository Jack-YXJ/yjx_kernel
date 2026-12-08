import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from memory import Snapshot
from memory.store import source_closure


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root):
    import tiktoken
    encoding = tiktoken.get_encoding("o200k_base")
    stores, tasks, errors = [], [], []
    for state_path in sorted((root / "runs/stores/matrix-v1").glob("*/state.json")):
        state = read(state_path)
        snapshot = Snapshot.load(state_path.parent / state["active_snapshot_path"])
        if snapshot.snapshot_id != state["active_snapshot_id"]:
            errors.append(str(state_path) + ": snapshot mismatch")
        records = snapshot.records()
        stores.append({"store": state_path.parent.name, "frozen": state["frozen"],
                       "snapshot_id": snapshot.snapshot_id,
                       "outcomes": dict(collections.Counter(row["outcome"] for row in records)),
                       "records": len(records)})
    for manifest_path in sorted((root / "runs/integration").glob("*/manifest.json")):
        metadata = read(manifest_path)["metadata"]
        if not metadata["run_id"].startswith("matrix-v1-") or metadata["condition"] == "C0":
            continue
        directory = manifest_path.parent
        receipt_path = directory / "paired-receipt.json"
        if not receipt_path.exists():
            tasks.append({"run_id": metadata["run_id"], "status": "receipt_not_yet_present"})
            continue
        receipt = read(receipt_path)
        prepared = receipt["injection_audit"]
        snapshot = Snapshot.load(Path(receipt["snapshot_path"]))
        closure = source_closure(snapshot.records())
        forbidden = {metadata["task_id"]}
        if "-held-" in metadata["run_id"]:
            forbidden.update(("L1_P24", "L1_P49"))
        for selected in prepared["prepared_records"]:
            sources, complete = closure[(selected["record_id"], selected["version"])]
            if not complete or forbidden.intersection(sources):
                errors.append(metadata["run_id"] + ": source closure leakage or incomplete")
        count = len(encoding.encode(prepared["injection_text"]))
        if count != prepared["token_count"] or snapshot.snapshot_id != receipt["snapshot_id"]:
            errors.append(metadata["run_id"] + ": token or snapshot mismatch")
        events = [json.loads(line) for line in (directory / "retrieval.jsonl").read_text().splitlines()]
        injected = [event for event in events if event.get("event") == "injected"]
        for event in injected:
            if event["actual_text"] != prepared["injection_text"] or event["actual_token_count"] != count:
                errors.append(metadata["run_id"] + ": injection differs from preparation")
        row = {"run_id": metadata["run_id"], "condition": metadata["condition"],
               "snapshot_id": snapshot.snapshot_id, "pool_id": prepared["pool_id"],
               "eligible_cards": len(prepared["eligible"]), "selected_cards": prepared["selected_card_count"],
               "local_tokens": count, "actual_injection_events": len(injected),
               "selected_outcomes": dict(collections.Counter(card["outcome"] for card in prepared["original_records"])),
               "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
               "receipt": str(receipt_path)}
        if metadata["condition"] == "C3":
            result = read(manifest_path)
            command = result["command"]
            prior_path = Path(command[command.index("--paired-c2-receipt") + 1])
            prior = read(prior_path)["injection_audit"]
            for key in ("pool_id", "snapshot_id", "token_count", "selected_card_count", "protocol_id", "tokenizer_id"):
                if prior[key] != prepared[key]:
                    errors.append(metadata["run_id"] + ": paired mismatch " + key)
            row["same_cards_as_c2"] = prior["prepared_records"] == prepared["prepared_records"]
        tasks.append(row)
    return {"scope": "Mechanical audit of observed receipts and frozen stores; no provider-tokenizer equivalence claim",
            "independent_review": False, "errors": errors, "stores": stores, "tasks": tasks,
            "nonempty_injections": sum(row.get("local_tokens", 0) > 0 for row in tasks),
            "failure_card_injections": sum(row.get("selected_outcomes", {}).get("failure", 0) > 0 for row in tasks)}


if __name__ == "__main__":
    report = audit(ROOT)
    output = ROOT / "results/memory-coverage-audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"tasks": len(report["tasks"]), "errors": report["errors"],
                      "stores": report["stores"], "failure_card_injections": report["failure_card_injections"]}))
    raise SystemExit(1 if report["errors"] else 0)
