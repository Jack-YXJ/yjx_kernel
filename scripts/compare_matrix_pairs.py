import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs(root):
    runs = {}
    for manifest_path in sorted((root / "runs/integration").glob("*/manifest.json")):
        metadata = read(manifest_path)["metadata"]
        if not metadata["run_id"].startswith("matrix-v1-") or not metadata["run_id"].endswith("-k3"):
            continue
        result_path = manifest_path.parent / "result.json"
        if not result_path.is_file():
            continue
        result = read(result_path)
        if result["status"] != "completed" or result["budget"]["unknown"] or not result.get("selected"):
            continue
        selection = result["selected"]
        path = Path(selection["evaluation"]["harness_evidence"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != selection["evaluation"]["harness_evidence_sha256"]:
            raise ValueError("Harness evidence changed")
        raw = read(path)
        if not all(raw.get(key) is True for key in ("valid", "correct", "eligible_for_success", "fresh_process_verified")):
            continue
        receipt_path = manifest_path.parent / "paired-receipt.json"
        receipt = read(receipt_path)["injection_audit"] if receipt_path.exists() else None
        key = (metadata["condition"], metadata["order"], metadata["task_id"])
        if key in runs:
            raise ValueError("Ambiguous duplicate experimental identity")
        runs[key] = {"metadata": metadata, "raw": raw, "result": result, "receipt": receipt}
    return runs


def compare(root):
    runs = load_runs(root)
    rows = []
    for task in ("L1_P25", "L1_P47", "L1_P48", "L1_P23", "L1_P49", "L1_P24"):
        for order in ("Order_A", "Order_B", "Order_C"):
            for left_condition, right_condition in (("C1", "C0"), ("C2", "C0"), ("C3", "C2")):
                left = runs.get((left_condition, order, task))
                right = runs.get((right_condition, "baseline" if right_condition == "C0" else order, task))
                row = {"task": task, "order": order, "phase": "heldout" if task in ("L1_P49", "L1_P24") else "training",
                       "comparison": left_condition + "/" + right_condition,
                       "available": left is not None and right is not None,
                       "interpretation": "Descriptive ratio only; C0 is shared, not an independent replicate."}
                if left is not None and right is not None:
                    for key in ("contract_sha256", "reference_sha256"):
                        if left["raw"][key] != right["raw"][key]:
                            raise ValueError("Incompatible paired task contract")
                    row.update(relative_speedup_eager=left["raw"]["speedup"]["eager"] / right["raw"]["speedup"]["eager"],
                               relative_speedup_compile=left["raw"]["speedup"]["compile"] / right["raw"]["speedup"]["compile"],
                               left_tokens=left["result"]["budget"]["total"], right_tokens=right["result"]["budget"]["total"],
                               left_run=left["metadata"]["run_id"], right_run=right["metadata"]["run_id"])
                    receipt = left["receipt"]
                    row["left_injected_cards"] = receipt["selected_card_count"] if receipt else 0
                    row["left_failure_cards"] = sum(card["outcome"] == "failure" for card in receipt["original_records"]) if receipt else 0
                    if left_condition == "C3":
                        paired = right["receipt"]
                        for key in ("pool_id", "snapshot_id", "token_count", "selected_card_count"):
                            if receipt[key] != paired[key]:
                                raise ValueError("C3/C2 pairing mismatch")
                        row["same_memory_text"] = receipt["injection_text"] == paired["injection_text"]
                        row["same_cards"] = receipt["prepared_records"] == paired["prepared_records"]
                        if row["same_memory_text"]:
                            row["interpretation"] = "Identical memory fragment: cannot identify relevance-retrieval benefit from this pair."
                    elif row["left_injected_cards"] == 0:
                        row["interpretation"] = "No memory injected: difference cannot be attributed to cross-task experience."
                rows.append(row)
    output = root / "results/condition-pairs.json"
    output.write_text(json.dumps({"scope": "Task-paired descriptive checks, no significance claim", "pairs": rows}, indent=2), encoding="utf-8")
    columns = sorted({key for row in rows for key in row})
    with (root / "results/condition-pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"planned_pair_rows": len(rows), "available_pair_rows": sum(row["available"] for row in rows),
                      "identical_memory_pairs": sum(row.get("same_memory_text", False) for row in rows)}))


if __name__ == "__main__":
    compare(ROOT)
