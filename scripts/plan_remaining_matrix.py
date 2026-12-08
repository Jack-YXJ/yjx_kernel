import argparse
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def identity(run_id, task, condition, order):
    return hashlib.sha256(json.dumps([run_id, task, condition, order]).encode()).hexdigest()[:24]


def plan(root, deadline):
    entries = []
    for task in ("L1_P49", "L1_P24"):
        for condition, capacity in (("C1", 3), ("C2", 3), ("C3", 3), ("C2", 1), ("C2", 6)):
            for order_label in ("A", "B", "C"):
                order = "Order_" + order_label
                run_id = f"matrix-v1-{order_label}-{condition}-{task}-held-k{capacity}"
                directory = root / "runs/integration" / identity(run_id, task, condition, order)
                row = {"run_id": run_id, "task_id": task, "condition": condition, "top_k": capacity,
                       "order": order, "directory": str(directory), "state": "unattempted"}
                if directory.exists():
                    result_path = directory / "result.json"
                    if result_path.exists():
                        result = json.loads(result_path.read_text())
                        row["state"] = result["status"]
                    else:
                        row["state"] = "existing_directory_requires_reconciliation"
                    row["dispatchable"] = False
                    entries.append(row)
                    continue
                arguments = ["--task", task, "--run-id", run_id, "--device", "UNASSIGNED",
                             "--condition", condition, "--order", order, "--episodes", "3",
                             "--store-dir", str(root / "runs/stores/matrix-v1" / (order + "_" + ("C1" if condition == "C1" else "C2"))),
                             "--freeze-store", "--top-k", str(capacity)]
                row["dispatchable"] = True
                if condition == "C3":
                    paired_id = f"matrix-v1-{order_label}-C2-{task}-held-k3"
                    paired_root = root / "runs/integration" / identity(paired_id, task, "C2", order)
                    receipt = paired_root / "paired-receipt.json"
                    result_path = paired_root / "result.json"
                    ready = False
                    if receipt.is_file() and result_path.is_file():
                        result = json.loads(result_path.read_text())
                        ready = result["status"] == "completed" and result["budget"]["unknown"] is False
                    row["dispatchable"] = ready
                    row["paired_receipt"] = str(receipt)
                    arguments += ["--paired-c2-receipt", str(receipt)]
                row["job_template"] = {"job_id": "remaining-" + run_id,
                                       "module": "integration.direct_campaign", "arguments": arguments,
                                       "deadline": deadline}
                entries.append(row)
    return {"scope": "Planning only. No process launched. Recheck absence, frozen receipts, GPU and sole bridge before dispatch.",
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "planned_heldout_and_ablation": 30,
            "completed": sum(row["state"] == "completed" for row in entries),
            "dispatchable_unattempted": sum(row["dispatchable"] for row in entries), "tasks": entries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--deadline", default="2026-11-08T15:00:00+08:00")
    args = parser.parse_args()
    deadline = datetime.datetime.fromisoformat(args.deadline)
    if deadline.utcoffset() is None:
        raise ValueError("Timezone-aware deadline required")
    report = plan(args.root, args.deadline)
    output = args.root / "results/remaining-matrix-plan.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("completed", "dispatchable_unattempted")}))
