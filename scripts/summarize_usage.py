import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    rows, seen_receipts = [], set()
    for manifest_path in sorted((root / "runs/integration").glob("*/manifest.json")):
        metadata = read(manifest_path)["metadata"]
        if not metadata["run_id"].startswith("matrix-v1-"):
            continue
        directory = manifest_path.parent
        budget_path = directory / "budget.json"
        if not budget_path.exists():
            continue
        budget = read(budget_path)
        result = read(directory / "result.json") if (directory / "result.json").exists() else {}
        sums = collections.Counter()
        unknown = []
        for receipt in budget["receipts"]:
            usage = receipt.get("usage")
            if usage is None:
                unknown.append({"id": receipt["id"], "request_sha256": receipt["request_sha256"],
                                "failure": receipt.get("failure")})
                continue
            identifier = receipt["bridge_request_id"]
            if identifier in seen_receipts:
                raise ValueError("Receipt counted in more than one task")
            seen_receipts.add(identifier)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if type(usage[key]) is not int or usage[key] < 0:
                    raise ValueError("Invalid usage")
                sums[key] += usage[key]
            if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                raise ValueError("Receipt token sum mismatch")
            sums["cached_prompt_tokens"] += usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        if sums["total_tokens"] != budget["total"]:
            raise ValueError("Task ledger total mismatch")
        elapsed = result.get("wall_seconds")
        complete = result.get("status") == "completed" and not budget["unknown"] and not budget["inflight"]
        rows.append({"run_id": metadata["run_id"], "task_id": metadata["task_id"],
                     "condition": metadata["condition"], "order": metadata["order"],
                     "phase": "capacity_ablation" if not metadata["run_id"].endswith("-k3") else
                              "heldout" if metadata["task_id"] in ("L1_P49", "L1_P24") else "training",
                     "top_k": int(metadata["run_id"].rsplit("-k", 1)[1]),
                     "status": result.get("status", "unresolved"), "complete_usage": complete,
                     "settled_calls": len(budget["receipts"]) - len(unknown),
                     "unknown_calls": len(unknown), "inflight": bool(budget["inflight"]),
                     "known_input_tokens": sums["prompt_tokens"], "known_output_tokens": sums["completion_tokens"],
                     "known_total_tokens": sums["total_tokens"], "known_cached_input_tokens": sums["cached_prompt_tokens"],
                     "wall_seconds": elapsed, "api_usd": None,
                     "budget_sha256": hashlib.sha256(budget_path.read_bytes()).hexdigest(),
                     "budget_path": str(budget_path), "unknown_requests": unknown})
    report = {"scope": "Authoritative settled usage receipts; unresolved calls retained; USD unknown",
              "known_total_tokens": sum(row["known_total_tokens"] for row in rows),
              "settled_calls": sum(row["settled_calls"] for row in rows),
              "unknown_calls": sum(row["unknown_calls"] for row in rows),
              "inflight_tasks": sum(row["inflight"] for row in rows),
              "summed_task_wall_seconds": sum(row["wall_seconds"] or 0 for row in rows),
              "wall_note": "Sum of available task durations, NOT elapsed project time or GPU busy time.",
              "api_usd": None, "tasks": rows}
    output = root / "results/usage-summary.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        fields = [key for key in rows[0] if key != "unknown_requests"]
        with (root / "results/task-usage.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({key: report[key] for key in ("known_total_tokens", "settled_calls", "unknown_calls", "inflight_tasks")}))


if __name__ == "__main__":
    summarize(ROOT)
