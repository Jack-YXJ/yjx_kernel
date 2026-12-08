import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def collect(root):
    tasks, evaluations, progress = [], [], []
    for manifest_path in sorted((root / "runs/integration").glob("*/manifest.json")):
        manifest = read(manifest_path)
        metadata = manifest["metadata"]
        directory = manifest_path.parent
        identity = {key: metadata.get(key) for key in ("run_id", "task_id", "condition", "order", "budget_stratum")}
        result_path = directory / "result.json"
        budget_path = directory / "budget.json"
        budget = read(budget_path) if budget_path.exists() else {}
        result = read(result_path) if result_path.exists() else {}
        completed = result.get("status") == "completed"
        progress.append({**identity, "state": result.get("status", "running_or_unresolved"),
                         "tokens": budget.get("total"), "usage_unknown": budget.get("unknown"),
                         "inflight": bool(budget.get("inflight")), "directory": str(directory)})
        for evidence_path in sorted((directory / "execution/evaluations").glob("*/harness.json")):
            evidence = read(evidence_path)
            latency = evidence.get("latency_ms") or {}
            speedup = evidence.get("speedup") or {}
            evaluations.append({**identity, "kind": evidence.get("kind"), "status": evidence.get("status"),
                                "correct": evidence.get("correct"), "eligible": evidence.get("eligible_for_success"),
                                "candidate_sha256": evidence.get("candidate_sha256"),
                                "contract_sha256": evidence.get("contract_sha256"),
                                "candidate_ms": latency.get("candidate"), "eager_ms": latency.get("eager"),
                                "compile_ms": latency.get("compile"), "speedup_eager": speedup.get("eager"),
                                "speedup_compile": speedup.get("compile"),
                                "correctness_passed": evidence.get("correctness_passed"),
                                "worker_seconds": sum(worker.get("wall_seconds", 0) for worker in evidence.get("workers", {}).values()),
                                "evidence": str(evidence_path), "evidence_sha256": digest(evidence_path)})
        for evidence_path in sorted((directory / "execution/evaluations").glob("*/static-gate.json")):
            gate = read(evidence_path)
            if gate.get("decision") != "reject" or (evidence_path.parent / "harness.json").exists():
                continue
            evaluations.append({**identity, "kind": "candidate_static_only", "status": gate.get("reason"),
                                "correct": None, "eligible": False, "candidate_sha256": gate.get("source_sha256"),
                                "evidence": str(evidence_path), "evidence_sha256": digest(evidence_path)})
        if result_path.exists() and result.get("status") != "running":
            selected = result.get("selected") or {}
            selected_evaluation = selected.get("evaluation") or {}
            selected_path = Path(selected_evaluation.get("harness_evidence", ""))
            selected_verified = False
            selected_raw = {}
            if selected_path.is_file():
                selected_raw = read(selected_path)
                selected_verified = (digest(selected_path) == selected_evaluation.get("harness_evidence_sha256")
                    and selected_raw.get("candidate_sha256") == selected.get("sha256")
                    and all(selected_raw.get(key) is True for key in ("valid", "correct", "eligible_for_success", "fresh_process_verified")))
            tasks.append({**identity, "state": result.get("status"),
                          "engine": metadata.get("engine", "native_atrex_pi"),
                          "native_campaign_completed": completed and not metadata.get("engine"),
                          "episodes": result.get("episodes"), "promotions": result.get("promotions"),
                          "tokens": budget.get("total"), "usage_unknown": budget.get("unknown"),
                          "api_cost_usd": None, "billing_kind": "chatgpt_subscription_unallocated",
                          "selected_candidate_verified": selected_verified,
                          "speedup_eager": selected_raw.get("speedup", {}).get("eager") if selected_verified else None,
                          "speedup_compile": selected_raw.get("speedup", {}).get("compile") if selected_verified else None,
                          "result": str(result_path), "result_sha256": digest(result_path),
                          "review_status": "pending_batch_review"})
    output = root / "results"
    output.mkdir(exist_ok=True)
    identity_fields = ["run_id", "task_id", "condition", "order", "budget_stratum"]
    write_table(output / "experiments.csv", identity_fields + ["state", "engine", "native_campaign_completed", "episodes",
                "promotions", "tokens", "usage_unknown", "api_cost_usd", "billing_kind",
                "selected_candidate_verified", "speedup_eager", "speedup_compile", "result", "result_sha256", "review_status"], tasks)
    write_table(output / "evaluation_rows.csv", identity_fields + ["kind", "status", "correct", "eligible",
                "candidate_sha256", "contract_sha256", "candidate_ms", "eager_ms", "compile_ms", "speedup_eager",
                "speedup_compile", "correctness_passed", "worker_seconds", "evidence", "evidence_sha256"], evaluations)
    summary = {"task_terminal_rows": len(tasks), "evaluation_rows": len(evaluations), "jobs": progress,
               "note": "Reference anchors are not custom successes; promotions require selected-candidate evidence audit."}
    direct = [row for row in tasks if row["engine"] == "direct-measure-revise-v1"]
    summary["direct_completed"] = sum(row["state"] == "completed" for row in direct)
    summary["direct_verified_candidates"] = sum(row["selected_candidate_verified"] for row in direct)
    summary["direct_faster_than_eager"] = sum(row["selected_candidate_verified"] and row["speedup_eager"] > 1 for row in direct)
    (output / "run_progress.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    collect(parser.parse_args().root)
