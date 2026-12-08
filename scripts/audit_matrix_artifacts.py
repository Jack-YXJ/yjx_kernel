import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_selected(directory, result):
    selected = result["selected"]
    evaluation = selected["evaluation"]
    evidence_path = Path(evaluation["harness_evidence"])
    require(evidence_path.resolve().is_relative_to(directory.resolve()), "Evidence outside task")
    require(digest(evidence_path) == evaluation["harness_evidence_sha256"], "Evidence hash mismatch")
    raw = read(evidence_path)
    evidence_dir = Path(raw["evidence_directory"])
    require(evidence_dir.resolve().is_relative_to(directory.resolve()), "Worker evidence outside task")
    require(digest(Path(selected["source"])) == raw["candidate_sha256"] == selected["sha256"], "Source mismatch")
    contract = read(evidence_dir / "contract.json")
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(hashlib.sha256(canonical).hexdigest() == raw["contract_sha256"], "Contract mismatch")
    require(raw["correctness_passed"] == raw["correctness_total"] == 18, "Incomplete correctness record")
    require(all(raw.get(key) is True for key in ("valid", "correct", "eligible_for_success", "fresh_process_verified")), "Candidate not eligible")
    require(raw["workers"]["candidate_0"]["launcher_pid"] != raw["workers"]["candidate_1"]["launcher_pid"], "Process identity repeated")
    for name, worker in raw["workers"].items():
        samples = worker["timing"]["samples_ms"]
        require(len(samples) == contract["measure"] == 100, "Wrong sample count")
        require(all(math.isfinite(value) and value > 0 for value in samples), "Invalid timing")
        require(statistics.median(samples) == worker["timing"]["median_ms"], "Median mismatch")
        for case in worker["cases"]:
            require(digest(evidence_dir / name / (case["id"] + ".pt")) == case["output_sha256"], "Output artifact changed")
        if name.startswith("candidate"):
            require(digest(evidence_dir / name / "full.trace.json") == worker["full_trace_sha256"], "Trace changed")
            for item in worker["audit"]:
                require(digest(evidence_dir / name / (item["case"] + ".trace.json")) == item["trace_sha256"], "Case trace changed")
    measured = raw["workers"]["candidate_1"]["timing"]["median_ms"]
    require(raw["latency_ms"]["candidate"] == measured, "Wrong primary candidate latency")
    for baseline in ("eager", "compile"):
        expected = raw["workers"][baseline]["timing"]["median_ms"] / measured
        require(math.isclose(raw["speedup"][baseline], expected, rel_tol=1e-12), "Speed ratio mismatch")
    return {"evidence": str(evidence_path), "evidence_sha256": digest(evidence_path),
            "correctness_cases": 18, "timing_samples": 100, "speedup": raw["speedup"]}


def main():
    rows, errors = [], []
    for manifest in sorted((ROOT / "runs/integration").glob("*/manifest.json")):
        metadata = read(manifest)["metadata"]
        if not metadata["run_id"].startswith("matrix-v1-"):
            continue
        result_path = manifest.parent / "result.json"
        if not result_path.exists():
            continue
        result = read(result_path)
        if result["status"] != "completed":
            continue
        row = {"run_id": metadata["run_id"], "result_sha256": digest(result_path)}
        try:
            budget = read(manifest.parent / "budget.json")
            require(not budget["unknown"] and not budget["inflight"] and not budget["overshoot"], "Unsettled/exceeded budget")
            require(sum(item["usage"]["total_tokens"] for item in budget["receipts"]) == budget["total"], "Usage sum mismatch")
            if result.get("selected"):
                row.update(check_selected(manifest.parent, result), status="verified_recorded_artifacts")
            else:
                row.update(status="no_selected_candidate", attempts=len(result.get("attempts", [])))
        except (KeyError, ValueError, OSError, TypeError) as error:
            row.update(status="audit_error", error=str(error))
            errors.append(row)
        rows.append(row)
    report = {"scope": "Mechanical artifact/hash/timing/usage audit; not independent review or numerical rerun",
              "independent_review": False, "tasks": rows, "errors": errors}
    output = ROOT / "reviews/matrix-artifact-audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"audited_completed": len(rows), "errors": errors, "output": str(output)}))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
