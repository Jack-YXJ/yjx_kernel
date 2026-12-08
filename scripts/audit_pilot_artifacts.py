import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
IDENTIFIERS = ["931d14292a2460827b188a0c", "77c0fd335236df57b386f88d",
               "84e77005486b21bb2e788966", "d002deb7f28b365de527b145"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    results = []
    for identifier in IDENTIFIERS:
        root = ROOT / "runs/integration" / identifier
        result = json.loads((root / "result.json").read_text())
        row = {"task_id": result["task_id"], "result_sha256": digest(root / "result.json"),
               "run_directory": str(root), "status": result["status"], "checks": []}
        selected = result.get("selected")
        if selected:
            evidence_path = Path(selected["evaluation"]["harness_evidence"])
            raw = json.loads(evidence_path.read_text())
            assert digest(evidence_path) == selected["evaluation"]["harness_evidence_sha256"]
            assert digest(Path(selected["source"])) == raw["candidate_sha256"] == selected["sha256"]
            assert raw["correctness_passed"] == raw["correctness_total"] == 18
            assert raw["fresh_process_verified"] is True
            assert raw["workers"]["candidate_0"]["launcher_pid"] != raw["workers"]["candidate_1"]["launcher_pid"]
            for worker in raw["workers"].values():
                samples = worker["timing"]["samples_ms"]
                assert len(samples) == 100
                assert statistics.median(samples) == worker["timing"]["median_ms"]
            row.update(checks=["evidence_hash", "candidate_source_hash", "18_cases", "distinct_processes", "100_sample_medians"],
                       gpu_uuid=raw["gpu_binding"]["uuid"], latency_ms=raw["latency_ms"], speedup=raw["speedup"],
                       evidence=str(evidence_path), profile_artifacts=[])
            profile = selected.get("profile", {}).get("result", {})
            base = Path(profile["profile_evidence"])
            for relative, expected in profile["artifacts"].items():
                path = base / relative
                actual = digest(path)
                assert actual == expected
                row["profile_artifacts"].append({"path": str(path), "sha256": actual, "size": path.stat().st_size})
        else:
            row["failure"] = result["attempts"][0]
        results.append(row)
    report = {"status": "passed_mechanical_checks", "independent_review": False,
              "scope": "Main-agent deterministic recomputation, no experimental rerun or safety proof", "tasks": results}
    output = ROOT / "reviews/direct-pilot01-mechanical-audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "path": str(output), "tasks": len(results)}))


if __name__ == "__main__":
    main()
