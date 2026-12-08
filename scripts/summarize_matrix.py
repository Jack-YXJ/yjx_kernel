import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def summarize(source):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run_id"].startswith("matrix-v1-")]
    groups = collections.defaultdict(list)
    if len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate run identities must be reconciled before aggregation")
    for row in rows:
        if row["task_id"] in ("L1_P49", "L1_P24"):
            phase = "heldout"
        else:
            phase = "training"
        capacity = int(row["run_id"].rsplit("-k", 1)[1])
        if capacity != 3:
            phase = "capacity_ablation"
        groups[(phase, row["condition"], capacity)].append(row)
    summaries = []
    expected = [("training", condition, 3, 4 if condition == "C0" else 12)
                for condition in ("C0", "C1", "C2", "C3")]
    expected += [("heldout", condition, 3, 2 if condition == "C0" else 6)
                 for condition in ("C0", "C1", "C2", "C3")]
    expected += [("capacity_ablation", "C2", capacity, 6) for capacity in (1, 6)]
    for phase, condition, capacity, planned in expected:
        entries = groups[(phase, condition, capacity)]
        finished = [row for row in entries if row["state"] == "completed"]
        accepted = [row for row in finished if row["selected_candidate_verified"] == "True"]
        complete = len(finished) == planned and len(entries) == planned
        evidence_complete = complete and len(accepted) == len(finished)
        known_usage = all(row["usage_unknown"] == "False" and row["tokens"] for row in entries)
        measured = {}
        for baseline in ("eager", "compile"):
            speeds = [float(row["speedup_" + baseline]) for row in accepted]
            if any(not math.isfinite(speed) or speed <= 0 for speed in speeds):
                raise ValueError("Invalid measured speedup")
            successes = sum(speed > 1 for speed in speeds)
            measured[baseline] = {
                "observed_faster_candidates": successes,
                "observed_correct_candidate_geomean": math.exp(sum(map(math.log, speeds)) / len(speeds)) if speeds else None,
                "full_planned_success_rate": successes / planned if evidence_complete else None,
                "tokens_per_success": sum(int(row["tokens"]) for row in entries) / successes
                    if evidence_complete and known_usage and successes else None,
            }
        summaries.append({"phase": phase, "condition": condition, "top_k": capacity,
                          "planned_tasks": planned, "observed_terminal_rows": len(entries),
                          "completed_tasks": len(finished), "verified_correct_candidates": len(accepted),
                          "interrupted_tasks": len(entries) - len(finished),
                          "not_terminal_or_not_started": max(0, planned - len(entries)),
                          "complete": complete, "all_selected_candidates_verified": evidence_complete,
                          "all_observed_usage_known": known_usage if entries else None,
                          "known_token_subtotal": sum(int(row["tokens"] or 0) for row in entries),
                          "usd_cost": None, "metrics": measured})
    return {"scope": "Descriptive partial matrix; no causal claim or significance test",
            "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "planned_total": sum(row[3] for row in expected),
            "completed_total": sum(row["state"] == "completed" for row in rows),
            "warnings": ["C0 reused across orders is not independent replication.",
                         "Small/adapted task set; P49 has development exposure.",
                         "Correct-only geomeans omit unsuccessful candidates and are explicitly conditional.",
                         "Infrastructure/transport interruptions are missing evidence, never speedup=1 or free.",
                         "Unknown subscription USD remains null; known tokens are only a subtotal."],
            "groups": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/experiments.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/matrix-summary.json")
    args = parser.parse_args()
    result = summarize(args.input)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"planned": result["planned_total"], "completed": result["completed_total"],
                      "output": str(args.output)}))
