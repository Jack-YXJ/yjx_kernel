"""Project failure=1.0 geometric mean; KernelBench fast_p uses all tasks."""
from __future__ import annotations

import math


def aggregate(results, *, baseline="eager", thresholds=(0.0, 1.0, 1.5, 2.0), totals=None):
    """Each row is one attempted task. Never filter failed tasks before calling.

    totals: calls, input_tokens, output_tokens, cost_usd, wall_seconds.
    Unknown totals and all zero-success denominators remain None (undefined).
    """
    if baseline not in ("eager", "compile"):
        raise ValueError("baseline must be eager or compile")
    if any(r.get("kind") == "reference-anchor" for r in results):
        raise ValueError("Reference anchors are not custom candidate outcomes")
    identities = {r.get("contract_sha256") for r in results}
    if len(identities) > 1 or (results and (None in identities or "" in identities)):
        raise ValueError("Cannot mix contracts or aggregate results with missing contract identity")
    ratios, valid, missing = [], [], []
    for row in results:
        if (row.get("status") not in ("passed", "candidate_failed")
                or row.get("reference_valid") is not True):
            missing.append(row.get("task_id"))
            continue
        ratio = row.get("speedup", {}).get(baseline)
        ok = (row.get("valid") is True and type(ratio) in (int, float)
              and math.isfinite(ratio) and ratio > 0)
        if row.get("valid") is True and not ok:
            missing.append(row.get("task_id"))
            continue
        ratios.append(float(ratio) if ok else 1.0)
        valid.append(ok)
    n = len(ratios)
    successes = sum(ok and s > 1 for ok, s in zip(valid, ratios))
    per_success = {}
    for key in ("calls", "input_tokens", "output_tokens", "cost_usd", "wall_seconds"):
        total = (totals or {}).get(key)
        if total is not None and (type(total) not in (int, float) or not math.isfinite(total) or total < 0):
            raise ValueError(f"Invalid total: {key}")
        per_success[key] = total / successes if successes and total is not None and not missing else None
    if any(not math.isfinite(p) or p < 0 for p in thresholds):
        raise ValueError("fast_p thresholds must be finite and nonnegative")
    return {"tasks": len(results), "measured_tasks": n, "missing_tasks": len(missing), "complete": not missing,
            "successes": successes, "success_rate": successes / n if n and not missing else None,
            "correctness_gated_geomean": math.exp(sum(map(math.log, ratios)) / n) if n and not missing else None,
            "fast_p": {str(p): None if missing or not n else sum(ok and s > p for ok, s in zip(valid, ratios)) / n
                       for p in thresholds},
            "per_success": per_success, "baseline": baseline}
