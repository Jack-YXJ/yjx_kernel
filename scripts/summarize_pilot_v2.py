"""Summarize pilot-v2 baseline and Order_A matrix runs from authoritative remote artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.task_registry import get_task_definition  # noqa: E402


def main() -> int:
    matrix_root = ROOT / "runs/matrix/pilot-v2"
    rows = []
    for lane in ("baseline", "A"):
        state_path = matrix_root / lane / "state.json"
        if not state_path.is_file():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for job in state.get("jobs", []):
            rpath = Path(job["result"])
            res = json.loads(rpath.read_text(encoding="utf-8"))
            tdir = rpath.parent
            manifest = json.loads((tdir / "manifest.json").read_text(encoding="utf-8"))
            meta = manifest["metadata"]
            task_id = meta["task_id"]
            cond = meta["condition"]
            budget = res.get("budget") or {}
            audit = json.loads((tdir / "retrieval_audit.json").read_text(encoding="utf-8"))
            sel = res.get("selected") or {}
            ev = sel.get("evaluation") or {}
            speed = ev.get("speedup") or {}
            lat_us = ev.get("latency_us_geomean")
            eps = res.get("attempts") or []
            ep1_pass = bool(eps and (eps[0].get("evaluation") or {}).get("all_pass"))
            cards = [c.get("record_id") for c in (audit.get("prepared_records") or [])]
            pad = (audit.get("padding") or {}).get("fraction_of_target")
            rows.append({
                "run_id": job["run_id"],
                "lane": lane,
                "phase": "heldout" if "-held-" in job["run_id"] else ("baseline" if lane == "baseline" else "train"),
                "task_id": task_id,
                "family": get_task_definition(task_id)["family"],
                "condition": cond,
                "status": res.get("status"),
                "promotions": res.get("promotions", 0),
                "ep1_pass": ep1_pass,
                "all_pass": bool(ev.get("all_pass")),
                "latency_ms": round(lat_us / 1000.0, 4) if lat_us is not None else None,
                "speedup_eager": round(speed["eager"], 4) if speed.get("eager") is not None else None,
                "speedup_compile": round(speed["compile"], 4) if speed.get("compile") is not None else None,
                "total_tokens": budget.get("total"),
                "unknown_usage": budget.get("unknown"),
                "overshoot": budget.get("overshoot"),
                "injected_tokens": audit.get("token_count", 0),
                "injected_cards": cards,
                "padding_fraction": round(pad, 4) if pad is not None else None,
                "wall_seconds": round(job.get("wall_seconds", 0.0), 1),
            })
    preflight_path = matrix_root / "A/preflight_v2.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.is_file() else None
    summary = {
        "batch": "pilot-v2",
        "total_jobs": len(rows),
        "all_completed": all(r["status"] == "completed" for r in rows),
        "all_pass_count": sum(1 for r in rows if r["all_pass"]),
        "unknown_usage_jobs": sum(1 for r in rows if r["unknown_usage"]),
        "total_tokens": sum(r["total_tokens"] or 0 for r in rows),
        "preflight_v2": preflight,
        "rows": rows,
    }
    out_dir = ROOT / "results/pilot_v2_20261112"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
