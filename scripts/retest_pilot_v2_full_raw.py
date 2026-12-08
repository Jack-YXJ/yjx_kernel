"""Retest the 12 pilot-v2 large-output (Norm/Scan) selected candidates under full_raw_v1 (no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.contract import canonical_hash, sha256  # noqa: E402
from harness.evaluate import evaluate  # noqa: E402
from harness.task_registry import build_contract, get_task_definition, reference_path  # noqa: E402


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/pilot_v2_20261112/full_raw_retest_v2")
    args = parser.parse_args()

    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    current_harness = {p.name: sha256(p) for p in sorted((ROOT / "harness").glob("*.py"))}
    kb_base = ROOT / "vendor/KernelBench/KernelBench"
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = []
    for lane in ("baseline", "A"):
        state = json.loads((ROOT / "runs/matrix/pilot-v2" / lane / "state.json").read_text(encoding="utf-8"))
        for job in state["jobs"]:
            res_path = Path(job["result"])
            res = json.loads(res_path.read_text(encoding="utf-8"))
            tid = res["task_id"]
            fam = get_task_definition(tid)["family"]
            if fam not in ("Norm", "Scan"):
                continue
            sel = res["selected"]
            rev_file = Path(sel["evidence"]) / "static-review.json"
            review_data = json.loads(rev_file.read_text(encoding="utf-8")) if rev_file.is_file() else None
            targets.append({
                "run_id": job["run_id"],
                "task_id": tid,
                "family": fam,
                "candidate_path": Path(sel["source"]),
                "candidate_sha256": sel["sha256"],
                "review": review_data,
            })

    rows = []
    for item in targets:
        run_id = item["run_id"]
        tid = item["task_id"]
        contract = build_contract(tid, "final")
        contract_sha = canonical_hash(contract)
        out_json = out_dir / f"{run_id}.json"
        if out_json.is_file():
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            matches_current = (
                existing.get("harness_sha256") == current_harness
                and existing.get("contract_sha256") == contract_sha
                and existing.get("candidate_sha256") == item["candidate_sha256"]
                and existing.get("all_pass") is True
                and existing.get("valid") is True
            )
            if matches_current:
                rows.append({
                    "run_id": run_id,
                    "task_id": tid,
                    "family": item["family"],
                    "candidate_sha256": item["candidate_sha256"],
                    "all_pass": existing.get("all_pass"),
                    "valid": existing.get("valid"),
                    "speedup": existing.get("speedup"),
                    "output_modes": sorted({c.get("output_mode") for w in (existing.get("workers") or {}).values() for c in w.get("cases", [])}),
                    "raw_leftover": len(list(out_json.with_name(out_json.stem + ".evidence").rglob("*.raw"))),
                    "resumed": True,
                })
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
                continue
            raise RuntimeError(f"Existing retest {out_json} mismatches current harness/contract/candidate or failed; use a fresh --out-dir")
        cpath = out_dir / f"{run_id}.contract.json"
        cpath.write_text(json.dumps(contract, indent=2), encoding="utf-8")
        t0 = time.monotonic()
        res = evaluate(
            reference=reference_path(tid, kb_base),
            candidate=item["candidate_path"],
            output=out_json,
            device=args.device,
            seed=42,
            config=cpath,
            review=item["review"],
            metadata={
                "git_commit": revision,
                "model": "retest-only-no-llm",
                "model_parameters": {},
                "condition": "full-raw-retest",
            },
        )
        dt = round(time.monotonic() - t0, 2)
        modes = sorted({c.get("output_mode") for w in (res.get("workers") or {}).values() for c in w.get("cases", [])})
        raw_leftover = len(list(out_json.with_name(out_json.stem + ".evidence").rglob("*.raw")))
        rows.append({
            "run_id": run_id,
            "task_id": tid,
            "family": item["family"],
            "candidate_sha256": item["candidate_sha256"],
            "all_pass": res.get("all_pass"),
            "valid": res.get("valid"),
            "correctness_passed": res.get("correctness_passed"),
            "speedup": res.get("speedup"),
            "latency_ms": res.get("latency_ms"),
            "output_modes": modes,
            "raw_leftover": raw_leftover,
            "wall_s": dt,
            "failure": res.get("failure"),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    summary = {
        "scope": "Full elementwise (full_raw_v1) GPU retest of the 12 pilot-v2 Norm/Scan selected candidates",
        "total": len(rows),
        "passed": sum(1 for r in rows if r.get("all_pass") is True and r.get("valid") is True),
        "raw_leftover_total": sum(r.get("raw_leftover", 0) for r in rows),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if summary["passed"] == summary["total"] == 12 and summary["raw_leftover_total"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
