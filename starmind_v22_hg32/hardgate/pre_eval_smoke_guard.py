#!/usr/bin/env python3
"""Pre-Eval Lightweight Smoke Guard (Experience v2.3 + HardGate v3.3).

Runs in <2s before full GPU benchmarking to catch:
  1) HardGate v3.2/v3.3 static rejections (INT8/IMMA, python `int.to()`, sm_80 cache+evict conflict, SyntaxError)
  2) Optional 2-case tiny OOD / non-contiguous forward smoke via `strict_universal_final_eval.py --mode ood-smoke`
Returns concise, actionable line-numbered diagnostics for immediate single-turn self-healing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hard_gate_v33 as hg33


def run_pre_eval_guard(
    candidate_path: Path,
    *,
    reference_path: Path | None = None,
    task_id: str = "UNKNOWN",
    run_ood_smoke: bool = False,
    python_bin: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    if not candidate_path.is_file():
        return {"passed": False, "stage": "missing_file", "findings": [{"line": 1, "code": "missing_file", "detail": str(candidate_path)}]}

    lint_findings = hg33.hard_gate_v33_pre_eval_lint(candidate_path.read_bytes())
    if lint_findings:
        summary = "; ".join(f"L{f['line']} {f['code']}: {f['detail']}" for f in lint_findings[:5])
        return {
            "passed": False,
            "stage": "static_lint_v33",
            "findings": lint_findings,
            "diagnostic": f"Pre-eval static lint rejected candidate before GPU eval: {summary}",
        }

    if not run_ood_smoke or reference_path is None:
        return {"passed": True, "stage": "static_lint_v33", "findings": []}

    eval_script = HERE / "strict_universal_final_eval.py"
    py = python_bin or sys.executable
    cmd = [
        py, str(eval_script),
        "--reference", str(reference_path),
        "--candidate", str(candidate_path),
        "--task-id", task_id,
        "--mode", "ood-smoke",
        "--strip-template",
    ]
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        out_txt = (proc.stdout or "").strip()
        try:
            payload = json.loads(out_txt[out_txt.find("{") :]) if "{" in out_txt else {}
        except Exception:
            payload = {}
        if proc.returncode == 0 and payload.get("all_pass"):
            return {"passed": True, "stage": "ood_smoke", "findings": [], "ood_cases": payload.get("cases", [])}
        fail = payload.get("failure") or {"type": "OODSmokeError", "reason": ((proc.stderr or "") + out_txt)[-400:]}
        return {
            "passed": False,
            "stage": "ood_smoke",
            "findings": [{"line": 1, "code": fail.get("type", "OODSmokeError"), "detail": fail.get("reason", "")}],
            "diagnostic": f"Pre-eval OOD smoke failed before GPU timing: {fail.get('type')}: {fail.get('reason')}",
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "stage": "ood_smoke_timeout",
            "findings": [{"line": 1, "code": "ood_smoke_timeout", "detail": f"Timed out after {timeout}s"}],
            "diagnostic": f"Pre-eval OOD smoke timed out after {timeout}s.",
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--task-id", default="UNKNOWN")
    ap.add_argument("--ood-smoke", action="store_true")
    args = ap.parse_args()
    res = run_pre_eval_guard(
        args.candidate,
        reference_path=args.reference,
        task_id=args.task_id,
        run_ood_smoke=args.ood_smoke,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
