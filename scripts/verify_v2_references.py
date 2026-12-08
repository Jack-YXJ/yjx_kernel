"""Verify v2 task contracts via harness.evaluate.evaluate_reference on an idle GPU (no LLM calls)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.evaluate import evaluate_reference  # noqa: E402
from harness.task_registry import build_contract, get_task_definition, reference_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--eval-tier", choices=("inner", "final"), default="final")
    args = parser.parse_args()

    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    metadata = {
        "git_commit": revision,
        "model": "manual-reference-verify",
        "model_parameters": {},
        "condition": "reference-anchor",
    }
    kb_base = ROOT / "vendor/KernelBench/KernelBench"
    rows = []
    with tempfile.TemporaryDirectory(prefix="v2-ref-verify-") as tmp:
        tmp_dir = Path(tmp)
        for tid in args.tasks:
            defn = get_task_definition(tid)
            ref = reference_path(tid, kb_base)
            contract = build_contract(tid, args.eval_tier)
            cpath = tmp_dir / f"{tid}-contract.json"
            cpath.write_text(json.dumps(contract, indent=2), encoding="utf-8")
            out = tmp_dir / f"{tid}-ref.json"
            t0 = time.monotonic()
            res = evaluate_reference(
                reference=ref,
                output=out,
                device=args.device,
                seed=42,
                config=cpath,
                metadata=metadata,
            )
            dt = round(time.monotonic() - t0, 2)
            rows.append({
                "task_id": tid,
                "family": defn["family"],
                "shape": defn["original_shape"],
                "reference_valid": res.get("reference_valid"),
                "status": res.get("status"),
                "latency_ms": res.get("latency_ms"),
                "wall_s": dt,
                "failure": res.get("failure"),
            })
            ev_dir = out.with_name(out.stem + ".evidence")
            if ev_dir.exists():
                shutil.rmtree(ev_dir, ignore_errors=True)
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    all_ok = all(r["reference_valid"] is True for r in rows)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
