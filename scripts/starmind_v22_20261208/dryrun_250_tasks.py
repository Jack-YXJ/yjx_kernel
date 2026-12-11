#!/usr/bin/env python3
"""0-Token Pre-Flight Compatibility Dry-Run for all 250 KernelBench L1/L2/L3 tasks.

Runs `strict_universal_final_eval.py --ref-dry-run` + Experience v2.3 AST classification
across every task in level1 (100), level2 (100), and level3 (50) BEFORE spending any LLM
tokens, catching OOD-shape incompatibilities, VRAM >22 GiB outliers, and recording clean
reference Eager latencies and SM clocks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
SCRIPTS_ROOT = Path(__file__).resolve().parents[2] / "starmind_v22_hg32"
for _p in (HERE, SCRIPTS_ROOT / "experience", SCRIPTS_ROOT / "hardgate"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import experience_v2_v23 as ev23


def discover_kb250_tasks(kb_root: Path, levels: tuple[str, ...] = ("level1", "level2", "level3")) -> list[dict[str, Any]]:
    """Deterministically discover all KernelBench L1/L2/L3 tasks sorted by (level, prob_num)."""
    tasks: list[dict[str, Any]] = []
    for lvl in levels:
        lvl_dir = kb_root / lvl
        if not lvl_dir.is_dir():
            continue
        lvl_tag = "L" + lvl.replace("level", "")
        files = sorted(lvl_dir.glob("*.py"), key=lambda p: (int(m.group(1)) if (m := re.match(r"^(\d+)_", p.name)) else 9999, p.name))
        for p in files:
            m = re.match(r"^(\d+)_", p.name)
            pnum = int(m.group(1)) if m else 0
            tid = f"{lvl_tag}_P{pnum}"
            tasks.append({
                "task_id": tid,
                "level": lvl_tag,
                "prob_num": pnum,
                "filename": p.name,
                "path": p,
            })
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-root", type=Path, default=Path("/data/weiruiyang2024/starmind_hardgate_v3_probe/third_party/KernelBench/KernelBench"))
    default_eval = (HERE / "strict_universal_final_eval.py") if (HERE / "strict_universal_final_eval.py").is_file() else (SCRIPTS_ROOT / "hardgate/strict_universal_final_eval.py")
    ap.add_argument("--eval-script", type=Path, default=default_eval)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--levels", nargs="+", default=["level1", "level2", "level3"])
    ap.add_argument("--timing-trials", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--ast-only", action="store_true", help="0-GPU mode: classify AST op_families only")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tasks = discover_kb250_tasks(args.kb_root, tuple(args.levels))
    if args.limit > 0:
        tasks = tasks[: args.limit]

    records: list[dict[str, Any]] = []
    ok_cnt = 0
    for idx, t in enumerate(tasks, start=1):
        ref_src = t["path"].read_text(encoding="utf-8", errors="replace")
        ast_info = ev23.classify_task_ast(t["task_id"], ref_src)
        rec: dict[str, Any] = {
            "task_id": t["task_id"],
            "level": t["level"],
            "filename": t["filename"],
            "ref_path": str(t["path"]),
            "ast_info": ast_info,
        }
        if not args.ast_only:
            gate_profile = "l3_fusion_verified" if t["level"] == "L3" else "l12_pure_triton"
            cmd = [
                args.python_bin, str(args.eval_script),
                "--reference", str(t["path"]),
                "--candidate", str(t["path"]),
                "--task-id", t["task_id"],
                "--mode", "final",
                "--gate-profile", gate_profile,
                "--timing-trials", str(args.timing_trials),
                "--warmup", str(args.warmup),
                "--ref-dry-run",
            ]
            t0 = time.time()
            try:
                p = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
                out_s = (p.stdout or "").strip()
                payload = json.loads(out_s[out_s.find("{") :]) if "{" in out_s else {}
                rec["dryrun_ok"] = bool(p.returncode == 0 and payload.get("all_pass"))
                rec["reference_ms"] = payload.get("reference_ms")
                rec["cases_total"] = payload.get("cases_total")
                rec["gpu_clock"] = payload.get("gpu_clock")
                if not rec["dryrun_ok"]:
                    rec["error"] = (payload.get("failure") or {}).get("reason") or ((p.stderr or "")[-300:])
            except Exception as e:
                rec["dryrun_ok"] = False
                rec["error"] = str(e)
            rec["elapsed_s"] = round(time.time() - t0, 2)
            if rec["dryrun_ok"]:
                ok_cnt += 1
            print(
                f"[{idx}/{len(tasks)}] {t['task_id']} ({t['filename']}) ok={rec['dryrun_ok']} "
                f"ref_ms={rec.get('reference_ms')} fams={ast_info['op_families']}",
                flush=True,
            )
        else:
            rec["dryrun_ok"] = True
            ok_cnt += 1
        records.append(rec)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S +0800"),
        "total_tasks": len(records),
        "ok_count": ok_cnt,
        "failed_count": len(records) - ok_cnt,
        "ast_only": args.ast_only,
        "by_level": {
            lvl: {
                "total": sum(1 for r in records if r["level"] == lvl),
                "ok": sum(1 for r in records if r["level"] == lvl and r["dryrun_ok"]),
            }
            for lvl in ("L1", "L2", "L3")
        },
        "tasks": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {args.out_json} ({ok_cnt}/{len(records)} OK)", flush=True)
    return 0 if ok_cnt == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
