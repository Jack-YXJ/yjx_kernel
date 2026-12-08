#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Extended Cross-GPU Validation on Ada L4 (9 Brand-New Clean FP32 A30 Winners:
3 Independent L2 Compute-Fusion Tasks + Pooling + KLDiv, <= 16 min Hard Wall-Clock).

Zero local A30 GPU usage; unconditional `colab stop` + `Active assignments: 0` verification on exit.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
COLAB_DIR = V3_PROBE / "audits/experience_v2_20261125/colab_cross_gpu"
COLAB_CLI = V3_PROBE / "scripts/colab_cli.sh"
KB_ROOT = V3_PROBE / "third_party/KernelBench"

MANIFEST_PATH = COLAB_DIR / "l4_extended_l2_xval_20261208_manifest.json"
STATE_PATH = COLAB_DIR / "l4_extended_l2_xval_20261208_state.json"
SUMMARY_MD = COLAB_DIR / "L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md"

sys.path.insert(0, str(V3_PROBE / "scripts"))
if str(V3_PROBE) not in sys.path:
    sys.path.insert(0, str(V3_PROBE))

import colab_pi_backend as cpb
import colab_cross_gpu_bench as cgb
import run_colab_v3_overnight_suite as cv3
import run_colab_highend_xval_20261208 as hi

# Register L2_P12 and L2_P86 in-memory (no edits to frozen files)
cgb.TASK_REL_PATHS["L2_P12"] = "KernelBench/level2/12_Gemm_Multiply_LeakyReLU.py"
cgb.TASK_REL_PATHS["L2_P86"] = "KernelBench/level2/86_Matmul_Divide_GELU.py"

EXTENDED_ENTRIES = [
    ("L2_P12_qa_fp32",   "L2_P12", 1.033951, V3_PROBE / "runs/baseline1/ds_expv22_20261129_v22_qa_l2p12_harvest/L2_P12/workspace/kernel.py"),
    ("L2_P86_qa_fp32",   "L2_P86", 1.003651, V3_PROBE / "runs/baseline1/ds_expv22_20261129_v22_qa_l2p86_harvest/L2_P86/workspace/kernel.py"),
    ("L2_P99_r2_v22_r2", "L2_P99", 1.042508, V3_PROBE / "runs/baseline1/ds_r2_closure_20261129_r2_l2p99_v22_fp32_rep2/L2_P99/workspace/kernel.py"),
    ("L2_P99_r2_v22_r1", "L2_P99", 1.012019, V3_PROBE / "runs/baseline1/ds_r2_closure_20261129_r2_l2p99_v22_fp32_rep1/L2_P99/workspace/kernel.py"),
    ("L2_P99_gpt61_off", "L2_P99", 1.021625, V3_PROBE / "runs/baseline1/ds_expv22_20261129_v22_qb_gpt61_l2p99_off/L2_P99/workspace/kernel.py"),
    ("L1_P44_r2_v21",    "L1_P44", 6.903048, V3_PROBE / "runs/baseline1/ds_r2_closure_20261129_r2_p44_v21_routed/L1_P44/workspace/kernel.py"),
    ("L1_P44_r2_v22",    "L1_P44", 6.653507, V3_PROBE / "runs/baseline1/ds_r2_closure_20261129_r2_p44_v22_rep1/L1_P44/workspace/kernel.py"),
    ("L1_P98_v22",       "L1_P98", 5.731205, V3_PROBE / "runs/baseline1/ds_expv22_20261129_v22_c4_p98_v22/L1_P98/workspace/kernel.py"),
    ("L1_P98_v21",       "L1_P98", 5.796941, V3_PROBE / "runs/baseline1/ds_expv21_24h_20261128_v21_w2_p98_v21/L1_P98/workspace/kernel.py"),
]

STOP_FLAG = False


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S +0800")


def log(msg: str) -> None:
    print(f"[L4-ExtL2 {now_str()}] {msg}", flush=True)


def on_sig(signum: int, _frame: Any) -> None:
    global STOP_FLAG
    STOP_FLAG = True
    log(f"Signal {signum} received; releasing Colab session cleanly...")


def write_summary(manifest: dict[str, Any]) -> None:
    lines = [
        "# Extended Cross-GPU Validation Summary (`A30 -> Ada L4`: 3 L2 Compute-Fusion Tasks + Pooling + KLDiv)",
        "",
        f"- Updated: `{now_str()}` | Status: `{manifest.get('status')}` | GPU: `{(manifest.get('hw') or {}).get('gpu_name','L4')}`",
        f"- Balance: `{manifest.get('balance_start_cu')} -> {manifest.get('balance_end_cu', manifest.get('balance_cur_cu'))} CU` | Spent: `{manifest.get('total_cu_spent','-')} CU` | Active End: `{manifest.get('active_assignments_end','-')}`",
        "",
        "| Entry | Task | A30 Clean Speedup | L4 Zero-Shot Pass | L4 Speedup vs Eager | L4 Ref ms | L4 Cand ms | L4 Roofline % | HG3.2 4-Dist | Delta vs A30 |",
        "|---|---|---:|:---:|---:|---:|---:|---:|:---:|---|",
    ]
    for r in manifest.get("results") or []:
        a30_sp = r.get("a30_speedup")
        l4_sp = r.get("speedup_eager")
        rm = f"{float(r['reference_ms']):.3f}" if isinstance(r.get("reference_ms"), (int, float)) else "-"
        cm = f"{float(r['candidate_ms']):.3f}" if isinstance(r.get("candidate_ms"), (int, float)) else "-"
        rl = f"{float(r['cand_roofline_pct']):.2f}%" if isinstance(r.get("cand_roofline_pct"), (int, float)) else "-"
        hg = r.get("hg32_4dist")
        hg_s = ("4/4 OK" if hg.get("all_adv_pass_1e4") else "FAIL") if isinstance(hg, dict) else "-"
        delta = f"{(float(l4_sp) - float(a30_sp)):+.4f}x" if isinstance(l4_sp, (int, float)) and isinstance(a30_sp, (int, float)) else "-"
        sp_s = f"{float(l4_sp):.4f}x" if isinstance(l4_sp, (int, float)) else "-"
        lines.append(
            f"| `{r['entry_id']}` | `{r['task_id']}` | `{a30_sp:.4f}x` | {r.get('all_pass')} | **{sp_s}** | {rm} | {cm} | {rl} | {hg_s} | {delta} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--boot-retries", type=int, default=4)
    ap.add_argument("--max-wall-minutes", type=float, default=16.0)
    ap.add_argument("--dry-check", action="store_true")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    for entry_id, tid, _sp, cand in EXTENDED_ENTRIES:
        assert (KB_ROOT / cgb.TASK_REL_PATHS[tid]).is_file(), f"Missing ref for {tid}"
        assert cand.is_file(), f"Missing cand for {entry_id}: {cand}"
    if args.dry_check:
        print(f"DRY CHECK OK: {len(EXTENDED_ENTRIES)} extended clean FP32 entries verified", flush=True)
        return 0

    u0 = cpb.colab_usage_snapshot()
    bal0 = u0.get("balance_cu")
    t0 = time.monotonic()
    hard_deadline = t0 + args.max_wall_minutes * 60.0
    gpu = args.gpu.upper()
    sess = f"ext_{gpu.lower()}_{int(time.time()) % 100000}"
    lock_path = COLAB_DIR / f"{sess}.lock"
    manifest: dict[str, Any] = {
        "suite": "l4_extended_l2_xval_20261208",
        "gpu": gpu,
        "status": "booting",
        "started_at": now_str(),
        "balance_start_cu": bal0,
        "balance_cur_cu": bal0,
        "hw": None,
        "results": [],
    }

    def _save(st: str) -> None:
        manifest["status"] = st
        u_cur = cpb.colab_usage_snapshot()
        manifest["balance_cur_cu"] = u_cur.get("balance_cu")
        hi.save_json(MANIFEST_PATH, manifest)
        hi.save_json(STATE_PATH, {
            "status": st,
            "pid": os.getpid(),
            "gpu": gpu,
            "session": sess if started else None,
            "done": f"{len(manifest['results'])}/{len(EXTENDED_ENTRIES)}",
            "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
            "remaining_min": round(max(0.0, (hard_deadline - time.monotonic()) / 60.0), 2),
            "balance_cu": u_cur.get("balance_cu"),
            "updated_at": now_str(),
        })
        write_summary(manifest)

    started = False
    try:
        _save("booting")
        for att in range(1, args.boot_retries + 1):
            if STOP_FLAG or time.monotonic() >= hard_deadline - 180.0:
                break
            log(f"Boot attempt {att}/{args.boot_retries} for {gpu} ({sess})...")
            p = hi.run_colab(
                ["new", "-s", sess, "--gpu", gpu],
                timeout=160.0,
                extra_env={"COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "5"},
            )
            if p.returncode == 0:
                started = True
                hw = hi.probe_session_hw(sess, lock_path)
                u_live = cpb.colab_usage_snapshot()
                hw["live_rates_cu_per_hr"] = u_live.get("rates_cu_per_hr")
                manifest["hw"] = hw
                log(f"BOOTED {gpu} ({sess}): {hw.get('gpu_name')} {hw.get('vram_gb')}GB SM={hw.get('sm_count')} rate={hw.get('live_rates_cu_per_hr')}")
                break
            err_tail = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()[-220:]
            log(f"Boot attempt {att} failed: {err_tail}")
            time.sleep(8.0)

        if not started:
            log(f"Failed to boot {gpu} after {args.boot_retries} attempts.")
            _save("boot_failed_503")
            return 0

        _save("running_extended_zero_shot")
        for entry_id, tid, a30_sp, cand in EXTENDED_ENTRIES:
            if STOP_FLAG or time.monotonic() >= hard_deadline - 90.0:
                log("Approaching hard deadline; stopping loop to release session cleanly.")
                break
            log(f"[{gpu}] Benchmarking {entry_id} ({tid}, A30={a30_sp:.4f}x)...")
            res = cv3.benchmark_on_session_safe(sess, lock_path, tid, cand, gpu)
            res["entry_id"] = entry_id
            res["a30_speedup"] = a30_sp
            if res.get("all_pass"):
                res["hg32_4dist"] = cv3.stress_hg32_on_session_safe(sess, lock_path, tid, cand)
            manifest["results"].append(res)
            log(f"[{gpu}] DONE {entry_id}: pass={res.get('all_pass')} sp={res.get('speedup_eager')}x rl={res.get('cand_roofline_pct')}% hg32={(res.get('hg32_4dist') or {}).get('all_adv_pass_1e4')}")
            _save("running_extended_zero_shot")
    finally:
        if started:
            log(f"Releasing Colab session {sess}...")
            hi.run_colab(["stop", "-s", sess], timeout=60.0)
            started = False
        u_end = cpb.colab_usage_snapshot()
        manifest["balance_end_cu"] = u_end.get("balance_cu")
        manifest["active_assignments_end"] = u_end.get("active_assignments")
        if bal0 is not None and u_end.get("balance_cu") is not None:
            manifest["total_cu_spent"] = round(float(bal0) - float(u_end["balance_cu"]), 4)
        manifest["finished_at"] = now_str()
        manifest["status"] = "completed" if len(manifest["results"]) == len(EXTENDED_ENTRIES) else manifest.get("status", "finished")
        hi.save_json(MANIFEST_PATH, manifest)
        hi.save_json(STATE_PATH, {
            "status": manifest["status"],
            "done": f"{len(manifest['results'])}/{len(EXTENDED_ENTRIES)}",
            "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
            "balance_end_cu": u_end.get("balance_cu"),
            "active_assignments_end": u_end.get("active_assignments"),
            "total_cu_spent": manifest.get("total_cu_spent"),
            "updated_at": now_str(),
        })
        write_summary(manifest)
        log(f"FINISHED! done={len(manifest['results'])}/{len(EXTENDED_ENTRIES)} spent={manifest.get('total_cu_spent')} CU active_end={u_end.get('active_assignments')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
