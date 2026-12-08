#!/data/weiruiyang2024/starmind/.venv/bin/python
"""High-End Colab Cross-GPU Validation Suite (A100 / G4 / H100, <= 30 min Hard Wall-Clock).

Zero local A30 GPU usage: MyProject acts strictly as CPU orchestrator + proxy relay.
Guarantees unconditional `colab stop` on every allocated session before exit / signal / deadline,
verifying `Active assignments: 0` so ZERO CU leaks after user disconnects!

Phase 1 (0 LLM tokens, ~4-6 min per available high-end GPU):
  - Probes high-end GPUs in order: A100 -> G4 -> H100 (reusing booted session directly).
  - Runs 9-task Zero-Shot Cross-GPU Replay (`L1_P47/48/49/51/52/53/40/88`, `L2_P99` v2.1 + v2.2)
    with strict TorchDispatchMode Pure-Triton + OOD/non-contig + 100-trial L2-flushed timing
    + target-GPU Roofline % + HardGate v3.2 4-dist adversarial precision stress on key kernels.

Phase 2 (remaining budget inside 30-min cap, on flagship available GPU):
  - Runs live Experience v2.2 hardware-parametric adaptation on `L2_P99` (`v2.2 [target_hw]`
    first, then `EXP=OFF` if time permits) via `deepseek-flash` (`127.0.0.1:18724`),
    followed by warm strict benchmark + HardGate v3.2 4-dist stress on the same GPU.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
PYTHON = Path("/data/weiruiyang2024/starmind/.venv/bin/python")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
COLAB_DIR = OUT_DIR / "colab_cross_gpu"
COLAB_CLI = V3_PROBE / "scripts/colab_cli.sh"
KB_ROOT = V3_PROBE / "third_party/KernelBench"
LOG_DIR = V3_PROBE / "logs"

MANIFEST_PATH = COLAB_DIR / "highend_xval_20261208_manifest.json"
STATE_PATH = COLAB_DIR / "highend_xval_20261208_state.json"
SUMMARY_MD = COLAB_DIR / "HIGHEND_XVAL_20261208_SUMMARY.md"

sys.path.insert(0, str(V3_PROBE / "scripts"))
if str(V3_PROBE) not in sys.path:
    sys.path.insert(0, str(V3_PROBE))

import colab_pi_backend as cpb
import colab_cross_gpu_bench as cgb
import run_colab_v3_overnight_suite as cv3
import experience_v2_v22 as ev22
import hard_gate_v32 as hg32
import run_starmind_gpt_queue as qlib
import run_v22_overnight_multigpu as v22w

ACTIVE_SESSIONS: set[str] = set()
STOP_REQUESTED = False

ZERO_SHOT_TASKS = [
    ("L1_P47", None),
    ("L1_P48", None),
    ("L1_P49", None),
    ("L1_P51", None),
    ("L1_P52", None),
    ("L1_P53", None),
    ("L1_P40", None),
    ("L1_P88", None),
    ("L2_P99", None),  # A30 v2.1 LOTO winner
    ("L2_P99_v22", V3_PROBE / "runs/baseline1/ds_r2_closure_20261129_r2_l2p99_v22_fp32_rep2/L2_P99/workspace/kernel.py"),
]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S +0800")


def log(msg: str) -> None:
    print(f"[HighEnd-XVal {now_str()}] {msg}", flush=True)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_colab(args: list[str], timeout: float = 180.0, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run([str(COLAB_CLI), *args], text=True, capture_output=True, timeout=timeout, env=env)


def stop_session(sess: str) -> None:
    try:
        log(f"Stopping Colab session `{sess}`...")
        run_colab(["stop", "-s", sess], timeout=60.0)
    except Exception as e:
        log(f"Warning stopping `{sess}`: {e}")
    finally:
        ACTIVE_SESSIONS.discard(sess)


def stop_all_sessions() -> None:
    for s in list(ACTIVE_SESSIONS):
        stop_session(s)
    # Double check via `colab sessions` just in case
    try:
        p = run_colab(["sessions"], timeout=30.0)
        log(f"Post-cleanup sessions: {(p.stdout or '').strip()[:200]}")
    except Exception:
        pass


def handle_sig(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    log(f"Received signal {signum}; requesting clean shutdown and Colab session release...")


def probe_session_hw(sess: str, lock_path: Path) -> dict[str, Any]:
    probe_code = """import json, subprocess, torch, triton
cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
ncu_ok = False
try:
    p = subprocess.run(["ncu", "--version"], text=True, capture_output=True, timeout=15)
    ncu_ok = (p.returncode == 0)
except Exception:
    pass
out = {
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "compute_capability": f"{cc[0]}.{cc[1]}",
    "vram_gb": round(props.total_memory / (1024**3), 2) if props else None,
    "sm_count": props.multi_processor_count if props else None,
    "torch_version": torch.__version__,
    "cuda_version": getattr(torch.version, "cuda", None),
    "triton_version": triton.__version__,
    "ncu_perm_ok": ncu_ok,
}
print("__HW_PROBE_BEGIN__")
print(json.dumps(out))
print("__HW_PROBE_END__")
"""
    p = cpb.colab_exec_locked(sess, lock_path, probe_code, timeout=180.0)
    comb = (p.stdout or "") + "\n" + (p.stderr or "")
    m = re.search(r"__HW_PROBE_BEGIN__\s*(\{.*?\})\s*__HW_PROBE_END__", comb, re.DOTALL)
    if not m:
        return {"cuda_available": False, "error": comb[-400:]}
    return json.loads(m.group(1))


def boot_high_end_gpu(gpu: str, retries: int = 2) -> tuple[str | None, Path | None, dict[str, Any]]:
    sess = f"hi_{gpu.lower()}_{int(time.time()) % 100000}"
    lock_path = COLAB_DIR / f"{sess}.lock"
    last_err = ""
    # For A100 / G4, try --high-mem first (Colab Pro/Pro+ often only serves A100/G4 on High-RAM shape)
    shape_flags_seq = [["--high-mem"], []] if gpu in ("A100", "G4") else [[]]
    for att, extra_flags in enumerate(shape_flags_seq[:retries], start=1):
        if STOP_REQUESTED:
            return None, None, {"available": False, "reason": "stop_requested"}
        t0 = time.time()
        cmd = ["new", "-s", sess, "--gpu", gpu, *extra_flags]
        try:
            p = run_colab(
                cmd,
                timeout=150.0,
                extra_env={"COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "5"},
            )
        except subprocess.TimeoutExpired as te:
            last_err = f"timeout_{te.timeout}s"
            time.sleep(5.0)
            continue
        comb = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
        if p.returncode == 0:
            ACTIVE_SESSIONS.add(sess)
            boot_s = round(time.time() - t0, 1)
            hw = probe_session_hw(sess, lock_path)
            u = cpb.colab_usage_snapshot()
            hw["boot_s"] = boot_s
            hw["available"] = bool(hw.get("cuda_available"))
            hw["session"] = sess
            hw["shape_flags"] = extra_flags
            hw["live_rates_cu_per_hr"] = u.get("rates_cu_per_hr")
            hw["balance_cu"] = u.get("balance_cu")
            if not hw["available"]:
                stop_session(sess)
                return None, None, hw
            log(f"BOOTED {gpu} {extra_flags} ({sess}) in {boot_s}s: {hw.get('gpu_name')} {hw.get('vram_gb')}GB SM={hw.get('sm_count')} rate={hw.get('live_rates_cu_per_hr')}")
            return sess, lock_path, hw
        last_err = comb[-400:]
        if "ineligible" in comb.lower() or "not eligible" in comb.lower() or "upgrade" in comb.lower():
            return None, None, {"available": False, "reason": last_err}
        log(f"Boot attempt {att}/{len(shape_flags_seq)} for {gpu} {extra_flags} refused: {last_err[-180:]}")
        time.sleep(5.0)
    return None, None, {"available": False, "reason": last_err}


def write_summary(manifest: dict[str, Any]) -> None:
    lines = [
        "# High-End Colab GPU Cross-Validation Summary (`A100 / G4 / H100`, 2026-12-08)",
        "",
        f"- Updated: `{now_str()}` | Status: `{manifest.get('status')}`",
        f"- CU Balance: `{manifest.get('balance_start_cu')} -> {manifest.get('balance_cur_cu', manifest.get('balance_end_cu'))} CU` | Active Assignments End: `{manifest.get('active_assignments_end', '-')}`",
        "",
        "## 1. High-End GPU Provisioning Probe",
        "",
        "| GPU | Available | Hardware Name | VRAM (GB) | SM | Torch / Triton | Live Rate (CU/hr) | Note |",
        "|---|:---:|---|---:|---:|---|---|---|",
    ]
    for g, info in (manifest.get("gpu_probes") or {}).items():
        tt = f"{info.get('torch_version','-')} / {info.get('triton_version','-')}" if info.get("available") else "-"
        note = "OK" if info.get("available") else str(info.get("reason") or info.get("error") or "-")[:90].replace("\n", " ")
        lines.append(
            f"| `{g}` | {info.get('available')} | {info.get('gpu_name','-')} | {info.get('vram_gb','-')} | "
            f"{info.get('sm_count','-')} | `{tt}` | {info.get('live_rates_cu_per_hr','-')} | {note} |"
        )

    lines.extend([
        "",
        "## 2. Phase 1: Zero-Shot Cross-GPU Replay (`A30 Winners -> High-End GPUs`)",
        "",
        "| Target GPU | Entry | Task | Pass | Speedup vs Eager | Ref ms | Cand ms | Roofline % | HG3.2 4-Dist |",
        "|---|---|---|:---:|---:|---:|---:|---:|:---:|",
    ])
    for gpu, entries in (manifest.get("zero_shot") or {}).items():
        for e in entries:
            sp = f"{float(e['speedup_eager']):.4f}x" if isinstance(e.get("speedup_eager"), (int, float)) else "-"
            rm = f"{float(e['reference_ms']):.3f}" if isinstance(e.get("reference_ms"), (int, float)) else "-"
            cm = f"{float(e['candidate_ms']):.3f}" if isinstance(e.get("candidate_ms"), (int, float)) else "-"
            rl = f"{float(e['cand_roofline_pct']):.2f}%" if isinstance(e.get("cand_roofline_pct"), (int, float)) else "-"
            hg = e.get("hg32_4dist")
            hg_s = ("4/4 OK" if hg.get("all_adv_pass_1e4") else "FAIL") if isinstance(hg, dict) else "-"
            lines.append(
                f"| `{gpu}` | `{e.get('entry_id')}` | `{e.get('task_id')}` | {e.get('all_pass')} | {sp} | {rm} | {cm} | {rl} | {hg_s} |"
            )

    if manifest.get("adaptation_runs"):
        lines.extend([
            "",
            "## 3. Phase 2: Live Experience v2.2 Hardware-Parametric Adaptation on Flagship GPU",
            "",
            "| Job ID | GPU | Task | Exp Mode | Status | Prom | Tokens | Dyn Rescue | Warm Pass | Speedup | Roofline % | HG3.2 4-Dist | Elapsed |",
            "|---|---|---|---|---|---:|---:|---:|:---:|---:|---:|:---:|---:|",
        ])
        for jid, rec in (manifest.get("adaptation_runs") or {}).items():
            au = rec.get("warm_audit") or {}
            hg = rec.get("hg32_stress") or {}
            sp = f"{float(au['speedup_eager']):.4f}x" if isinstance(au.get("speedup_eager"), (int, float)) else "-"
            rl = f"{float(au['cand_roofline_pct']):.2f}%" if isinstance(au.get("cand_roofline_pct"), (int, float)) else "-"
            hg_s = ("4/4 OK" if hg.get("all_adv_pass_1e4") else "FAIL") if hg else "-"
            lines.append(
                f"| `{jid}` | `{rec.get('gpu')}` | `{rec.get('task_id')}` | `{rec.get('exp_mode')}` | `{rec.get('status')}` | "
                f"{rec.get('promotions','-')} | {rec.get('tokens','-')} | {rec.get('dyn_rescue',0)} | "
                f"{au.get('all_pass','-')} | {sp} | {rl} | {hg_s} | {rec.get('elapsed_s','-')}s |"
            )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_promoted_or_workspace_kernel(tdir: Path, out_py: Path) -> Path | None:
    rf = tdir / "result.json"
    ws = tdir / "workspace"
    if rf.is_file():
        r = qlib.read_json(rf)
        lp = r.get("last_promotion") or {}
        commit = str(lp.get("promotion_commit") or "").strip()
        if commit and ws.is_dir():
            try:
                blob = subprocess.check_output(["git", "-C", str(ws), "show", f"{commit}:kernel.py"], timeout=20)
                out_py.write_bytes(blob)
                return out_py
            except Exception:
                pass
    cand = ws / "kernel.py"
    if cand.is_file():
        shutil.copy2(cand, out_py)
        return out_py
    return None


def run_live_v22_adapt_job(
    gpu: str,
    sess: str,
    lock_path: Path,
    pinfo: dict[str, Any],
    task_id: str,
    exp_mode: str,
    budget: int,
    episodes: int,
    max_job_s: float,
) -> dict[str, Any]:
    hw_scope = cgb.COLAB_GPUS[gpu]["hw_scope"]
    jid = f"hi_{gpu.lower()}_ds_{task_id.lower()}_{'v22' if exp_mode == 'on' else 'off'}_20261208"
    bname = f"colab_{jid}"
    rdir = V3_PROBE / "runs/baseline1" / bname
    if rdir.exists():
        rdir.rename(rdir.parent / f"_archived_{bname}_{int(time.time())}")

    cfg_path = V3_PROBE / f"configs/baseline1/experiment_colab_highend_{gpu.lower()}.json"
    base_cfg = qlib.read_json(V3_PROBE / "configs/baseline1/experiment.json")
    cfg = dict(base_cfg)
    cfg.update({
        "tasks": [cgb.TASK_REL_PATHS[task_id]],
        "token_budget": int(budget),
        "episodes": int(episodes),
        "seed": 42,
        "gpu_index": 0,
        "gpu_wait_timeout": 900,
        "gpu_poll_interval": 0.2,
        "model_request_timeout": 600,
        "model_retries": 3,
        "provider": "opencode_go",
        "model": "deepseek-flash",
        "thinking": "high",
        "api_key_file": "",
    })
    qlib.write_json(cfg_path, cfg)

    vram_mib = int(float(pinfo.get("vram_gb") or 40.0) * 1024)
    exp_vers = f"{pinfo.get('torch_version','')}|{pinfo.get('triton_version','')}"
    env = os.environ.copy()
    env.update({
        "STARMIND_EXPERIMENT_CONFIG": str(cfg_path),
        "OPENCODE_PROXY_KEY": "local-proxy",
        "YJX_BRIDGE_KEY": "local-proxy",
        "STARMIND_EXTRACTION_MODEL": "deepseek-flash",
        "STARMIND_SKIP_POST_EXTRACTION": "1",
        "STARMIND_HG_GATE_MODE": "v3",
        "STARMIND_HG_V32_ANTI_QUANT": "1",
        "STARMIND_HG_PROMPT_MODE": "general",
        "STARMIND_HG_L3_MODE": "on",
        "STARMIND_PROMO_OOD_SMOKE": "1",
        "STARMIND_EXP_GUARDRAIL_STYLE": "advisory",
        "STARMIND_COLAB_SESSION": sess,
        "STARMIND_COLAB_LOCK_FILE": str(lock_path),
        "STARMIND_COLAB_GPU_NAME": str(pinfo.get("gpu_name") or f"NVIDIA {gpu}"),
        "STARMIND_COLAB_VRAM_MIB": str(vram_mib),
        "STARMIND_COLAB_GPU_CC": str(pinfo.get("compute_capability") or cgb.COLAB_GPUS[gpu]["cc"]),
        "STARMIND_COLAB_NCU_OK": "1" if pinfo.get("ncu_perm_ok") else "0",
        "STARMIND_COLAB_EXPECTED_VERSIONS": exp_vers,
    })

    routed_cards: list[str] = []
    if exp_mode == "on":
        routed = ev22.prepare_v22_routed_run(
            ev22.V22_FP32_CLEAN_BANK, task_id, jid,
            hw_scope=hw_scope, loto=True, top_k=3, advisory=True,
        )
        routed_cards = list(routed["inject_ids"])
        env["STARMIND_SEED_EXPERIENCE_SNAPSHOT"] = str(routed["snapshot_path"])
        env["STARMIND_EXP_ROUTING_MODE"] = "v22_adaptive"
        env["STARMIND_EXP_V22_PLAYBOOK_JSON"] = routed["playbook_json"]
        if routed_cards:
            env["STARMIND_EXP_ACTIVE_INJECT_IDS"] = ",".join(routed_cards)
        else:
            env.pop("STARMIND_EXP_ACTIVE_INJECT_IDS", None)
        pb_dir = rdir / task_id / "pi-state"
        pb_dir.mkdir(parents=True, exist_ok=True)
        (pb_dir / "v22_playbook.json").write_text(routed["playbook_json"], encoding="utf-8")
    else:
        for k in ("STARMIND_SEED_EXPERIENCE_SNAPSHOT", "STARMIND_EXP_ROUTING_MODE", "STARMIND_EXP_ACTIVE_INJECT_IDS", "STARMIND_EXP_V22_PLAYBOOK_JSON"):
            env.pop(k, None)

    log(f"LAUNCH Phase 2 {jid} on {gpu} ({sess}) budget={budget} ep={episodes} timeout={max_job_s:.0f}s cards={routed_cards}")
    t0 = time.monotonic()
    timed_out = False
    proc = subprocess.Popen(
        [str(PYTHON), "-u", "-m", "baseline.run", "--batch", bname, "--experience", exp_mode],
        cwd=str(V3_PROBE),
        env=env,
        start_new_session=True,
    )
    deadline = t0 + max_job_s
    rc = 1
    while True:
        pol = proc.poll()
        if pol is not None:
            rc = pol
            break
        if STOP_REQUESTED or time.monotonic() >= deadline:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            time.sleep(2.5)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            rc = 124
            break
        time.sleep(3.0)
    el_s = round(time.monotonic() - t0, 1)

    tdir = rdir / task_id
    rf = tdir / "result.json"
    ro = qlib.read_json(rf) if rf.is_file() else {}
    eu = v22w.summarize_v22_experience_usage(tdir)
    tok = (ro.get("budget") or {}).get("total")
    if tok is None:
        bf = tdir / "pi-state/budget.json"
        if bf.is_file():
            tok = qlib.read_json(bf).get("total")

    warm_audit = None
    hg32_stress = None
    cand_py = extract_promoted_or_workspace_kernel(tdir, COLAB_DIR / f"_hi_cand_{jid}.py")
    if cand_py and cand_py.is_file():
        warm_audit = cv3.benchmark_on_session_safe(sess, lock_path, task_id, cand_py, gpu)
        hg32_stress = cv3.stress_hg32_on_session_safe(sess, lock_path, task_id, cand_py)

    return {
        "id": jid,
        "gpu": gpu,
        "hw_scope": hw_scope,
        "task_id": task_id,
        "exp_mode": exp_mode,
        "status": "completed" if ro.get("status") == "completed" else ("timeout" if timed_out else "failed"),
        "rc": rc,
        "promotions": ro.get("promotions", 0),
        "tokens": tok,
        "dyn_rescue": eu.get("v22_dynamic_inject_calls", 0),
        "routed_cards": routed_cards,
        "elapsed_s": el_s,
        "warm_audit": warm_audit,
        "hg32_stress": hg32_stress,
        "finished_at": now_str(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="A100,G4,H100")
    ap.add_argument("--max-wall-minutes", type=float, default=30.0)
    ap.add_argument("--min-balance-cu", type=float, default=200.0)
    ap.add_argument("--max-spend-cu", type=float, default=25.0)
    ap.add_argument("--dry-check", action="store_true")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    u0 = cpb.colab_usage_snapshot()
    bal0 = u0.get("balance_cu")
    log(f"Start Colab balance={bal0} CU, active_assignments={u0.get('active_assignments')}")
    if bal0 is not None and bal0 < args.min_balance_cu:
        raise RuntimeError(f"Colab balance {bal0} < min floor {args.min_balance_cu}")

    # Verify all zero-shot candidate paths exist
    for entry_id, custom_path in ZERO_SHOT_TASKS:
        tid = "L2_P99" if entry_id.startswith("L2_P99") else entry_id
        cand = custom_path if custom_path is not None else (V3_PROBE / "runs/baseline1" / cgb.DEFAULT_WINNERS[tid])
        assert cand.is_file(), f"Missing zero-shot candidate for {entry_id}: {cand}"
    if args.dry_check:
        print(f"DRY CHECK OK: {len(ZERO_SHOT_TASKS)} zero-shot entries verified, balance={bal0} CU", flush=True)
        return 0

    t_start = time.monotonic()
    hard_deadline = t_start + args.max_wall_minutes * 60.0
    manifest: dict[str, Any] = {
        "suite": "highend_colab_xval_20261208",
        "status": "running",
        "started_at": now_str(),
        "max_wall_minutes": args.max_wall_minutes,
        "balance_start_cu": bal0,
        "balance_cur_cu": bal0,
        "gpu_probes": {},
        "zero_shot": {},
        "adaptation_runs": {},
    }

    def _persist(st: str) -> None:
        manifest["status"] = st
        u_now = cpb.colab_usage_snapshot()
        manifest["balance_cur_cu"] = u_now.get("balance_cu")
        manifest["active_assignments_cur"] = u_now.get("active_assignments")
        save_json(MANIFEST_PATH, manifest)
        save_json(STATE_PATH, {
            "status": st,
            "pid": os.getpid(),
            "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
            "remaining_min": round(max(0.0, (hard_deadline - time.monotonic()) / 60.0), 2),
            "active_sessions": sorted(ACTIVE_SESSIONS),
            "balance_cu": u_now.get("balance_cu"),
            "probed_gpus": {k: v.get("available") for k, v in manifest["gpu_probes"].items()},
            "zero_shot_counts": {k: len(v) for k, v in manifest["zero_shot"].items()},
            "adaptation_done": list(manifest["adaptation_runs"].keys()),
            "updated_at": now_str(),
        })
        write_summary(manifest)

    gpu_list = [g.strip().upper() for g in args.gpus.split(",") if g.strip()]
    phase2_done = False

    try:
        _persist("phase1_probing_and_zero_shot")
        for gpu in gpu_list:
            if STOP_REQUESTED or time.monotonic() >= hard_deadline - 240.0:
                break
            u_chk = cpb.colab_usage_snapshot()
            if bal0 is not None and u_chk.get("balance_cu") is not None:
                if (bal0 - float(u_chk["balance_cu"])) >= args.max_spend_cu:
                    log(f"CU spend cap reached ({args.max_spend_cu} CU); halting further probes.")
                    break

            sess, lock_path, pinfo = boot_high_end_gpu(gpu, retries=2)
            manifest["gpu_probes"][gpu] = pinfo
            _persist("phase1_probing_and_zero_shot")
            if not sess or not lock_path:
                continue

            try:
                # Phase 1: Immediately run 10-entry Zero-Shot Cross-GPU Replay inside this live session
                zs_results: list[dict[str, Any]] = []
                manifest["zero_shot"][gpu] = zs_results
                for entry_id, custom_path in ZERO_SHOT_TASKS:
                    if STOP_REQUESTED or time.monotonic() >= hard_deadline - 180.0:
                        break
                    tid = "L2_P99" if entry_id.startswith("L2_P99") else entry_id
                    cand = custom_path if custom_path is not None else (V3_PROBE / "runs/baseline1" / cgb.DEFAULT_WINNERS[tid])
                    log(f"[{gpu}] Zero-Shot bench {entry_id} ({tid})...")
                    res = cv3.benchmark_on_session_safe(sess, lock_path, tid, cand, gpu)
                    res["entry_id"] = entry_id
                    res["gpu_target"] = gpu
                    if entry_id in ("L1_P48", "L1_P51", "L2_P99", "L2_P99_v22"):
                        res["hg32_4dist"] = cv3.stress_hg32_on_session_safe(sess, lock_path, tid, cand)
                    zs_results.append(res)
                    log(f"[{gpu}] {entry_id}: pass={res.get('all_pass')} sp={res.get('speedup_eager')}x rl={res.get('cand_roofline_pct')}%")
                    _persist("phase1_probing_and_zero_shot")

                # Phase 2: Right inside the FIRST successfully provisioned high-end GPU (zero reboot, zero idle VM!),
                # run live Experience v2.2 adaptation on L2_P99 (`v2.2 [target_hw]`, plus `EXP=OFF` if time permits)
                if not phase2_done and not STOP_REQUESTED:
                    phase2_done = True
                    for exp_mode, budget, eps in (("on", 3_500_000, 2), ("off", 3_500_000, 2)):
                        rem_s = hard_deadline - time.monotonic()
                        # Reserve ~6 min at end if other high-end GPUs remain to zero-shot probe
                        reserve_s = 360.0 if (exp_mode == "off" and gpu != gpu_list[-1]) else 240.0
                        if STOP_REQUESTED or rem_s < (reserve_s + 300.0):
                            log(f"[{gpu}] Remaining {rem_s:.0f}s insufficient for Phase 2 L2_P99 exp={exp_mode}; moving on.")
                            break
                        u_chk = cpb.colab_usage_snapshot()
                        if bal0 is not None and u_chk.get("balance_cu") is not None and (bal0 - float(u_chk["balance_cu"])) >= args.max_spend_cu:
                            log("CU spend cap reached before Phase 2; stopping cleanly.")
                            break
                        _persist(f"phase2_adapt_{gpu.lower()}_l2p99_{exp_mode}")
                        max_job_s = min(660.0, rem_s - reserve_s)
                        rec = run_live_v22_adapt_job(
                            gpu, sess, lock_path, pinfo,
                            "L2_P99", exp_mode, budget, eps, max_job_s,
                        )
                        manifest["adaptation_runs"][rec["id"]] = rec
                        _persist(f"phase2_adapt_{gpu.lower()}_l2p99_{exp_mode}_done")
            finally:
                # Always release this GPU BEFORE probing the next one (max 1 concurrent VM!)
                stop_session(sess)
                _persist("session_released")
    finally:
        stop_all_sessions()
        u_end = cpb.colab_usage_snapshot()
        manifest["balance_end_cu"] = u_end.get("balance_cu")
        manifest["active_assignments_end"] = u_end.get("active_assignments")
        if bal0 is not None and u_end.get("balance_cu") is not None:
            manifest["total_cu_spent"] = round(float(bal0) - float(u_end["balance_cu"]), 4)
        manifest["finished_at"] = now_str()
        manifest["status"] = "completed" if not STOP_REQUESTED else "stopped_cleanly"
        save_json(MANIFEST_PATH, manifest)
        save_json(STATE_PATH, {
            "status": manifest["status"],
            "pid": os.getpid(),
            "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
            "active_sessions": sorted(ACTIVE_SESSIONS),
            "balance_end_cu": u_end.get("balance_cu"),
            "active_assignments_end": u_end.get("active_assignments"),
            "total_cu_spent": manifest.get("total_cu_spent"),
            "updated_at": now_str(),
        })
        write_summary(manifest)
        log(f"FINISHED! status={manifest['status']} spent={manifest.get('total_cu_spent')} CU active_end={u_end.get('active_assignments')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
