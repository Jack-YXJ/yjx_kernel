#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Server-Only Colab Round 2 Closure (uses 17897 + 18724 only; zero dependency on local 13425):
  - Phase R2-A: Clean subprocess-isolated 9/9 `T4` Zero-Shot refresh -> `batch_zero_shot_t4.json`
  - Phase R2-B: Paired `L4 + Experience v2.2 [nvidia/ada/l4]` (`L1_P48`, `L1_P51`, `deepseek-flash`,
                `experience_v22_bank_fp32_clean.json`, `STARMIND_HG_V32_ANTI_QUANT=1`) + warm L4 bench
  - Unconditional `colab stop` + `Active assignments: 0` verification on exit.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
PYTHON = Path("/data/weiruiyang2024/starmind/.venv/bin/python")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
COLAB_DIR = OUT_DIR / "colab_cross_gpu"
COLAB_CLI = V3_PROBE / "scripts/colab_cli.sh"
STATE_PATH = COLAB_DIR / "colab_r2_closure_state.json"
MANIFEST_PATH = COLAB_DIR / "colab_r2_closure_manifest.json"
SUMMARY_MD = COLAB_DIR / "COLAB_R2_CLOSURE_SUMMARY.md"

sys.path.insert(0, str(V3_PROBE / "scripts"))
if str(V3_PROBE) not in sys.path:
    sys.path.insert(0, str(V3_PROBE))

import colab_pi_backend as cpb
import colab_cross_gpu_bench as cgb
import experience_v2_v22 as ev22
import hard_gate_v32 as hg32
import run_starmind_gpt_queue as qlib
import run_v22_overnight_multigpu as v22w

MAX_ROUND2_CU = 25.0
L4_MAX_RATE_CU_HR = 6.0


def iso_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S +0800")


def log(msg: str) -> None:
    print(f"[Colab-R2 {iso_now()}] {msg}", flush=True)


def save_json(p: Path, obj: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def stop_session_safe(session: str) -> None:
    try:
        subprocess.run([str(COLAB_CLI), "stop", "-s", session], text=True, capture_output=True, timeout=60.0)
    except Exception:
        pass
    try:
        ls_out = subprocess.run([str(COLAB_CLI), "ls"], text=True, capture_output=True, timeout=30.0)
        txt = (ls_out.stdout or "") + "\n" + (ls_out.stderr or "")
        for sname in set(re.findall(r"\b(?:g2|r2|zs|cmp|p0)_[a-z0-9_]+\b", txt)):
            subprocess.run([str(COLAB_CLI), "stop", "-s", sname], text=True, capture_output=True, timeout=60.0)
    except Exception:
        pass


def boot_verified_session(prefix: str, gpu: str, max_rate: float | None = None) -> tuple[str | None, list[float], str]:
    sess = f"{prefix}_{gpu.lower()}_{int(time.time()) % 100000}"
    started = False
    try:
        env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="2", COLAB_CLI_RETRY_BACKOFF="5")
        p = subprocess.run([str(COLAB_CLI), "new", "-s", sess, "--gpu", gpu], text=True, capture_output=True, timeout=240.0, env=env)
        comb = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
        if p.returncode != 0:
            return None, [], comb[-300:]
        started = True
        u = cpb.colab_usage_snapshot()
        rates = list(u.get("rates_cu_per_hr") or [])
        if max_rate is not None and any(r > max_rate for r in rates):
            stop_session_safe(sess)
            return None, rates, "rate_exceeded"
        return sess, rates, "available"
    except subprocess.TimeoutExpired:
        stop_session_safe(sess)
        return None, [], "timeout 240s"
    except Exception as e:
        if started:
            stop_session_safe(sess)
        return None, [], str(e)


def guard_cu(bal_launch: float, hard_floor: float, ctx: str) -> dict[str, Any]:
    u = cpb.colab_usage_snapshot()
    bal = float(u.get("balance_cu") or 0.0)
    spent = round(bal_launch - bal, 4)
    if bal < hard_floor or spent >= (MAX_ROUND2_CU - 1.5):
        raise RuntimeError(f"CU guardrail stop at {ctx}: bal={bal:.2f}, spent={spent:.2f}, floor={hard_floor:.2f}")
    return {"balance_cu": bal, "spent_cu": spent}


def benchmark_on_session(session: str, tid: str, cand_py: Path, gpu: str) -> dict[str, Any]:
    ref_path = V3_PROBE / "third_party/KernelBench" / cgb.TASK_REL_PATHS[tid]
    payload = cgb.build_colab_payload(ref_path, cand_py, tid, timing_trials=100)
    pf = COLAB_DIR / f"_r2_bench_{session}_{tid}.py"
    pf.write_text(payload, encoding="utf-8")
    ast_rej = hg32.hard_gate_v32_extra_rejects(cand_py.read_bytes()) if cand_py.is_file() else []
    try:
        try:
            proc = subprocess.run(
                [str(COLAB_CLI), "exec", "-s", session, "-f", str(pf), "--timeout", "360"],
                text=True,
                capture_output=True,
                timeout=420.0,
            )
        except subprocess.TimeoutExpired as te:
            return {
                "task_id": tid,
                "all_pass": False,
                "error": f"benchmark_error: timeout after {te.timeout}s",
                "ast_hg32_rejects": ast_rej,
                "candidate_source": str(cand_py),
            }
        except Exception as e:
            return {
                "task_id": tid,
                "all_pass": False,
                "error": f"benchmark_error: {e}",
                "ast_hg32_rejects": ast_rej,
                "candidate_source": str(cand_py),
            }
        comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"__COLAB_RESULT_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_RESULT_JSON_END__", comb, re.DOTALL)
        if not m:
            return {
                "task_id": tid,
                "all_pass": False,
                "error": comb[-400:],
                "ast_hg32_rejects": ast_rej,
                "candidate_source": str(cand_py),
            }
        res = json.loads(m.group(1))
        res.update(cgb.compute_gpu_roofline(tid, gpu, res.get("candidate_ms"), res.get("reference_ms")))
        res["ast_hg32_rejects"] = ast_rej
        res["candidate_source"] = str(cand_py)
        return res
    finally:
        pf.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-t4", action="store_true", help="Reuse existing batch_zero_shot_t4.json instead of re-running T4")
    ap.add_argument("--reuse-session", default="", help="Optional existing Colab session name to verify/reuse on L4 round 1")
    args = ap.parse_args()

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    clean_bank = ev22.build_fp32_clean_v22_bank()
    log(f"Prepared clean FP32 bank ({len(clean_bank['cards'])} cards, purged={clean_bank['purged_int8_ids']})")

    init_u = cpb.colab_usage_snapshot()
    bal_launch = float(init_u.get("balance_cu") or 0.0)
    hard_floor = 156.85 if args.skip_t4 else max(155.0, bal_launch - MAX_ROUND2_CU)

    manifest: dict[str, Any] = {
        "bal_launch_cu": bal_launch,
        "hard_floor_cu": hard_floor,
        "t4_zero_shot": None,
        "l4_probes": [],
        "l4_v22_runs": {},
        "l4_v22_audit": {},
    }
    state: dict[str, Any] = {
        "status": "phase_r2a_t4_zero_shot",
        "bal_launch_cu": bal_launch,
        "hard_floor_cu": hard_floor,
        "started_at": iso_now(),
        "updated_at": iso_now(),
    }
    save_json(STATE_PATH, state)

    zs_tasks = ["L1_P40", "L1_P47", "L1_P48", "L1_P49", "L1_P51", "L1_P52", "L1_P53", "L1_P88", "L2_P99"]
    try:
        # Phase R2-A: Fresh clean T4 9/9 Zero-Shot (or skip if already done)
        t4_file = COLAB_DIR / "batch_zero_shot_t4.json"
        if args.skip_t4 and t4_file.is_file():
            rep_t4 = json.loads(t4_file.read_text(encoding="utf-8"))
            manifest["t4_zero_shot"] = {
                "cu_spent": rep_t4.get("cu_spent"),
                "passed": sum(1 for x in (rep_t4.get("results") or []) if x.get("all_pass")),
                "total": len(rep_t4.get("results") or []),
                "skipped_reuse": True,
            }
            save_json(MANIFEST_PATH, manifest)
            log(f"Phase R2-A T4 skipped (--skip-t4): reused {t4_file.name} -> {manifest['t4_zero_shot']}")
        else:
            if t4_file.is_file():
                arch = COLAB_DIR / f"batch_zero_shot_t4.pre_r2_{int(time.time())}.json"
                t4_file.rename(arch)
                log(f"Archived previous partial T4 zero-shot -> {arch.name}")
            log("Phase R2-A: Running subprocess-isolated 9/9 T4 batch-zero-shot...")
            try:
                rep_t4 = cgb.run_batch_zero_shot("T4", zs_tasks, min_balance=hard_floor + 1.0)
                manifest["t4_zero_shot"] = {
                    "cu_spent": rep_t4.get("cu_spent"),
                    "passed": sum(1 for x in (rep_t4.get("results") or []) if x.get("all_pass")),
                    "total": len(rep_t4.get("results") or []),
                }
                save_json(MANIFEST_PATH, manifest)
                log(f"Phase R2-A T4 Zero-Shot complete: {manifest['t4_zero_shot']}")
            except Exception as e:
                log(f"Phase R2-A T4 error (continuing to L4): {e}")

        # Phase R2-B: Paired L4 + Experience v2.2 [nvidia/ada/l4]
        state["status"] = "phase_r2b_l4_v22"
        save_json(STATE_PATH, state)
        l4_done = False
        reuse_candidate = str(args.reuse_session or "").strip()
        for rnd in range(1, 9):
            guard_cu(bal_launch, hard_floor, f"l4_probe_rnd_{rnd}")
            sess: str | None = None
            rates: list[float] = []
            msg = ""
            if rnd == 1 and reuse_candidate:
                u_cur = cpb.colab_usage_snapshot()
                rates = list(u_cur.get("rates_cu_per_hr") or [])
                if not any(r > L4_MAX_RATE_CU_HR for r in rates):
                    sess = reuse_candidate
                    msg = "reused_session"
                else:
                    stop_session_safe(reuse_candidate)
            if sess is None:
                sess, rates, msg = boot_verified_session("r2", "L4", max_rate=L4_MAX_RATE_CU_HR)
            manifest["l4_probes"].append({"round": rnd, "avail": sess is not None, "rates": rates, "msg": msg, "ts": iso_now()})
            save_json(MANIFEST_PATH, manifest)
            log(f"Phase R2-B L4 probe {rnd}/8: avail={sess is not None} rates={rates} msg={msg}")
            if sess is None:
                if rnd < 8:
                    time.sleep(300.0)
                continue

            try:
                pf = COLAB_DIR / f"_r2_probe_{sess}.py"
                pf.write_text(cgb.build_phase0_probe_payload(), encoding="utf-8")
                try:
                    pr = subprocess.run([str(COLAB_CLI), "exec", "-s", sess, "-f", str(pf), "--timeout", "180"], text=True, capture_output=True, timeout=210.0)
                finally:
                    pf.unlink(missing_ok=True)
                pout = (pr.stdout or "") + "\n" + (pr.stderr or "")
                mp = re.search(r"__COLAB_PROBE_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_PROBE_JSON_END__", pout, re.DOTALL)
                if not mp:
                    if msg == "reused_session":
                        stop_session_safe(sess)
                        sess, rates, msg = boot_verified_session("r2", "L4", max_rate=L4_MAX_RATE_CU_HR)
                        if sess is not None:
                            pf2 = COLAB_DIR / f"_r2_probe_{sess}.py"
                            pf2.write_text(cgb.build_phase0_probe_payload(), encoding="utf-8")
                            try:
                                pr = subprocess.run([str(COLAB_CLI), "exec", "-s", sess, "-f", str(pf2), "--timeout", "180"], text=True, capture_output=True, timeout=210.0)
                            finally:
                                pf2.unlink(missing_ok=True)
                            pout = (pr.stdout or "") + "\n" + (pr.stderr or "")
                            mp = re.search(r"__COLAB_PROBE_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_PROBE_JSON_END__", pout, re.DOTALL)
                    if not mp:
                        raise RuntimeError(f"Failed L4 probe: {pout[-300:]}")
                pinfo = json.loads(mp.group(1))
                exp_vers = f"{pinfo.get('torch_version','')}|{pinfo.get('triton_version','')}"
                ncu_ok = "1" if pinfo.get("ncu_perm_ok") else "0"
                vram_mib = int(float(pinfo.get("vram_gb") or 22.0) * 1024)
                log(f"L4 verified: {pinfo.get('gpu_name')} VRAM={vram_mib}MiB vers={exp_vers} ncu_ok={ncu_ok}")

                base_cfg = qlib.read_json(V3_PROBE / "configs/baseline1/experiment.json")
                lock_file = COLAB_DIR / f"{sess}.lock"
                for tid in ("L1_P48", "L1_P51"):
                    bu = guard_cu(bal_launch, hard_floor, f"before_l4_v22_{tid}")
                    jid = f"r2_l4_{tid.lower()}_v22"
                    bname = f"colab_r2_l4_{tid.lower()}_v22"
                    rdir = V3_PROBE / "runs/baseline1" / bname
                    cfg_p = V3_PROBE / "configs/baseline1/experiment_colab_l4_r2.json"
                    cfg = dict(base_cfg)
                    cfg.update({
                        "tasks": [cgb.TASK_REL_PATHS[tid]],
                        "token_budget": 6_000_000,
                        "episodes": 3,
                        "gpu_index": 0,
                        "gpu_wait_timeout": 1800,
                        "gpu_poll_interval": 0.2,
                        "model_request_timeout": 600,
                        "model_retries": 3,
                        "provider": "opencode_go",
                        "model": "deepseek-flash",
                        "thinking": "high",
                        "api_key_file": "",
                    })
                    qlib.write_json(cfg_p, cfg)

                    routed = ev22.prepare_v22_routed_run(
                        ev22.V22_FP32_CLEAN_BANK, tid, jid, hw_scope="nvidia/ada/l4", loto=True, top_k=3, advisory=True,
                    )
                    env = os.environ.copy()
                    env.update({
                        "STARMIND_EXPERIMENT_CONFIG": str(cfg_p),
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
                        "STARMIND_COLAB_LOCK_FILE": str(lock_file),
                        "STARMIND_COLAB_GPU_NAME": str(pinfo.get("gpu_name") or "NVIDIA L4"),
                        "STARMIND_COLAB_VRAM_MIB": str(vram_mib),
                        "STARMIND_COLAB_GPU_CC": str(pinfo.get("compute_capability") or "8.9"),
                        "STARMIND_COLAB_NCU_OK": ncu_ok,
                        "STARMIND_COLAB_EXPECTED_VERSIONS": exp_vers,
                        "STARMIND_SEED_EXPERIENCE_SNAPSHOT": str(routed["snapshot_path"]),
                        "STARMIND_EXP_ROUTING_MODE": "v22_adaptive",
                        "STARMIND_EXP_V22_PLAYBOOK_JSON": routed["playbook_json"],
                    })
                    if routed["inject_ids"]:
                        env["STARMIND_EXP_ACTIVE_INJECT_IDS"] = ",".join(routed["inject_ids"])
                    pb_dir = rdir / tid / "pi-state"
                    pb_dir.mkdir(parents=True, exist_ok=True)
                    (pb_dir / "v22_playbook.json").write_text(routed["playbook_json"], encoding="utf-8")

                    log(f"Launching {jid} on L4 (bal={bu['balance_cu']:.2f}, cards={routed['inject_ids']})...")
                    t0 = time.monotonic()
                    proc = subprocess.run([str(PYTHON), "-u", "-m", "baseline.run", "--batch", bname, "--experience", "on"], cwd=str(V3_PROBE), env=env)
                    el_s = round(time.monotonic() - t0, 1)
                    rf = rdir / tid / "result.json"
                    ro = qlib.read_json(rf) if rf.is_file() else {}
                    eu = v22w.summarize_v22_experience_usage(rdir / tid)
                    manifest["l4_v22_runs"][jid] = {
                        "task_id": tid,
                        "status": "completed" if ro.get("status") == "completed" else "failed",
                        "rc": proc.returncode,
                        "elapsed_s": el_s,
                        "promotions": ro.get("promotions"),
                        "tokens": (ro.get("budget") or {}).get("total"),
                        "inject_cards": routed["inject_ids"],
                        "experience_usage": eu,
                    }
                    cand_py = rdir / tid / "workspace/kernel.py"
                    if cand_py.is_file():
                        manifest["l4_v22_audit"][tid] = benchmark_on_session(sess, tid, cand_py, "L4")
                        log(f"L4 warm bench {tid}: {json.dumps(manifest['l4_v22_audit'][tid], ensure_ascii=False)[:300]}")
                    save_json(MANIFEST_PATH, manifest)
                l4_done = True
                break
            except Exception as e:
                log(f"Phase R2-B L4 error on round {rnd}: {e}")
            finally:
                stop_session_safe(sess)

        # Write compact markdown summary
        lines = [
            "# Colab Round 2 Closure Summary (`T4` 9/9 Zero-Shot + Paired `L4 v2.2`)",
            "",
            f"- Generated: `{iso_now()}`",
            f"- T4 Zero-Shot: `{manifest.get('t4_zero_shot')}`",
            "",
            "| Arm / Task | Promotions | Tokens | Dyn Rescue | L4 Pass | Speedup | L4 Roofline % |",
            "|---|:---:|---:|:---:|:---:|---:|---:|",
        ]
        for tid in ("L1_P48", "L1_P51"):
            r = manifest["l4_v22_runs"].get(f"r2_l4_{tid.lower()}_v22") or {}
            au = manifest["l4_v22_audit"].get(tid) or {}
            lines.append(
                f"| L4 v2.2 `{tid}` | {r.get('promotions','-')} | {r.get('tokens','-')} | "
                f"{(r.get('experience_usage') or {}).get('v22_dynamic_inject_calls', 0)} | "
                f"{au.get('all_pass','-')} | {au.get('speedup_eager','-')}x | {au.get('cand_roofline_pct','-')}% |"
            )
        SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        state["status"] = "completed" if l4_done else "completed_no_l4"
    except Exception as e:
        log(f"FATAL: {e}")
        state["status"] = "failed"
        state["error"] = str(e)
    finally:
        stop_session_safe("r2")
        end_u = cpb.colab_usage_snapshot()
        state["bal_end_cu"] = end_u.get("balance_cu")
        if end_u.get("balance_cu") is not None:
            state["cu_spent_r2"] = round(bal_launch - float(end_u["balance_cu"]), 4)
        state["active_assignments_end"] = end_u.get("active_assignments")
        state["updated_at"] = iso_now()
        save_json(STATE_PATH, state)
        save_json(MANIFEST_PATH, manifest)
        log(f"Colab R2 finished: state={state['status']} bal={state.get('bal_end_cu')} active={state.get('active_assignments_end')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
