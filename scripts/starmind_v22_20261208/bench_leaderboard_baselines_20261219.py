#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Idle-GPU Leaderboard Baseline Benchmark (2026-12-19):
Compares 18 representative v2.6 strict-pass kernels against:
  1) PyTorch Eager FP32 (cudnn.benchmark=False)
  2) PyTorch Eager FP32 (cudnn.benchmark=True)
  3) torch.compile(mode="default") FP32 (cudnn.benchmark=False)
  4) Candidate Triton kernel FP32

Also performs a random-weight state_dict audit (seed=2042) to verify no kernel
relies on hard-coded seed=42 parameter reconstruction (e.g. L2_P65__WIKI_STATIC).

Polite cluster discipline:
  - Never uses a GPU that has ANY external compute process or mem > 500 MiB.
  - Never touches a GPU currently claimed by transfer80/transfer20/gpu_lease.
  - Waits for 3 consecutive idle polls (60s total) before starting on a GPU.
  - Re-checks before & after every kernel; discards & retries if contaminated.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

TZ8 = timezone(timedelta(hours=8))

PLAN_PATH = Path(
    "/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/"
    "kb250_v26_kb100_1214_20261216/repeat_timing_20261219/plan.json"
)
OUT_DIR = Path(
    "/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/"
    "kb250_v26_kb100_1214_20261216/compiler_baselines_20261219"
)

GPU_UUIDS = {
    0: "GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837",
    1: "GPU-afb049b5-c629-286e-b2bf-ffb431b50d3a",
    2: "GPU-9efc55a7-818a-3544-1f7a-a76450caa643",
    3: "GPU-145f951f-2434-de83-9256-25e8da97622f",
}

TARGET_JOBS = [
    "L2_P42__WIKI_STATIC",
    "L2_P42__WIKI_PLUS_EVO",
    "L2_P72__WIKI_PLUS_EVO_V25",
    "L2_P44__WIKI_PLUS_EVO",
    "L2_P89__WIKI_PLUS_EVO",
    "L2_P89__EXP_OFF",
    "L3_P34__WIKI_PLUS_EVO",
    "L3_P34__WIKI_STATIC",
    "L2_P65__WIKI_PLUS_EVO",
    "L2_P65__WIKI_STATIC",
    "L2_P74__WIKI_STATIC",
    "L2_P98__WIKI_PLUS_EVO",
    "L3_P4__WIKI_PLUS_EVO",
    "L1_P42__WIKI_STATIC",
    "L1_P44__WIKI_STATIC",
    "L1_P98__WIKI_PLUS_EVO_V25",
    "L1_P78__WIKI_STATIC",
    "L1_P78__WIKI_PLUS_EVO",
]


def now_str() -> str:
    return datetime.now(TZ8).strftime("%Y-%m-%d %H:%M:%S+08:00")


def query_all_gpus() -> list[dict]:
    out = subprocess.check_output(
        "nvidia-smi --query-gpu=index,uuid,clocks.current.sm,clocks.max.sm,"
        "memory.used,utilization.gpu,power.draw,temperature.gpu "
        "--format=csv,noheader,nounits",
        shell=True,
        text=True,
    ).strip()
    apps_out = subprocess.check_output(
        "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
        "--format=csv,noheader,nounits",
        shell=True,
        text=True,
    ).strip()
    apps_by_uuid: dict[str, list[dict]] = {}
    for line in apps_out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            apps_by_uuid.setdefault(parts[0], []).append(
                {"pid": int(parts[1]), "name": parts[2], "mem_mib": int(parts[3])}
            )
    gpus = []
    for line in out.splitlines():
        if not line.strip():
            continue
        p = [x.strip() for x in line.split(",")]
        idx = int(p[0])
        uuid = p[1]
        gpus.append(
            {
                "index": idx,
                "uuid": uuid,
                "sm_mhz": int(p[2]),
                "max_sm_mhz": int(p[3]),
                "mem_used_mib": int(p[4]),
                "util_pct": int(p[5]),
                "power_w": float(p[6]),
                "temp_c": int(p[7]),
                "apps": apps_by_uuid.get(uuid, []),
            }
        )
    return gpus


def active_transfer80_present() -> bool:
    try:
        out = subprocess.check_output(
            "ps -ef | grep -E 'transfer80|transfer20_run' | grep -v grep",
            shell=True,
            text=True,
        ).strip()
        return bool(out)
    except subprocess.CalledProcessError:
        return False


def gpu_is_clean(g: dict, allowed_pids: set[int] | None = None, avoid_01: bool = False) -> bool:
    if avoid_01 and g["index"] in (0, 1):
        return False
    allowed = allowed_pids or set()
    ext_apps = [a for a in g["apps"] if a["pid"] not in allowed]
    if ext_apps:
        return False
    if g["mem_used_mib"] > 500 and not allowed:
        return False
    if g["util_pct"] > 5 and not allowed:
        return False
    return True


def wait_for_idle_gpu(preferred_order=(2, 3, 0, 1), poll_sec=20, streak_needed=3) -> dict:
    streaks: dict[int, int] = {i: 0 for i in preferred_order}
    last_log = 0.0
    while True:
        avoid_01 = active_transfer80_present()
        gpus = {g["index"]: g for g in query_all_gpus()}
        for idx in preferred_order:
            g = gpus.get(idx)
            if g and gpu_is_clean(g, avoid_01=avoid_01):
                streaks[idx] += 1
                if streaks[idx] >= streak_needed:
                    print(
                        f"[{now_str()}] Acquired clean idle GPU {idx} ({g['uuid']}) "
                        f"sm={g['sm_mhz']}MHz mem={g['mem_used_mib']}MiB",
                        flush=True,
                    )
                    return g
            else:
                streaks[idx] = 0
        now = time.time()
        if now - last_log >= 120:
            summary = ", ".join(
                f"GPU{i}:util={gpus[i]['util_pct']}%/mem={gpus[i]['mem_used_mib']}MiB/apps={len(gpus[i]['apps'])}"
                for i in sorted(gpus)
            )
            print(
                f"[{now_str()}] Waiting for an idle GPU (avoid_01={avoid_01}): {summary}",
                flush=True,
            )
            last_log = now
        time.sleep(poll_sec)


# ---------------------------------------------------------------------------
# Worker mode: benchmarks ONE kernel in a fresh process pinned to one GPU
# ---------------------------------------------------------------------------
def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _to_cuda(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.cuda()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cuda(v) for v in x)
    return x


def _sync_weights(ref_model, cand_model) -> int:
    ref_sd = ref_model.state_dict()
    cand_sd = cand_model.state_dict()
    if not ref_sd or not cand_sd:
        return 0
    matched = {}
    used_ref = set()
    for k, v in cand_sd.items():
        if k in ref_sd and ref_sd[k].shape == v.shape:
            matched[k] = ref_sd[k].detach().clone()
            used_ref.add(k)
    rem_ref = [(k, v) for k, v in ref_sd.items() if k not in used_ref]
    rem_cand = [(k, v) for k, v in cand_sd.items() if k not in matched]
    for ck, cv in rem_cand:
        for i, (rk, rv) in enumerate(rem_ref):
            if rv.shape == cv.shape:
                matched[ck] = rv.detach().clone()
                rem_ref.pop(i)
                break
    if matched:
        cand_model.load_state_dict(matched, strict=False)
    return len(matched)


def _compare_outputs(ref_out, cand_out) -> dict:
    import torch

    def flatten(x):
        if isinstance(x, torch.Tensor):
            return [x.detach().float()]
        if isinstance(x, (list, tuple)):
            out = []
            for v in x:
                out.extend(flatten(v))
            return out
        return []

    r_list = flatten(ref_out)
    c_list = flatten(cand_out)
    if len(r_list) != len(c_list) or not r_list:
        return {"ok": False, "reason": f"output_count_mismatch({len(r_list)} vs {len(c_list)})"}
    max_abs = 0.0
    max_rel = 0.0
    for r, c in zip(r_list, c_list):
        if r.shape != c.shape:
            return {"ok": False, "reason": f"shape_mismatch({tuple(r.shape)} vs {tuple(c.shape)})"}
        if not torch.isfinite(c).all():
            return {"ok": False, "reason": "non_finite_cand"}
        diff = (r - c).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        rel = diff / r.abs().clamp(min=1e-6)
        max_rel = max(max_rel, float(rel.max().item()))
    return {"ok": max_abs <= 1e-2, "strict_1e4": max_abs <= 1e-4, "max_abs_diff": max_abs, "max_rel_diff": max_rel}


def _query_one_gpu(gpu_idx: int) -> dict:
    for g in query_all_gpus():
        if g["index"] == gpu_idx:
            return g
    return {"index": gpu_idx, "sm_mhz": -1, "apps": [], "mem_used_mib": -1}


def _time_fn(fn, inputs, l2_buf, gpu_idx: int, warmup: int, trials: int) -> dict:
    import torch

    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*inputs)
        torch.cuda.synchronize()
        times = []
        sm_samples = []
        for t in range(trials):
            l2_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = fn(*inputs)
            e.record()
            torch.cuda.synchronize()
            times.append(float(s.elapsed_time(e)))
            if t in (0, trials // 2, trials - 1):
                sm_samples.append(_query_one_gpu(gpu_idx)["sm_mhz"])
    st = sorted(times)
    n = len(st)
    return {
        "median_ms": round(statistics.median(st), 5),
        "mean_ms": round(statistics.mean(st), 5),
        "p10_ms": round(st[max(0, int(0.10 * (n - 1)))], 5),
        "p90_ms": round(st[min(n - 1, int(0.90 * (n - 1)))], 5),
        "min_ms": round(st[0], 5),
        "max_ms": round(st[-1], 5),
        "sm_mhz_samples": sm_samples,
        "sm_mhz_median": int(statistics.median(sm_samples)) if sm_samples else -1,
    }


def run_worker(job_json: str, gpu_idx: int, rounds: int, warmup: int, trials: int) -> dict:
    import torch

    job = json.loads(job_json)
    my_pid = os.getpid()
    pre_gpu = _query_one_gpu(gpu_idx)
    ext_pre = [a for a in pre_gpu["apps"] if a["pid"] != my_pid]
    if ext_pre:
        return {"job_id": job["job_id"], "contaminated": True, "reason": f"ext_pre:{ext_pre}"}

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False

    ref_mod = _load_mod(Path(job["reference"]), "bench_ref_mod")
    cand_mod = _load_mod(Path(job["kernel"]), "bench_cand_mod")

    torch.manual_seed(1042)
    torch.cuda.manual_seed_all(1042)
    init_inputs = _to_cuda(ref_mod.get_init_inputs()) if hasattr(ref_mod, "get_init_inputs") else []
    ref_model = ref_mod.Model(*init_inputs).cuda().eval()
    cand_model = cand_mod.ModelNew(*init_inputs).cuda().eval()
    synced = _sync_weights(ref_model, cand_model)

    torch.manual_seed(1042)
    torch.cuda.manual_seed_all(1042)
    inputs = _to_cuda(ref_mod.get_inputs())

    with torch.no_grad():
        ref_out = ref_model(*inputs)
        cand_out = cand_model(*inputs)
    corr_1042 = _compare_outputs(ref_out, cand_out)

    # Random-weight state_dict audit (seed=2042): catches any hardcoded seed=42 weight smuggling
    rand_weight_audit = {"has_params": bool(ref_model.state_dict()), "passed": True}
    if ref_model.state_dict():
        torch.manual_seed(2042)
        torch.cuda.manual_seed_all(2042)
        ref_alt = ref_mod.Model(*init_inputs).cuda().eval()
        for p in ref_alt.parameters():
            if p.is_floating_point():
                torch.nn.init.normal_(p, mean=0.0, std=0.2)
        cand_alt = cand_mod.ModelNew(*init_inputs).cuda().eval()
        _sync_weights(ref_alt, cand_alt)
        with torch.no_grad():
            ra = ref_alt(*inputs)
            ca = cand_alt(*inputs)
        cmp_alt = _compare_outputs(ra, ca)
        rand_weight_audit = {"has_params": True, "passed": cmp_alt.get("ok", False), **cmp_alt}
        del ref_alt, cand_alt, ra, ca
        torch.cuda.empty_cache()

    l2_buf = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device="cuda")

    # Prepare torch.compile(default)
    compile_error = None
    compiled_model = None
    compile_corr = None
    try:
        torch._dynamo.reset()
        compiled_model = torch.compile(ref_model, mode="default")
        with torch.no_grad():
            comp_out = compiled_model(*inputs)
        torch.cuda.synchronize()
        compile_corr = _compare_outputs(ref_out, comp_out)
    except Exception as e:
        compile_error = f"{type(e).__name__}: {e}"
        compiled_model = None

    round_records = []
    for r in range(rounds):
        rec = {"round": r + 1}

        # 1. Eager default (cudnn.benchmark=False)
        torch.backends.cudnn.benchmark = False
        rec["eager_default"] = _time_fn(ref_model, inputs, l2_buf, gpu_idx, warmup=warmup, trials=trials)

        # 2. Candidate Triton (cudnn.benchmark=False)
        torch.backends.cudnn.benchmark = False
        rec["candidate"] = _time_fn(cand_model, inputs, l2_buf, gpu_idx, warmup=warmup, trials=trials)

        # 3. Eager + cudnn.benchmark=True (extra warmup for algorithm autotuning)
        torch.backends.cudnn.benchmark = True
        rec["eager_cudnn_bench"] = _time_fn(ref_model, inputs, l2_buf, gpu_idx, warmup=max(warmup, 15), trials=trials)
        torch.backends.cudnn.benchmark = False

        # 4. torch.compile(mode="default")
        if compiled_model is not None:
            torch.backends.cudnn.benchmark = False
            rec["torch_compile"] = _time_fn(compiled_model, inputs, l2_buf, gpu_idx, warmup=warmup, trials=trials)
        else:
            rec["torch_compile"] = None

        round_records.append(rec)

    post_gpu = _query_one_gpu(gpu_idx)
    ext_post = [a for a in post_gpu["apps"] if a["pid"] != my_pid]
    if ext_post:
        return {"job_id": job["job_id"], "contaminated": True, "reason": f"ext_post:{ext_post}"}

    def agg(key: str):
        vals = [rr[key]["median_ms"] for rr in round_records if rr.get(key) is not None]
        clks = [rr[key]["sm_mhz_median"] for rr in round_records if rr.get(key) is not None]
        if not vals:
            return None
        return {
            "median_ms": round(statistics.median(vals), 5),
            "min_ms": round(min(vals), 5),
            "max_ms": round(max(vals), 5),
            "round_medians_ms": vals,
            "sm_mhz_rounds": clks,
            "sm_mhz_median": int(statistics.median(clks)) if clks else -1,
        }

    ag_eager = agg("eager_default")
    ag_cudnn = agg("eager_cudnn_bench")
    ag_comp = agg("torch_compile")
    ag_cand = agg("candidate")

    def ratio(num, den):
        if not num or not den or den["median_ms"] <= 0:
            return None
        return round(num["median_ms"] / den["median_ms"], 4)

    return {
        "job_id": job["job_id"],
        "task_id": job["task_id"],
        "arm": job["arm"],
        "level": job["level"],
        "original_speedup": job.get("original_speedup"),
        "gpu_index": gpu_idx,
        "gpu_uuid": GPU_UUIDS.get(gpu_idx),
        "timestamp": now_str(),
        "contaminated": False,
        "synced_params": synced,
        "corr_1042": corr_1042,
        "rand_weight_audit": rand_weight_audit,
        "compile_error": compile_error,
        "compile_corr": compile_corr,
        "eager_default": ag_eager,
        "eager_cudnn_bench": ag_cudnn,
        "torch_compile": ag_comp,
        "candidate": ag_cand,
        "speedup_vs_eager": ratio(ag_eager, ag_cand),
        "speedup_vs_cudnn_bench": ratio(ag_cudnn, ag_cand),
        "speedup_vs_compile": ratio(ag_comp, ag_cand),
        "compile_vs_eager": ratio(ag_eager, ag_comp),
        "rounds": round_records,
    }


def write_summary(results: list[dict], out_dir: Path) -> None:
    csv_path = out_dir / "compiler_baselines_summary.csv"
    md_path = out_dir / "COMPILER_BASELINES_SUMMARY.md"
    fields = [
        "job_id", "task_id", "arm", "level", "gpu_index", "sm_mhz",
        "cand_ms", "eager_ms", "cudnn_bench_ms", "compile_ms",
        "vs_eager", "vs_cudnn_bench", "vs_compile", "compile_vs_eager",
        "corr_ok", "rand_weight_ok", "compile_error",
    ]
    rows = []
    for r in results:
        if r.get("contaminated") or r.get("error"):
            continue
        rows.append(
            {
                "job_id": r["job_id"],
                "task_id": r["task_id"],
                "arm": r["arm"],
                "level": r["level"],
                "gpu_index": r["gpu_index"],
                "sm_mhz": (r.get("candidate") or {}).get("sm_mhz_median"),
                "cand_ms": (r.get("candidate") or {}).get("median_ms"),
                "eager_ms": (r.get("eager_default") or {}).get("median_ms"),
                "cudnn_bench_ms": (r.get("eager_cudnn_bench") or {}).get("median_ms"),
                "compile_ms": (r.get("torch_compile") or {}).get("median_ms"),
                "vs_eager": r.get("speedup_vs_eager"),
                "vs_cudnn_bench": r.get("speedup_vs_cudnn_bench"),
                "vs_compile": r.get("speedup_vs_compile"),
                "compile_vs_eager": r.get("compile_vs_eager"),
                "corr_ok": (r.get("corr_1042") or {}).get("ok"),
                "rand_weight_ok": (r.get("rand_weight_audit") or {}).get("passed"),
                "compile_error": r.get("compile_error") or "",
            }
        )
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# Leaderboard Compiler & cuDNN-Benchmark Baselines ({now_str()})",
        "",
        f"- Completed clean kernels: **{len(rows)} / {len(TARGET_JOBS)}**",
        "- Protocol: 100% idle A30, `allow_tf32=False`, 64 MiB L2 flush, 3 interleaved rounds × 50 trials (`warmup=10`, cuDNN benchmark `warmup=15`), plus random-weight `state_dict` audit (`seed=2042`).",
        "",
        "| Job | GPU / SM | Cand (ms) | Eager (ms) | cuDNN-Bench (ms) | torch.compile (ms) | vs Eager | vs cuDNN-Bench | vs Compile | RandW Audit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        def fmt(v, suffix=""):
            return f"{v:.4f}{suffix}" if isinstance(v, (int, float)) else "—"
        def fmtx(v):
            return f"**{v:.2f}×**" if isinstance(v, (int, float)) else "—"
        lines.append(
            f"| `{r['job_id']}` | GPU{r['gpu_index']} / {r['sm_mhz']} MHz | "
            f"{fmt(r['cand_ms'])} | {fmt(r['eager_ms'])} | {fmt(r['cudnn_bench_ms'])} | {fmt(r['compile_ms'])} | "
            f"{fmtx(r['vs_eager'])} | {fmtx(r['vs_cudnn_bench'])} | {fmtx(r['vs_compile'])} | "
            f"{'PASS' if r['rand_weight_ok'] else 'FAIL'} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_controller(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    by_id = {j["job_id"]: j for j in plan["jobs"]}
    jobs = [by_id[jid] for jid in TARGET_JOBS if jid in by_id]

    jsonl_path = OUT_DIR / "results.jsonl"
    done_results: dict[str, dict] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if not rec.get("contaminated") and not rec.get("error"):
                    done_results[rec["job_id"]] = rec
            except Exception:
                pass

    print(
        f"[{now_str()}] Controller started. Total target jobs={len(jobs)}, "
        f"already done={len(done_results)}, out={OUT_DIR}",
        flush=True,
    )

    for job in jobs:
        jid = job["job_id"]
        if jid in done_results:
            print(f"[{now_str()}] Skip already done: {jid}", flush=True)
            continue

        attempts = 0
        while attempts < 3:
            attempts += 1
            gpu = wait_for_idle_gpu(preferred_order=(2, 3, 0, 1), poll_sec=args.poll_sec, streak_needed=args.streak)
            gpu_idx = gpu["index"]
            env = os.environ.copy()
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
            cache_dir = OUT_DIR / f"inductor_cache_{jid}"
            env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                "--gpu-idx", str(gpu_idx),
                "--rounds", str(args.rounds),
                "--warmup", str(args.warmup),
                "--trials", str(args.trials),
                "--job-json", json.dumps(job),
            ]
            print(f"[{now_str()}] Running {jid} on GPU {gpu_idx} (attempt {attempts})...", flush=True)
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
                dt = time.time() - t0
                if proc.returncode != 0:
                    print(
                        f"[{now_str()}] Worker error for {jid} (rc={proc.returncode}, {dt:.1f}s): "
                        f"{proc.stderr[-600:]}",
                        flush=True,
                    )
                    rec = {"job_id": jid, "error": proc.stderr[-800:], "timestamp": now_str()}
                    with jsonl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    break
                # Last JSON line from stdout
                payload = None
                for line in reversed(proc.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        payload = json.loads(line)
                        break
                if payload is None:
                    raise RuntimeError(f"No JSON output from worker. stdout={proc.stdout[-400:]}")
                if payload.get("contaminated"):
                    print(f"[{now_str()}] Contaminated on GPU {gpu_idx}: {payload.get('reason')}; retrying...", flush=True)
                    time.sleep(15)
                    continue
                with jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                done_results[jid] = payload
                write_summary(list(done_results.values()), OUT_DIR)
                print(
                    f"[{now_str()}] DONE {jid} ({dt:.1f}s) | "
                    f"vs_eager={payload.get('speedup_vs_eager')}x "
                    f"vs_cudnn={payload.get('speedup_vs_cudnn_bench')}x "
                    f"vs_compile={payload.get('speedup_vs_compile')}x "
                    f"randW={payload.get('rand_weight_audit', {}).get('passed')}",
                    flush=True,
                )
                break
            except Exception as e:
                print(f"[{now_str()}] Exception on {jid}: {e}", flush=True)
                traceback.print_exc()
                time.sleep(10)
            finally:
                shutil.rmtree(cache_dir, ignore_errors=True)

    write_summary(list(done_results.values()), OUT_DIR)
    print(f"[{now_str()}] ALL FINISHED. Clean completed={len(done_results)}/{len(jobs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu-idx", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--poll-sec", type=int, default=20)
    ap.add_argument("--streak", type=int, default=3)
    ap.add_argument("--job-json", type=str, default="")
    args = ap.parse_args()

    if args.worker:
        res = run_worker(args.job_json, args.gpu_idx, args.rounds, args.warmup, args.trials)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
