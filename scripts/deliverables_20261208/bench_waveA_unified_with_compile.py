#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Unified Single-GPU (100% idle) Benchmark:
PyTorch Eager vs torch.compile(Inductor default) vs all 14 passing Wave A Triton winners.
Enforces allow_tf32=False, 64 MiB L2 flush per trial, CUDA Event timing, and logs live SM clocks.
"""
from __future__ import annotations
import importlib.util, json, os, statistics, subprocess, sys, time, traceback
from pathlib import Path
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

GPU_INDEX = int(os.environ.get("BENCH_GPU_INDEX", "0"))
GPU_UUID_MAP = {
    0: "GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837",
    1: "GPU-afb049b5-c629-286e-b2bf-ffb431b50d3a",
    2: "GPU-9efc55a7-818a-3544-1f7a-a76450caa643",
    3: "GPU-145f951f-2434-de83-9256-25e8da97622f",
}
TARGET_UUID = GPU_UUID_MAP[GPU_INDEX]

ROOFLINE_A30_1440 = {
    "L1_P40": {"bound": "MEM", "min_bytes_gb": 0.5369, "flops_g": 0.671,  "roofline_ms": 0.5754},
    "L1_P44": {"bound": "MEM", "min_bytes_gb": 4.2950, "flops_g": 4.295,  "roofline_ms": 4.6034},
    "L1_P47": {"bound": "MEM", "min_bytes_gb": 8.5899, "flops_g": 2.147,  "roofline_ms": 9.2068},
    "L1_P48": {"bound": "MEM", "min_bytes_gb": 8.5899, "flops_g": 2.147,  "roofline_ms": 9.2068},
    "L1_P88": {"bound": "MEM", "min_bytes_gb": 0.5369, "flops_g": 1.074,  "roofline_ms": 0.5754},
    "L2_P99": {"bound": "COMPUTE", "min_bytes_gb": 0.3355, "flops_g": 137.44, "roofline_ms": 13.3177},
}


def query_gpu_state(idx: int) -> dict:
    out = subprocess.check_output(
        f"nvidia-smi -i {idx} --query-gpu=index,uuid,clocks.current.sm,clocks.max.sm,clocks.current.memory,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits",
        shell=True, text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    apps = subprocess.check_output(
        f"nvidia-smi -i {idx} --query-compute-apps=pid,used_memory --format=csv,noheader,nounits",
        shell=True, text=True,
    ).strip()
    return {
        "index": int(parts[0]),
        "uuid": parts[1],
        "sm_mhz": int(parts[2]),
        "max_sm_mhz": int(parts[3]),
        "mem_mhz": int(parts[4]),
        "mem_used_mib": int(parts[5]),
        "util_pct": int(parts[6]),
        "power_w": float(parts[7]),
        "temp_c": int(parts[8]),
        "compute_apps": [a for a in apps.splitlines() if a.strip()],
    }


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def to_cuda(x):
    if isinstance(x, torch.Tensor):
        return x.cuda()
    if isinstance(x, (list, tuple)):
        return type(x)(to_cuda(v) for v in x)
    return x


def sync_weights(ref_model, cand_model):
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


def quantiles(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)

    def pct(p):
        idx = (n - 1) * p
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return {
        "p10_ms": round(pct(0.10), 4),
        "median_ms": round(statistics.median(s), 4),
        "mean_ms": round(statistics.mean(s), 4),
        "p90_ms": round(pct(0.90), 4),
        "trials": n,
    }


WARMUP_DEFAULT = int(os.environ.get("BENCH_WARMUP", "10"))
TRIALS_DEFAULT = int(os.environ.get("BENCH_TRIALS", "100"))
MIN_SM_MHZ = int(os.environ.get("BENCH_MIN_SM_MHZ", "0"))  # Set e.g. 1350 to reject 930 MHz clock-locked GPUs


def bench_fn(fn, inputs, l2_buf, warmup=WARMUP_DEFAULT, trials=TRIALS_DEFAULT) -> tuple[dict, int]:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*inputs)
        torch.cuda.synchronize()
        times = []
        sm_sample = None
        for t in range(trials):
            l2_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = fn(*inputs)
            e.record()
            torch.cuda.synchronize()
            times.append(float(s.elapsed_time(e)))
            if t == trials // 2:
                sm_sample = query_gpu_state(GPU_INDEX)["sm_mhz"]
        return quantiles(times), sm_sample


def main():
    st0 = query_gpu_state(GPU_INDEX)
    print("PRE-CHECK GPU STATE:", json.dumps(st0), flush=True)
    if st0["compute_apps"] or st0["mem_used_mib"] > 500:
        raise RuntimeError(f"GPU {GPU_INDEX} is NOT idle! {st0}")

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # 64 MiB L2 flush buffer (same as strict_universal_final_eval.py: 16 * 1024 * 1024 int32)
    l2_buf = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device="cuda")

    # Heavy FP32 GEMM probe to verify live SM boost clock under 100% compute load
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
    for _ in range(10):
        c = a @ b
    for _ in range(30):
        c = a @ b
    st_load = query_gpu_state(GPU_INDEX)
    torch.cuda.synchronize()
    del a, b, c
    torch.cuda.empty_cache()
    print("UNDER-GEMM-LOAD GPU STATE:", json.dumps(st_load), flush=True)
    if MIN_SM_MHZ > 0 and st_load["sm_mhz"] < MIN_SM_MHZ:
        raise RuntimeError(
            f"GPU {GPU_INDEX} SM clock {st_load['sm_mhz']} MHz < required BENCH_MIN_SM_MHZ={MIN_SM_MHZ} MHz (clock-locked guard triggered)"
        )

    manifest_path = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/waveA_3arm_ablation_20261208/waveA_3arm_manifest.json")
    manifest = json.loads(manifest_path.read_text())

    by_task = {}
    for jid, j in sorted(manifest["jobs"].items()):
        tid = j["task_id"]
        by_task.setdefault(tid, []).append((jid, j))

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu_index": GPU_INDEX,
        "gpu_uuid": TARGET_UUID,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "allow_tf32": False,
        "l2_flush_mib": 64,
        "warmup": WARMUP_DEFAULT,
        "trials": TRIALS_DEFAULT,
        "min_sm_mhz_guard": MIN_SM_MHZ,
        "pre_state": st0,
        "under_gemm_load_state": st_load,
        "tasks": {},
    }

    for tid in sorted(by_task.keys()):
        print(f"\n=== BENCHMARKING {tid} ===", flush=True)
        jobs = by_task[tid]
        ref_path = Path(jobs[0][1]["run_dir"]) / tid / "reference.py"
        ref_mod = load_module(ref_path, f"ref_{tid}")

        torch.manual_seed(1042)
        torch.cuda.manual_seed_all(1042)
        init_inputs = ref_mod.get_init_inputs()
        ref_model = ref_mod.Model(*init_inputs).cuda().eval()
        inputs = to_cuda(ref_mod.get_inputs())

        with torch.no_grad():
            ref_out = ref_model(*inputs).detach().clone()

        eager_stats, eager_sm = bench_fn(ref_model, inputs, l2_buf)
        print(
            f"  Eager:         median={eager_stats['median_ms']:.4f} ms "
            f"(p10={eager_stats['p10_ms']:.4f}, p90={eager_stats['p90_ms']:.4f}) sm={eager_sm} MHz",
            flush=True,
        )

        # torch.compile (Inductor, default)
        torch._dynamo.reset()
        compile_res = {}
        try:
            compiled_model = torch.compile(ref_model, backend="inductor", mode="default")
            with torch.no_grad():
                comp_out = compiled_model(*inputs)
                comp_diff = float((comp_out - ref_out).abs().max().item())
            comp_stats, comp_sm = bench_fn(compiled_model, inputs, l2_buf)
            compile_res = {
                "ok": True,
                "mode": "default",
                **comp_stats,
                "sm_mhz": comp_sm,
                "max_abs_diff": comp_diff,
                "speedup_vs_eager": round(eager_stats["median_ms"] / comp_stats["median_ms"], 4),
            }
            print(
                f"  torch.compile: median={comp_stats['median_ms']:.4f} ms "
                f"(p10={comp_stats['p10_ms']:.4f}, p90={comp_stats['p90_ms']:.4f}) "
                f"vsEager={compile_res['speedup_vs_eager']:.4f}x diff={comp_diff:.2e} sm={comp_sm} MHz",
                flush=True,
            )
            del compiled_model, comp_out
        except Exception as exc:
            compile_res = {"ok": False, "error": str(exc)}
            print(f"  torch.compile FAILED: {exc}", flush=True)
        torch._dynamo.reset()
        torch.cuda.empty_cache()

        task_rec = {
            "task_id": tid,
            "roofline_spec_1440": ROOFLINE_A30_1440[tid],
            "eager": {**eager_stats, "sm_mhz": eager_sm},
            "torch_compile_default": compile_res,
            "candidates": {},
        }

        for jid, j in sorted(jobs, key=lambda x: x[1]["arm"]):
            arm = j["arm"]
            a = j.get("audit") or {}
            u = a.get("universal_final_stripped") or {}
            if not u.get("all_pass"):
                continue
            cand_path = Path(j["run_dir"]) / tid / "strict_waveA_audit" / "promoted_kernel.py"
            if not cand_path.exists():
                print(f"  MISSING {arm}: {cand_path}", flush=True)
                continue
            try:
                cand_mod = load_module(cand_path, f"cand_{tid}_{arm}")
                cand_cls = getattr(cand_mod, "ModelNew", None) or getattr(cand_mod, "Model", None)
                cand_model = cand_cls(*init_inputs).cuda().eval()
                n_w = sync_weights(ref_model, cand_model)
                with torch.no_grad():
                    cand_out = cand_model(*inputs)
                    max_diff = float((cand_out - ref_out).abs().max().item())
                cand_stats, cand_sm = bench_fn(cand_model, inputs, l2_buf)
                sp_eager = round(eager_stats["median_ms"] / cand_stats["median_ms"], 4)
                sp_comp = round(compile_res["median_ms"] / cand_stats["median_ms"], 4) if compile_res.get("ok") else None
                rl_1440 = ROOFLINE_A30_1440[tid]["roofline_ms"]
                rl_pct_1440 = round(rl_1440 / cand_stats["median_ms"] * 100.0, 2)
                if ROOFLINE_A30_1440[tid]["bound"] == "COMPUTE" and cand_sm:
                    rl_actual_ms = rl_1440 * (1440.0 / float(cand_sm))
                    rl_pct_actual = round(rl_actual_ms / cand_stats["median_ms"] * 100.0, 2)
                else:
                    rl_pct_actual = rl_pct_1440
                task_rec["candidates"][arm] = {
                    "job_id": jid,
                    "kernel_path": str(cand_path),
                    "weights_synced": n_w,
                    **cand_stats,
                    "sm_mhz": cand_sm,
                    "max_abs_diff": max_diff,
                    "speedup_vs_eager": sp_eager,
                    "speedup_vs_compile": sp_comp,
                    "roofline_pct_1440": rl_pct_1440,
                    "roofline_pct_actual_clock": rl_pct_actual,
                    "hg32_compliant": (a.get("hg32_stress") or {}).get("hg32_compliant"),
                }
                print(
                    f"  {arm:10s}:   median={cand_stats['median_ms']:.4f} ms "
                    f"(p10={cand_stats['p10_ms']:.4f}, p90={cand_stats['p90_ms']:.4f}) "
                    f"vsEager={sp_eager:.4f}x vsCompile={sp_comp:.4f}x "
                    f"RL1440={rl_pct_1440:.2f}% RLact={rl_pct_actual:.2f}% diff={max_diff:.2e} sm={cand_sm}",
                    flush=True,
                )
                del cand_model, cand_out
            except Exception as exc:
                task_rec["candidates"][arm] = {"ok": False, "error": str(exc), "trace": traceback.format_exc()[-500:]}
                print(f"  {arm:10s} FAILED: {exc}", flush=True)
            torch.cuda.empty_cache()

        results["tasks"][tid] = task_rec
        del ref_model, inputs, ref_out
        torch.cuda.empty_cache()

    out_path = Path(
        f"/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/waveA_3arm_ablation_20261208/"
        f"waveA_gpu{GPU_INDEX}_unified_with_compile_20261208.json"
    )
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
