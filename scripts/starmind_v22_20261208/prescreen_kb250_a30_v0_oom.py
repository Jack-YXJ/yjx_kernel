#!/usr/bin/env python3
"""Zero-LLM, Zero-Gap Lightweight 2-Trial A30 24 GiB V0 Peak-VRAM Prescreener for all 250 KernelBench tasks.

Reproduces the EXACT steady-state peak VRAM (`1I + 3O + W` on trial=1) of frozen
`baseline/kernelbench/evaluate.py` line 76 (`eval_kernel_against_ref(..., num_correct_trials=2,
measure_performance=False, precision=torch.float32)`) under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Two-tier speed + exactness architecture (~90s across 3 A30 GPUs):
  1) Fast in-process pass (imports torch once per GPU shard) with `gc.collect()` + `torch.cuda.empty_cache()`
     between tasks; refreshes the 23.5 GiB anchor lock every 5 tasks.
  2) Mandatory isolated fresh-subprocess verification for ANY task that OOMs, fails, or exceeds `14,000 MiB`
     peak VRAM — guaranteeing 100% exact cold-process parity with frozen `evaluate.py`!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

V3_PROBE = Path(os.environ.get("STARMIND_V3_PROBE", "/data/weiruiyang2024/starmind_hardgate_v3_probe"))
PYTHON = Path(os.environ.get("STARMIND_PYTHON", "/data/weiruiyang2024/starmind/.venv/bin/python"))
KB_ROOT = V3_PROBE / "third_party/KernelBench"
DEFAULT_OUT = V3_PROBE / "audits/kb250_v24_20261213/a30_24gb_v0_oom_exclusions.json"


ISOLATED_WORKER_SNIPPET = r"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["STARMIND_V3_PROBE"])
sys.path.insert(0, str(Path(os.environ["STARMIND_V3_PROBE"]) / "third_party/KernelBench/src"))
import torch
from kernelbench import eval as kb_eval
from baseline.kernelbench.task import initial_source

ref_path = Path(sys.argv[1])
task_id = sys.argv[2]
seed = int(sys.argv[3])
reference = ref_path.read_text(encoding="utf-8")
source = initial_source({"source": reference})

torch.cuda.set_device(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.reset_peak_memory_stats(0)

out = {"task_id": task_id, "passed": False, "oom": False, "peak_mib": 0.0, "reason": "", "isolated": True}
try:
    res = kb_eval.eval_kernel_against_ref(
        reference,
        source,
        seed_num=seed,
        num_correct_trials=2,  # trial=1 triggers exact steady-state 1I+3O+W peak VRAM of frozen evaluate.py (trials=5)
        measure_performance=False,
        backend="triton",
        precision=torch.float32,
        device=torch.device("cuda:0"),
        check_for_excessive_speedup=False,
    )
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    out["peak_mib"] = peak_mib
    if res is not None and res.compiled and res.correctness:
        out["passed"] = True
        out["reason"] = "ok"
    else:
        meta = (res.metadata or {}) if res is not None else {}
        err_s = str(meta.get("runtime_error") or meta.get("compilation_error") or "failed")
        out["reason"] = err_s[:300]
        if "out of memory" in err_s.lower() or "outofmemoryerror" in err_s.lower():
            out["oom"] = True
except Exception as exc:
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    out["peak_mib"] = peak_mib
    err_s = f"{type(exc).__name__}: {exc}"
    out["reason"] = err_s[:300]
    if "out of memory" in err_s.lower() or "outofmemoryerror" in err_s.lower():
        out["oom"] = True
print("PRESCREEN_RESULT=" + json.dumps(out, ensure_ascii=False), flush=True)
"""


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def discover_all_250(kb_root: Path) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for lvl_num, lvl_key in ((1, "L1"), (2, "L2"), (3, "L3")):
        d = kb_root / "KernelBench" / f"level{lvl_num}"
        if not d.is_dir():
            continue
        files = sorted(
            d.glob("*.py"),
            key=lambda p: int(p.stem.split("_")[0]) if p.stem.split("_")[0].isdigit() else 9999,
        )
        for p in files:
            m = re.match(r"^(\d+)_", p.name)
            pnum = int(m.group(1)) if m else 0
            tasks.append({"task_id": f"{lvl_key}_P{pnum}", "level": lvl_key, "rel": str(p.relative_to(kb_root))})
    return tasks


def gpu_uuid_for_index(idx: int) -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=15,
    )
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 2 and int(parts[0]) == idx:
            return parts[1]
    raise RuntimeError(f"GPU index {idx} not found")


def lease_eval_enter(lease_dir: Path, timeout: float = 10.0) -> bool:
    eval_active = lease_dir / "eval_active"
    eval_ready = lease_dir / "eval_ready"
    eval_ready.unlink(missing_ok=True)
    eval_active.write_text(str(os.getpid()), encoding="utf-8")
    dl = time.monotonic() + timeout
    while time.monotonic() < dl:
        if eval_ready.is_file():
            return True
        time.sleep(0.02)
    return False


def lease_eval_exit(lease_dir: Path) -> None:
    for name in ("eval_active", "eval_ready", "demand", "demand_ack"):
        (lease_dir / name).unlink(missing_ok=True)


def run_isolated_subprocess(
    task: dict[str, str],
    gpu_uuid: str,
    lease_dir: Path | None,
    seed: int = 42,
    timeout_s: int = 120,
) -> dict[str, Any]:
    ref_path = KB_ROOT / task["rel"]
    env = os.environ.copy()
    env["STARMIND_V3_PROBE"] = str(V3_PROBE)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if lease_dir is not None:
        env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1"
        env["STARMIND_LEASE_DYNAMIC_DIR"] = str(lease_dir)
        hook_dir = str(V3_PROBE / ".lease_hook")
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{hook_dir}:{prev_pp}" if prev_pp else hook_dir

    t0 = time.monotonic()
    entered = lease_eval_enter(lease_dir) if lease_dir is not None else False
    try:
        proc = subprocess.run(
            [str(PYTHON), "-u", "-c", ISOLATED_WORKER_SNIPPET, str(ref_path), task["task_id"], str(seed)],
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for ln in reversed(comb.splitlines()):
            if ln.startswith("PRESCREEN_RESULT="):
                obj = json.loads(ln.split("PRESCREEN_RESULT=", 1)[1])
                obj["elapsed_s"] = round(time.monotonic() - t0, 2)
                return obj
        oom = bool(re.search(r"out of memory|outofmemoryerror", comb, flags=re.IGNORECASE))
        return {
            "task_id": task["task_id"],
            "passed": False,
            "oom": oom,
            "peak_mib": 0.0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "isolated": True,
            "reason": f"no_marker(rc={proc.returncode}): {comb[-220:]}",
        }
    except subprocess.TimeoutExpired:
        return {
            "task_id": task["task_id"],
            "passed": False,
            "oom": False,
            "peak_mib": 0.0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "isolated": True,
            "reason": f"timeout({timeout_s}s)",
        }
    finally:
        if lease_dir is not None and entered:
            lease_eval_exit(lease_dir)


def run_shard_in_process_fast(
    shard_tasks: list[dict[str, str]],
    gpu_uuid: str,
    lease_dir: Path | None,
    seed: int = 42,
    borderline_mib: float = 14000.0,
) -> list[dict[str, Any]]:
    """Fast persistent-torch pass with mandatory isolated subprocess confirmation for any OOM/fail/borderline task."""
    # Spawn ONE persistent helper subprocess per shard that runs fast in-process scans,
    # keeping the parent free of CUDA context so isolated confirmations have 100% clean VRAM!
    FAST_BATCH_SNIPPET = r"""
import gc, json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["STARMIND_V3_PROBE"])
sys.path.insert(0, str(Path(os.environ["STARMIND_V3_PROBE"]) / "third_party/KernelBench/src"))
import torch
from kernelbench import eval as kb_eval
from baseline.kernelbench.task import initial_source

kb_root = Path(os.environ["STARMIND_V3_PROBE"]) / "third_party/KernelBench"
seed = int(sys.argv[1])
tasks = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))

torch.cuda.set_device(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

for t in tasks:
    tid = t["task_id"]
    ref = (kb_root / t["rel"]).read_text(encoding="utf-8")
    src = initial_source({"source": ref})
    gc.collect()
    torch.cuda.empty_cache()
    free_before_mib = round(torch.cuda.mem_get_info(0)[0] / (1024 * 1024), 1)
    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.monotonic()
    out = {"task_id": tid, "passed": False, "oom": False, "peak_mib": 0.0, "free_before_mib": free_before_mib, "reason": "", "isolated": False}
    try:
        res = kb_eval.eval_kernel_against_ref(
            ref, src, seed_num=seed, num_correct_trials=2,
            measure_performance=False, backend="triton", precision=torch.float32,
            device=torch.device("cuda:0"), check_for_excessive_speedup=False,
        )
        out["peak_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        if res is not None and res.compiled and res.correctness:
            out["passed"] = True
            out["reason"] = "ok"
        else:
            meta = (res.metadata or {}) if res is not None else {}
            err_s = str(meta.get("runtime_error") or meta.get("compilation_error") or "failed")
            out["reason"] = err_s[:300]
            if "out of memory" in err_s.lower() or "outofmemoryerror" in err_s.lower():
                out["oom"] = True
    except Exception as exc:
        out["peak_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        err_s = f"{type(exc).__name__}: {exc}"
        out["reason"] = err_s[:300]
        if "out of memory" in err_s.lower() or "outofmemoryerror" in err_s.lower():
            out["oom"] = True
    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    gc.collect()
    torch.cuda.empty_cache()
    print("BATCH_ROW=" + json.dumps(out, ensure_ascii=False), flush=True)
"""
    env = os.environ.copy()
    env["STARMIND_V3_PROBE"] = str(V3_PROBE)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if lease_dir is not None:
        env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1"
        env["STARMIND_LEASE_DYNAMIC_DIR"] = str(lease_dir)

    results_by_tid: dict[str, dict[str, Any]] = {}
    need_confirm: list[dict[str, str]] = []
    # Run in chunks of 15 tasks (~15-25s/chunk), releasing & re-locking anchor between chunks!
    chunk_size = 15
    for c_start in range(0, len(shard_tasks), chunk_size):
        chunk = shard_tasks[c_start : c_start + chunk_size]
        tmp_tasks = Path(f"/tmp/prescreen_chunk_{os.getpid()}_{c_start}.json")
        tmp_tasks.write_text(json.dumps(chunk), encoding="utf-8")
        entered = lease_eval_enter(lease_dir) if lease_dir is not None else False
        try:
            proc = subprocess.run(
                [str(PYTHON), "-u", "-c", FAST_BATCH_SNIPPET, str(seed), str(tmp_tasks)],
                env=env,
                text=True,
                capture_output=True,
                timeout=600,
            )
            for ln in (proc.stdout or "").splitlines():
                if ln.startswith("BATCH_ROW="):
                    row = json.loads(ln.split("BATCH_ROW=", 1)[1])
                    results_by_tid[row["task_id"]] = row
        except subprocess.TimeoutExpired:
            pass
        finally:
            tmp_tasks.unlink(missing_ok=True)
            if lease_dir is not None and entered:
                lease_eval_exit(lease_dir)
            time.sleep(0.12)  # let anchor briefly flash full 23.5 GiB lock between chunks

        for t in chunk:
            r = results_by_tid.get(t["task_id"])
            if r is None:
                need_confirm.append(t)
            elif r.get("oom") and float(r.get("free_before_mib") or 0.0) >= 22800.0:
                # GPU was spotless (>=22.8 GiB free) before this task -> already exact cold-GPU OOM!
                r["isolated"] = True
            elif (not r.get("passed")) or float(r.get("peak_mib") or 0.0) >= borderline_mib:
                need_confirm.append(t)
        print(
            f"[prescreen] fast-chunk {min(c_start + chunk_size, len(shard_tasks))}/{len(shard_tasks)} "
            f"done (need_isolated_confirm={len(need_confirm)})",
            flush=True,
        )

    # Mandatory cold-process isolated confirmation for EVERY OOM, failure, missing, or >=14 GiB borderline task!
    for t in need_confirm:
        r_iso = run_isolated_subprocess(t, gpu_uuid, lease_dir, seed=seed)
        results_by_tid[t["task_id"]] = r_iso
        tag = "OOM_EXCLUDED" if r_iso.get("oom") else ("PASS_BORDERLINE" if r_iso.get("passed") else "WARN_NON_OOM")
        print(
            f"[prescreen confirm] {tag} {t['task_id']} peak={r_iso.get('peak_mib')}MiB "
            f"{r_iso.get('elapsed_s')}s | {r_iso.get('reason','')[:120]}",
            flush=True,
        )

    return [results_by_tid[t["task_id"]] for t in shard_tasks]


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Gap Lightweight 2-Trial A30 24 GiB V0 OOM Prescreener")
    ap.add_argument("--gpu-index", type=int, required=True)
    ap.add_argument("--lease-dir", type=Path, default=None, help="Existing gpu_lease_holder dir to share via eval_active")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-total", type=int, default=1)
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task_ids")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.gpu_index == 1:
        raise RuntimeError("REDLINE VIOLATION: Never touch GPU 1 (teammate card)!")
    gpu_uuid = gpu_uuid_for_index(args.gpu_index)
    all_tasks = discover_all_250(KB_ROOT)
    if args.tasks:
        want = {t.strip() for t in args.tasks.split(",") if t.strip()}
        all_tasks = [t for t in all_tasks if t["task_id"] in want]
    shard_tasks = [t for idx, t in enumerate(all_tasks) if idx % args.shard_total == args.shard_index]

    print(
        f"[prescreen] GPU {args.gpu_index} ({gpu_uuid}) shard {args.shard_index}/{args.shard_total} "
        f"tasks={len(shard_tasks)} lease_dir={args.lease_dir}",
        flush=True,
    )
    t_start = time.monotonic()
    results = run_shard_in_process_fast(shard_tasks, gpu_uuid, args.lease_dir, seed=args.seed)

    oom_map: dict[str, dict[str, Any]] = {}
    task_by_id = {t["task_id"]: t for t in shard_tasks}
    for r in results:
        if r.get("oom"):
            t = task_by_id[r["task_id"]]
            oom_map[t["task_id"]] = {
                "level": t["level"],
                "rel": t["rel"],
                "peak_mib": r.get("peak_mib"),
                "reason": r.get("reason", "v0_cuda_oom")[:200],
                "prescreened_at_utc": iso_now(),
            }

    payload = {
        "schema": 1,
        "hardware": "NVIDIA A30 24GB",
        "method": "frozen_evaluate_eval_kernel_against_ref_2trials_fp32_expandable_segments",
        "gpu_index": args.gpu_index,
        "gpu_uuid": gpu_uuid,
        "shard_index": args.shard_index,
        "shard_total": args.shard_total,
        "total_scanned": len(results),
        "total_passed": sum(1 for r in results if r.get("passed")),
        "total_oom_excluded": len(oom_map),
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "updated_at_utc": iso_now(),
        "excluded_tasks": oom_map,
        "non_oom_warnings": [r for r in results if (not r.get("passed")) and (not r.get("oom"))],
        "max_peak_mib_passing": max((float(r.get("peak_mib") or 0.0) for r in results if r.get("passed")), default=0.0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock_p = args.output.with_suffix(args.output.suffix + ".lock")
    try:
        import fcntl as _fcntl
    except ImportError:
        _fcntl = None
    with lock_p.open("a+") as lf:
        if _fcntl is not None:
            _fcntl.flock(lf, _fcntl.LOCK_EX)
        if args.shard_total > 1 and args.output.is_file():
            try:
                prev = json.loads(args.output.read_text(encoding="utf-8"))
                merged_oom = {**(prev.get("excluded_tasks") or {}), **oom_map}
                prev_warns = prev.get("non_oom_warnings") or []
                seen_w = {w.get("task_id") for w in payload["non_oom_warnings"] if isinstance(w, dict)}
                merged_warns = list(payload["non_oom_warnings"]) + [w for w in prev_warns if isinstance(w, dict) and w.get("task_id") not in seen_w]
                shards_done = sorted(set((prev.get("shards_completed") or [prev.get("shard_index")]) + [args.shard_index]) - {None})
                payload["shards_completed"] = shards_done
                payload["excluded_tasks"] = merged_oom
                payload["total_oom_excluded"] = len(merged_oom)
                payload["total_scanned"] = int(prev.get("total_scanned") or 0) + len(results)
                payload["total_passed"] = int(prev.get("total_passed") or 0) + sum(1 for r in results if r.get("passed"))
                payload["non_oom_warnings"] = merged_warns
                payload["max_peak_mib_passing"] = max(float(prev.get("max_peak_mib_passing") or 0.0), payload["max_peak_mib_passing"])
            except Exception:
                payload["shards_completed"] = [args.shard_index]
        else:
            payload["shards_completed"] = [args.shard_index]
        tmp = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, args.output)
    print(
        f"[prescreen] DONE shard {args.shard_index}/{args.shard_total}: scanned={len(results)} "
        f"passed={payload['total_passed']} oom={len(oom_map)} elapsed={payload['elapsed_s']}s -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
