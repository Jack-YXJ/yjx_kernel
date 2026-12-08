#!/usr/bin/env python3
"""Time the unchanged Swish reference with the pinned KernelBench CUDA-event function."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

parser = argparse.ArgumentParser(description="原版 Swish 耗时测量")
parser.add_argument("--gpu", type=int, required=True, help="nvidia-smi 中的 GPU 编号")
parser.add_argument("--check-only", action="store_true", help="只检查来源和导入，不运行 GPU 计算")
args = parser.parse_args()
root = Path(__file__).resolve().parent
kb = Path("/data/weiruiyang2024/starmind/third_party/KernelBench")
reference = kb / "KernelBench/level1/25_Swish.py"
timing_source = kb / "src/kernelbench/timing.py"
expected_commit = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"

def query(*flags):
    return subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), *flags],
                                   text=True, stderr=subprocess.STDOUT, timeout=10).strip()

def process_ids():
    text = query("--query-compute-apps=pid", "--format=csv,noheader,nounits")
    return {int(line.strip()) for line in text.splitlines() if line.strip()}

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

try:
    commit = subprocess.check_output(["git", "-C", str(kb), "rev-parse", "HEAD"],
                                     text=True, timeout=10).strip()
    if commit != expected_commit:
        raise RuntimeError("KernelBench 版本已变化，请先核对。")
    for path in (reference, timing_source):
        committed = subprocess.check_output(
            ["git", "-C", str(kb), "show", "HEAD:" + path.relative_to(kb).as_posix()], timeout=10)
        if path.read_bytes() != committed:
            raise RuntimeError(f"{path.name} 与固定版本不一致，请先核对。")
    row = next(csv.reader([query(
        "--query-gpu=uuid,name,memory.free,utilization.gpu", "--format=csv,noheader,nounits")]))
    uuid, gpu_name, free_mib, utilization = [value.strip() for value in row]
    busy = process_ids()
    if busy or float(utilization) != 0:
        raise RuntimeError(f"GPU {args.gpu} 当前有占用或计算活动，请稍后再试。进程：{sorted(busy)}")
except Exception as exc:
    raise SystemExit(f"尚未测量 Swish：{exc}")

os.environ["CUDA_VISIBLE_DEVICES"] = uuid
import torch

# Import the unchanged timing.py directly. The package __init__ also imports
# unrelated API clients; this reference-only measurement does not need them.
timing = load_module("fixed_kernelbench_timing", timing_source)
original = load_module("swish_original", reference)
if args.check_only:
    print("检查通过：原题、官方计时源码和依赖可用；未执行 GPU 计算。")
    raise SystemExit(0)

run_dir = root / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-timing-pid{os.getpid()}")
run_dir.mkdir(parents=True, exist_ok=False)
record = {
    "step": "reference_timing_only", "status": "started",
    "time": datetime.now().astimezone().isoformat(), "gpu_index": args.gpu,
    "gpu_uuid": uuid, "gpu_name": gpu_name, "free_mib_before": float(free_mib),
    "reference_path": str(reference),
    "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
    "timing_source_path": str(timing_source),
    "timing_source_sha256": hashlib.sha256(timing_source.read_bytes()).hexdigest(),
    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "kernelbench_commit": commit, "python": sys.executable,
    "torch": torch.__version__, "torch_cuda": torch.version.cuda,
    "seed": 42, "precision": "fp32", "execution": "pytorch_eager",
    "timing_function": "time_execution_with_cuda_event",
    "num_warmup": 3, "num_trials": 100, "discard_first": 1,
    "output_lifetime": "discard each forward output before next call; callable returns None",
    "cache_policy": "unchanged KernelBench CUDA-event clear_l2_cache",
    "candidate_correctness_test_performed": False,
    "profiling_ncu_performed": False,
    "interference_check": "compute process IDs before, during (1s polling), and after",
}
stop = threading.Event()
foreign_pids = set()
monitor_errors = []

def check_contenders():
    try:
        foreign_pids.update(process_ids() - {os.getpid()})
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if message not in monitor_errors:
            monitor_errors.append(message)

def monitor():
    while not stop.is_set():
        check_contenders()
        if stop.wait(1.0):
            break

worker = threading.Thread(target=monitor, daemon=True)
exit_code = 0
try:
    # Recheck after imports, immediately before allocating the large input.
    if process_ids():
        raise RuntimeError("GPU 出现了其他计算进程，本次停止。")
    worker.start()
    print(f"GPU {args.gpu}：{gpu_name}。正在准备官方原题输入。", flush=True)
    device = torch.device("cuda:0")
    with torch.no_grad():
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        inputs = original.get_inputs()
        inputs = [x.to(device=device, dtype=torch.float32) if isinstance(x, torch.Tensor) else x
                  for x in inputs]
        torch.manual_seed(42)
        model = original.Model(*original.get_init_inputs()).to(device=device, dtype=torch.float32)
        torch.cuda.synchronize(device)
        record["input_shape"] = list(inputs[0].shape)

        def forward_and_release(*values):
            # Complete the original forward, but do not keep its 6-GiB output
            # alive into the next trial. No output values or math are changed.
            model(*values)

        print("预热 3 次；随后采集 101 次耗时，丢弃首个，保留 100 个样本。", flush=True)
        print("官方日志中的 [Profiling] 此处只是计时标签，本次不调用 ncu。", flush=True)
        elapsed = timing.time_execution_with_cuda_event(
            forward_and_release, inputs, num_warmup=3, num_trials=100,
            discard_first=1, verbose=False, device=device)
        if len(elapsed) != 100 or not all(math.isfinite(x) and x > 0 for x in elapsed):
            raise RuntimeError("计时结果不完整或含无效值。")
        stats = timing.get_timing_stats(elapsed, device=device)
        record.update({
            "status": "timing_completed", "timing_samples_ms": elapsed,
            "timing_stats_ms": stats,
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
        })
except Exception as exc:
    record.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
    exit_code = 1
finally:
    stop.set()
    if worker.ident is not None:
        worker.join()
    check_contenders()
    record["observed_foreign_compute_pids"] = sorted(foreign_pids)
    record["interference_check_errors"] = monitor_errors
    if record["status"] == "timing_completed" and (foreign_pids or monitor_errors):
        record["status"] = "timing_invalid_interference_or_unknown"
        exit_code = 1
    result = run_dir / "reference_timing.json"
    result.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if record["status"] == "timing_completed":
    stats = record["timing_stats_ms"]
    print(f"原版 Swish 平均耗时：{stats['mean']} 毫秒")
    print(f"最短 / 最长：{stats['min']} / {stats['max']} 毫秒；标准差：{stats['std']} 毫秒")
    print(f"有效样本：{stats['num_trials']}；PyTorch 分配显存峰值：{record['peak_torch_allocated_bytes']/1024**3:.2f} GiB")
    print("未在检查时检测到其他计算进程；这不是 GPU 预约，也不证明没有短暂干扰。")
    print("这是原版参考耗时，还没有优化候选、加速比或迁移收益。")
else:
    print("本次未得到可用的参考耗时：", record.get("error", record["status"]), file=sys.stderr)
    if foreign_pids:
        print("检测到其他计算进程：", sorted(foreign_pids), file=sys.stderr)
    if monitor_errors:
        print("占用检查未完成：", monitor_errors, file=sys.stderr)
print(f"本次记录：{result}")
raise SystemExit(exit_code)

