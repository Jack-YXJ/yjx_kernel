#!/usr/bin/env python3
"""Run the unchanged KernelBench Swish reference once. No timing or candidate evaluation."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description="原版 Swish 单次运行检查")
parser.add_argument("--gpu", type=int, required=True, help="nvidia-smi 中的 GPU 编号")
args = parser.parse_args()
root = Path(__file__).resolve().parent
reference = Path("/data/weiruiyang2024/starmind/third_party/KernelBench/KernelBench/level1/25_Swish.py")
kb = reference.parents[2]
expected_commit = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"

def query(*flags):
    return subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), *flags],
                                   text=True, stderr=subprocess.STDOUT, timeout=10).strip()

try:
    commit = subprocess.check_output(["git", "-C", str(kb), "rev-parse", "HEAD"],
                                     text=True, timeout=10).strip()
    if commit != expected_commit:
        raise RuntimeError("KernelBench 版本已变化，请先核对。")
    source = reference.read_bytes()
    committed = subprocess.check_output(
        ["git", "-C", str(kb), "show", "HEAD:KernelBench/level1/25_Swish.py"], timeout=10)
    if source != committed:
        raise RuntimeError("原题文件有未提交修改，请先核对。")
    row = next(csv.reader([query(
        "--query-gpu=uuid,name,memory.free,utilization.gpu", "--format=csv,noheader,nounits")]))
    uuid, gpu_name, free_mib, utilization = [value.strip() for value in row]
    processes = query("--query-compute-apps=pid", "--format=csv,noheader,nounits")
    if processes:
        raise RuntimeError(f"GPU {args.gpu} 已有计算进程（{processes}），本次停止。")
    if float(utilization) != 0:
        raise RuntimeError(f"GPU {args.gpu} 当前有计算活动，本次停止。")
except Exception as exc:
    raise SystemExit(f"尚未运行 Swish：{exc}")

# Resolve the physical GPU by UUID before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = uuid
import torch

run_dir = root / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-pid{os.getpid()}")
run_dir.mkdir(parents=True, exist_ok=False)
record = {
    "step": "reference_execution_only", "status": "started",
    "time": datetime.now().astimezone().isoformat(), "gpu_index": args.gpu,
    "gpu_uuid": uuid, "gpu_name": gpu_name, "free_mib_before": float(free_mib),
    "reference_path": str(reference), "reference_sha256": hashlib.sha256(source).hexdigest(),
    "kernelbench_commit": commit, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "python": sys.executable, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
    "seed": 42, "timing_performed": False, "candidate_correctness_test_performed": False,
}
exit_code = 0
try:
    spec = importlib.util.spec_from_file_location("swish_original", reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"使用 GPU {args.gpu}：{gpu_name}，当前可用显存 {float(free_mib)/1024:.2f} GiB。", flush=True)
    print("正在按原题尺寸运行一次 Swish；不调用大模型，不修改题目。", flush=True)
    device = torch.device("cuda:0")
    with torch.no_grad():
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(42)
        inputs = module.get_inputs()
        inputs = [x.to(device=device, dtype=torch.float32) if isinstance(x, torch.Tensor) else x
                  for x in inputs]
        torch.manual_seed(42)
        model = module.Model(*module.get_init_inputs()).to(device=device, dtype=torch.float32)
        output = model(*inputs)
        torch.cuda.synchronize(device)
        record.update({
            "status": "reference_execution_completed",
            "input_shape": list(inputs[0].shape), "input_dtype": str(inputs[0].dtype),
            "output_shape": list(output.shape), "output_dtype": str(output.dtype),
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
        })
        print(f"输入：{record['input_shape']}，{record['input_dtype']}")
        print(f"输出：{record['output_shape']}，{record['output_dtype']}")
        print(f"本进程 PyTorch 分配显存峰值：{record['peak_torch_allocated_bytes']/1024**3:.2f} GiB。")
        print("原版运行完成。尚未计时，也没有检验任何优化候选。")
except Exception as exc:
    record.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
    print(f"本次未完成：{type(exc).__name__}: {exc}", file=sys.stderr)
    exit_code = 1
finally:
    result = run_dir / "reference_once.json"
    result.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"本次记录：{result}")
raise SystemExit(exit_code)

