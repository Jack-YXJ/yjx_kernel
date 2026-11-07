"""沿官方五次正确性与 CUDA-event 计时；失败候选不测 reference。"""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

from baseline.config import digest, read_json


def correctness_passed(result, passed):
    """只使用官方次数；提前异常没有可靠计数时保留未知。"""
    if passed:
        return 5
    trials = (result.metadata or {}).get("correctness_trials", "") if result is not None else ""
    match = re.fullmatch(r"\((\d+) / 5\)", str(trials))
    return int(match[1]) if match and 0 <= int(match[1]) <= 5 else None


def candidate_failure_reason(result):
    metadata = result.metadata or {}
    if (not result.compiled
            or metadata.get("runtime_error_name") == "triton.compiler.errors.CompilationError"):
        return "candidate_compilation_error"
    if metadata.get("runtime_error") is not None or metadata.get("runtime_error_name"):
        return "candidate_runtime_error"
    return "candidate_correctness_failed"


def evaluate(directory: Path, *, correctness_only=False, measure_reference=True):
    import torch
    from kernelbench import eval as kb_eval, timing
    from baseline.kernelbench.task import construct_candidate

    contract = read_json(directory / "kernelbench_task.json")
    source = (directory / "kernel.py").read_text(encoding="utf-8")
    reference = (directory / "reference.py").read_text(encoding="utf-8")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = kb_eval.eval_kernel_against_ref(reference, source,
        seed_num=contract["seed"], num_correct_trials=5,
        measure_performance=False, backend="triton", precision=torch.float32,
        device=torch.device("cuda:0"), check_for_excessive_speedup=False)
    if result is None:
        raise RuntimeError("KernelBench evaluation did not return a verdict")
    passed = result.compiled and result.correctness
    reason = None if passed else candidate_failure_reason(result)
    value = {"all_pass": bool(passed), "correct": bool(passed),
             "correctness_total": 5, "correctness_passed": correctness_passed(result, passed),
             "task_id": contract["task_id"], "candidate_sha256": digest(source.encode()),
             "contract": contract, "metadata": json.loads(json.dumps(result.model_dump(), default=str)),
             "latency_us_by_shape": {}, "latency_us_geomean": None,
             "reason": reason, "failures": [reason] if reason else []}
    if not passed or correctness_only:
        return value
    model, inputs, temporary = construct_candidate(directory, seed=contract["seed"])
    try:
        with torch.no_grad():
            samples = timing.time_execution_with_cuda_event(model, inputs,
                num_warmup=3, num_trials=100, discard_first=1,
                verbose=False, device=torch.device("cuda:0"))
            stats = timing.get_timing_stats(samples, device=torch.device("cuda:0"))
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    latency_ms = statistics.fmean(samples) if len(samples) == 100 else math.nan
    if not math.isfinite(latency_ms) or latency_ms <= 0:
        raise RuntimeError("KernelBench timing result is incomplete")
    stats["mean"] = latency_ms
    latency_us = latency_ms * 1000
    value.update(latency_us_by_shape={"original": latency_us}, latency_us_geomean=latency_us,
        latency_us_arith_mean=latency_us, performance_by_shape={"original": stats},
        timing_stats_unit="ms", timing_samples_ms=samples)
    if measure_reference:
        del model, inputs
        torch.cuda.empty_cache()
        # Keep the pinned KernelBench eager entry point and its statistics.
        ref_stats = timing.measure_ref_program_time(contract["task_id"], reference,
            num_warmup=3, num_trials=100, discard_first=1, timing_method="cuda_event",
            use_torch_compile=False, device=torch.device("cuda:0"), precision=torch.float32)
        if not ref_stats or not math.isfinite(ref_stats["mean"]) or ref_stats["mean"] <= 0:
            raise RuntimeError("KernelBench reference timing result is incomplete")
        value.update(reference_runtime_stats=ref_stats, speedup_vs_ref_geomean=ref_stats["mean"] / latency_ms)
    return value


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--skip-reference-timing", action="store_true")
    args = parser.parse_args()
    result = evaluate(Path.cwd(), correctness_only=args.correctness_only,
                      measure_reference=not args.skip_reference_timing)
    print("[test_kernel] RESULT_JSON=" + json.dumps(result, default=str, allow_nan=False))
    raise SystemExit(0 if result["all_pass"] else 1)


class Evaluation:
    """Light Evaluation seam；可信合同来自控制器，不采用 Agent 的 harness。"""
    def __init__(self, problem, config):
        self.problem, self.config = problem, config

    def prepare(self, args, staged, environment, *, identity_key, mode, repetitions):
        from aka.light.evaluation.provider import EvaluationPlan
        if args.kind not in {"run", "profile"}:
            raise ValueError("本基线仅开放固定 run/profile 和原生记录查询")
        if args.env or args.input or args.evaluation_input_path or args.evaluation_shapes_path or args.shape_id:
            raise ValueError("不能替换固定原题、输入、seed 或执行环境")
        if args.timed_runs is not None or (args.multi_seed is not None
                and not (args.baseline_path and args.multi_seed == 0)):
            raise ValueError("正确性与计时次数由固定合同提供；ABBA 的原生 --multi-seed 0 不改变五次检查")
        if any(getattr(args, name, None) for name in ("profiler", "profile_counter", "kernel_regex",
                "top_kernels", "kernel_name", "launch_skip", "launch_count", "profile_shape_id",
                "arch", "sanitize", "requirement", "deps_mode")) or args.profile_level != "sol":
            raise ValueError("本实验不接受自定义 profiler、筛选、依赖或诊断配置")
        command = args.command or []
        if command:
            raise ValueError("固定 KernelBench 入口不接受自定义命令，请用 --kind run --no-sync")
        if args.kind == "profile" and (command or args.kernel_name or not self.config["profiling_enabled"]):
            raise ValueError("profile 只采固定 driver 的完整 forward，不接受自定义命令/筛选")
        if args.baseline_path and args.comparison_run_timeout is None:
            raise ValueError("ABBA 缺少 --comparison-run-timeout，请使用提示词中的完整 ABBA 命令")
        source = (staged / "kernel.py").read_bytes()
        if not source or len(source) > 2 * 1024 * 1024:
            raise ValueError("候选大小须在 1 byte 至 2 MiB")
        inputs = {"kernel.py": source, "reference.py": self.problem["source"].encode(),
                  "kernelbench_task.json": json.dumps({"problem": self.problem["reference_sha256"],
                      "settings": self.config}, sort_keys=True).encode(),
                  "evaluator.py": Path(__file__).read_bytes()}
        from baseline.config import ROOT, KB
        for name in ("execution.py", "kernelbench/task.py", "kernelbench/profile_driver.py"):
            inputs["trusted/" + name] = (ROOT / "baseline" / name).read_bytes()
        for name in ("eval.py", "timing.py"):
            inputs["trusted/kernelbench/" + name] = (KB / "src/kernelbench" / name).read_bytes()
        if args.baseline_path:
            from aka.light.workspace.files import read_input
            inputs[args.baseline_path] = read_input(staged, args.baseline_path)
        operation = "profile" if args.kind == "profile" else (
            "same_allocation_abba" if args.baseline_path else "evaluate")
        options = {"baseline_path": args.baseline_path or "", "command": ["python3", "test_kernel.py"],
            "evaluation_mode": args.evaluation_mode, "profile_source": args.profile_source,
            "evaluation_policy": {"schema_version": 1, "evaluator": "kernelbench",
                "mode": args.evaluation_mode, "num_correctness_cases": 5,
                "seed": 42, "warmup": 3, "timing_trials": 100, "atol": 1e-4, "rtol": 1e-4},
            "comparison_repeats": args.comparison_repeats,
            "comparison_run_timeout": args.comparison_run_timeout,
            "gpu": self.config.get("gpu_uuid", "")}
        request = {"operation": operation, "inputs": {key: digest(data) for key, data in inputs.items()},
                   "options": options, "supervisor_policy": {"mode": mode, "repetitions": repetitions}}
        return EvaluationPlan(request, inputs, 1, {})

    def project(self, process, plan, **kwargs):
        return {"exit_code": process.returncode, "stdout": process.stdout, "stderr": process.stderr}

    def result(self, response, operation):
        from aka.light.evaluation.provider import result_from_response
        return result_from_response(response, operation)

    def aggregate(self, samples, plan):
        from aka.light.evaluation.provider import aggregate
        return aggregate(samples, plan.operation)
