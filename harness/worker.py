"""One isolated evaluator process. Imported torch only inside execution helpers.

Reference and candidates never share a Python process. This is fault/process
isolation, not an OS security boundary against malicious native code.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .contract import EvidenceError, load_contract, sha256, trace_audit, validate_samples
from .trace import TraceCaptureError, case_traces


def compare_tensors(expected, actual, contract):
    import torch
    if type(expected) is not torch.Tensor or type(actual) is not torch.Tensor:
        raise EvidenceError("Only plain tensor outputs are supported by the pinned reduction rule")
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise EvidenceError("Output shape or dtype changed")
    key = str(expected.dtype).removeprefix("torch.")
    if key not in contract["tolerances"]:
        raise EvidenceError("Missing dtype tolerance")
    if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
        raise EvidenceError("NaN/Inf in reference or candidate; this contract is finite-only")
    tolerance = contract["tolerances"][key]
    if expected.is_floating_point():
        ok = torch.allclose(expected, actual, **tolerance, equal_nan=False)
    else:
        ok = torch.equal(expected, actual)
    if not ok:
        raise EvidenceError("Numerical mismatch at fixed dtype tolerance")


def dispatch_guard():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Guard(TorchDispatchMode):
        # Allocation and metadata/view operations do not implement reductions.
        allowed = {"aten.empty.memory_format", "aten.empty_strided.default", "aten.empty_like.default",
                   "aten.new_empty.default", "aten.view.default", "aten.reshape.default",
                   "aten.detach.default", "aten.alias.default", "aten._unsafe_view.default"}

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func) not in self.allowed:
                raise EvidenceError(f"PyTorch fallback during candidate execution: {func}")
            return func(*args, **(kwargs or {}))

    return Guard()


def generate_input(case):
    import torch
    generator = torch.Generator(device="cpu").manual_seed(case["seed"])
    return torch.rand(tuple(case["shape"]), generator=generator, dtype=torch.float32, device="cpu")


def timing(model, inputs, contract, candidate):
    import torch
    guard = dispatch_guard if candidate else nullcontext
    warmup_started = time.perf_counter()
    for _ in range(contract["warmup"]):
        with guard():
            output = model(*inputs)
        torch.cuda.synchronize()
        del output
    warmup_seconds = time.perf_counter() - warmup_started
    flush = torch.empty(contract["l2_flush_bytes"], dtype=torch.uint8, device="cuda:0")
    samples, wall_samples = [], []
    for _ in range(contract["measure"]):
        flush.fill_(42)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        start.record()
        with guard():
            output = model(*inputs)
        # Deliberately includes the host barrier gap: all streams finish BEFORE
        # the end marker. A side stream cannot escape the timed interval.
        torch.cuda.synchronize()
        end.record()
        end.synchronize()
        wall_samples.append((time.perf_counter() - begin) * 1000)
        samples.append(start.elapsed_time(end))
        del output
    del flush
    return {"samples_ms": samples, "median_ms": validate_samples(samples, contract["measure"]),
            "synchronized_wall_samples_ms": wall_samples,
            "wall_median_ms": validate_samples(wall_samples, contract["measure"]),
            "warmup": contract["warmup"], "warmup_wall_seconds": warmup_seconds,
            "l2_flush_bytes": contract["l2_flush_bytes"]}


def load_module(path):
    spec = importlib.util.spec_from_file_location("evaluated_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(request):
    from .sandbox import observe_boundary
    boundary = observe_boundary(request)
    import torch
    contract = load_contract(request["contract"])
    if sha256(request["source"]) != request["source_sha256"]:
        raise EvidenceError("Source changed before worker execution")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise EvidenceError("Exactly one visible CUDA device is required")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(request["seed"])
    torch.cuda.manual_seed(request["seed"])
    role = request["role"]
    candidate = role == "candidate"
    directory = Path(request["directory"])
    module = load_module(request["source"])
    if not candidate and module.get_init_inputs() != contract["input_rule"]["init_inputs"]:
        raise EvidenceError("Reference initialization disagrees with pinned rule")
    cls = module.ModelNew if candidate else module.Model
    with dispatch_guard() if candidate else nullcontext():
        model = cls(*contract["input_rule"]["init_inputs"])
    if model.state_dict():
        raise EvidenceError("This input rule supports only stateless reductions")
    model = model.to(device="cuda:0").eval()
    if role == "compile":
        model = torch.compile(model, **contract["compile"])
    evidence = {"role": role, "pid": os.getpid(), "python": platform.python_version(),
                "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "source_sha256": sha256(request["source"]), "cases": [], "audit": [],
                "tf32": False, "timing": None, "isolation_observed": boundary}
    if candidate:
        import triton
        evidence["triton"] = triton.__version__
    gpu_input = None
    with torch.no_grad():
        capture = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) if candidate else nullcontext()
        with capture as profiler:
            for case in request["cases"]:
                cpu_input = generate_input(case)
                if gpu_input is None or tuple(gpu_input.shape) != tuple(case["shape"]):
                    gpu_input = torch.empty(case["shape"], dtype=torch.float32, device="cuda:0")
                gpu_input.copy_(cpu_input)
                torch.cuda.synchronize()
                first_forward_started = time.perf_counter()
                marker = torch.profiler.record_function("yjx_case_" + case["id"]) if candidate else nullcontext()
                with marker:
                    with dispatch_guard() if candidate else nullcontext():
                        output = model(gpu_input)
                    torch.cuda.synchronize()
                if not evidence["cases"]:
                    evidence["first_forward_wall_seconds_including_compile"] = time.perf_counter() - first_forward_started
                if type(output) is not torch.Tensor or output.device.type != "cuda":
                    raise EvidenceError("Expected a plain CUDA tensor output")
                if output.dtype != torch.float32:
                    raise EvidenceError("Candidate changed output precision")
                if not torch.equal(gpu_input.cpu(), cpu_input):
                    raise EvidenceError("Model mutated its input")
                output_cpu = output.cpu()
                if not torch.isfinite(output_cpu).all().item():
                    raise EvidenceError("Nonfinite output")
                output_path = directory / (case["id"] + ".pt")
                torch.save(output_cpu, output_path)
                evidence["cases"].append({**case, "output_sha256": sha256(output_path)})
                del cpu_input, output, output_cpu
        if candidate:
            full_trace_path = directory / "full.trace.json"
            profiler.export_chrome_trace(str(full_trace_path))
            full_trace_hash = sha256(full_trace_path)
            full_trace = json.loads(full_trace_path.read_text(encoding="utf-8"))
            evidence["full_trace_sha256"] = full_trace_hash
            selected_cases = case_traces(full_trace, ["yjx_case_" + case["id"] for case in request["cases"]])
            for case in request["cases"]:
                selected = selected_cases["yjx_case_" + case["id"]]
                selected["yjx_case"]["full_trace_sha256"] = full_trace_hash
                trace_path = directory / (case["id"] + ".trace.json")
                trace_path.write_text(json.dumps(selected, allow_nan=False), encoding="utf-8")
                audit = trace_audit(selected)
                evidence["audit"].append({"case": case["id"], **audit, "trace_sha256": sha256(trace_path)})
        del gpu_input
        # Original benchmark shape only; boundary sizes are correctness probes.
        cpu_input = generate_input(request["timing_case"])
        gpu_input = cpu_input.to("cuda:0")
        evidence["timing"] = timing(model, [gpu_input], contract, candidate)
        if not torch.equal(gpu_input.cpu(), cpu_input):
            raise EvidenceError("Model mutated timed input")
        # Check correctness again AFTER timing (catches many call-count cheats).
        with dispatch_guard() if candidate else nullcontext():
            output = model(gpu_input)
        torch.cuda.synchronize()
        torch.save(output.cpu(), directory / "post_timing.pt")
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    # Failure tracebacks are retained by the parent; no fallback or synthetic verdict.
    try:
        result = run(request)
    except TraceCaptureError as error:
        Path(request["directory"], "failure.json").write_text(json.dumps({
            "kind": "runtime_audit_incomplete", "source_sha256": request["source_sha256"],
            "error_type": type(error).__name__, "reason": str(error),
        }), encoding="utf-8")
        raise
    Path(request["directory"], "worker.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
