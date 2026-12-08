"""One isolated evaluator process. Imported torch only inside execution helpers.

Reference and candidates never share a Python process. This is fault/process
isolation, not an OS security boundary against malicious native code.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import importlib.util
import hashlib
import json
import math
import os
import platform
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .contract import EvidenceError, load_contract, sha256, trace_audit, validate_samples
from .trace import TraceCaptureError, case_traces

MAX_FULL_ARTIFACT_BYTES = 60 * 1024 * 1024
RAW_CHUNK_ELEMENTS = 16_777_216


def _check_all_finite(tensor):
    import torch
    if not tensor.is_floating_point():
        return True
    flat = tensor.reshape(-1)
    chunk = 67_108_864
    for start in range(0, flat.numel(), chunk):
        if not torch.isfinite(flat[start:start + chunk]).all().item():
            return False
    return True


def save_output_artifact(output, directory, stem):
    import torch
    directory = Path(directory)
    shape = list(output.shape)
    dtype_str = str(output.dtype)
    if output.numel() * output.element_size() <= MAX_FULL_ARTIFACT_BYTES:
        filename = stem + ".pt"
        path = directory / filename
        torch.save(output.cpu(), path)
        return {"mode": "full", "file": filename, "sha256": sha256(path),
                "shape": shape, "dtype": dtype_str}
    filename = stem + ".raw"
    path = directory / filename
    flat = output.reshape(-1) if output.is_contiguous() else output.contiguous().reshape(-1)
    with path.open("wb") as stream:
        for start in range(0, flat.numel(), RAW_CHUNK_ELEMENTS):
            chunk = flat[start:start + RAW_CHUNK_ELEMENTS].contiguous().cpu()
            nbytes = chunk.numel() * chunk.element_size()
            raw_buf = (ctypes.c_char * nbytes).from_address(chunk.data_ptr())
            stream.write(raw_buf)
            del chunk
    return {"mode": "full_raw_v1", "file": filename, "sha256": None,
            "shape": shape, "dtype": dtype_str}


def compare_raw_files(expected_path, actual_path, *, shape, dtype_str, contract,
                      expected_sha256=None, actual_sha256=None):
    import torch
    expected_path, actual_path = Path(expected_path), Path(actual_path)
    if not expected_path.is_file() or not actual_path.is_file():
        raise EvidenceError("Missing raw output artifact")
    dtype_name = str(dtype_str).removeprefix("torch.")
    dtype = getattr(torch, dtype_name, None)
    if dtype is None or not isinstance(dtype, torch.dtype):
        raise EvidenceError("Unsupported raw output dtype")
    elem_size = torch.empty((), dtype=dtype).element_size()
    expected_bytes = math.prod(shape) * elem_size
    if expected_path.stat().st_size != expected_bytes or actual_path.stat().st_size != expected_bytes:
        raise EvidenceError("Raw output artifact size mismatch")
    chunk_bytes = RAW_CHUNK_ELEMENTS * elem_size
    exp_buf = bytearray(chunk_bytes)
    act_buf = bytearray(chunk_bytes)
    exp_hasher = hashlib.sha256() if expected_sha256 is not None else None
    act_hasher = hashlib.sha256() if actual_sha256 is not None else None
    with expected_path.open("rb") as f_exp, actual_path.open("rb") as f_act:
        remaining = expected_bytes
        while remaining > 0:
            to_read = min(chunk_bytes, remaining)
            exp_view = memoryview(exp_buf)[:to_read]
            act_view = memoryview(act_buf)[:to_read]
            if f_exp.readinto(exp_view) != to_read or f_act.readinto(act_view) != to_read:
                raise EvidenceError("Truncated raw output artifact")
            if exp_hasher is not None:
                exp_hasher.update(exp_view)
            if act_hasher is not None:
                act_hasher.update(act_view)
            compare_tensors(torch.frombuffer(exp_view, dtype=dtype),
                            torch.frombuffer(act_view, dtype=dtype), contract)
            remaining -= to_read
    if exp_hasher is not None and exp_hasher.hexdigest() != expected_sha256:
        raise EvidenceError("Expected raw output hash mismatch")
    if act_hasher is not None and act_hasher.hexdigest() != actual_sha256:
        raise EvidenceError("Output hash mismatch")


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


def generate_input(case, contract=None):
    import torch
    distribution = (contract or {}).get("input_rule", {}).get("distribution", "torch.rand_cpu_uniform_0_1")
    device = "cuda:0" if "_cuda_" in distribution else "cpu"
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    generate = torch.randn if "randn" in distribution else torch.rand
    return generate(tuple(case["shape"]), generator=generator, dtype=torch.float32, device=device)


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
    raw_hash_futures = []
    with ThreadPoolExecutor(max_workers=8) as raw_hash_pool, torch.no_grad():
        capture = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) if candidate else nullcontext()
        with capture as profiler:
            for case in request["cases"]:
                gpu_input = generate_input(case, contract).to("cuda:0")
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
                expected_dtype = getattr(torch, contract.get("output_dtype", "float32"))
                if output.dtype != expected_dtype:
                    raise EvidenceError("Candidate changed output precision")
                if not _check_all_finite(output):
                    raise EvidenceError("Nonfinite output")
                artifact = save_output_artifact(output, directory, case["id"])
                if artifact["sha256"] is None:
                    raw_hash_futures.append((len(evidence["cases"]), raw_hash_pool.submit(sha256, directory / artifact["file"])))
                del output
                expected_input = generate_input(case, contract)
                observed_input = gpu_input if expected_input.is_cuda else gpu_input.cpu()
                if not torch.equal(observed_input, expected_input):
                    raise EvidenceError("Model mutated its input")
                del expected_input, observed_input, gpu_input
                evidence["cases"].append({
                    **case,
                    "output_sha256": artifact["sha256"],
                    "output_file": artifact["file"],
                    "output_shape": artifact["shape"],
                    "output_dtype": artifact["dtype"],
                    "output_mode": artifact["mode"],
                })
                gpu_input = None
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
        gpu_input = generate_input(request["timing_case"], contract).to("cuda:0")
        evidence["timing"] = timing(model, [gpu_input], contract, candidate)
        expected_input = generate_input(request["timing_case"], contract)
        observed_input = gpu_input if expected_input.is_cuda else gpu_input.cpu()
        if not torch.equal(observed_input, expected_input):
            raise EvidenceError("Model mutated timed input")
        del expected_input, observed_input
        # Check correctness again AFTER timing (catches many call-count cheats).
        with dispatch_guard() if candidate else nullcontext():
            output = model(gpu_input)
        torch.cuda.synchronize()
        expected_dtype = getattr(torch, contract.get("output_dtype", "float32"))
        if output.dtype != expected_dtype:
            raise EvidenceError("Candidate changed output precision after timing")
        if not _check_all_finite(output):
            raise EvidenceError("Nonfinite output after timing")
        post_artifact = save_output_artifact(output, directory, "post_timing")
        if post_artifact["sha256"] is None:
            post_future = raw_hash_pool.submit(sha256, directory / post_artifact["file"])
        else:
            post_future = None
        evidence["post_timing_file"] = post_artifact["file"]
        evidence["post_timing_sha256"] = post_artifact["sha256"]
        evidence["post_timing_mode"] = post_artifact["mode"]
        evidence["post_timing_shape"] = post_artifact["shape"]
        evidence["post_timing_dtype"] = post_artifact["dtype"]
        del output
    for case_idx, fut in raw_hash_futures:
        evidence["cases"][case_idx]["output_sha256"] = fut.result()
    if post_future is not None:
        evidence["post_timing_sha256"] = post_future.result()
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
