"""Supplemental single-process/shared-input ABBA after full isolated gates.

This worker does not replace or publish the strict harness's correctness verdict.
"""
import json
import os
from contextlib import nullcontext
from pathlib import Path
import time


def main():
    from harness.contract import load_contract, sha256, trace_audit
    from harness.sandbox import observe_boundary
    from harness.worker import compare_tensors, dispatch_guard, generate_input, load_module, timing
    request = json.loads(Path("/input/request.json").read_text())
    boundary = observe_boundary(request)
    contract = load_contract("/input/contract.json")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("ABBA requires exactly one visible GPU")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(request["seed"])
    torch.cuda.manual_seed(request["seed"])
    models = {}
    for side, path in (("incumbent", "/input/incumbent.py"), ("candidate", "/input/source.py")):
        if sha256(path) != request["sources"][side]:
            raise RuntimeError("ABBA source changed")
        is_custom = side != "incumbent" or not request["incumbent_anchor"]
        module = load_module(path)
        with dispatch_guard() if is_custom else nullcontext():
            model = module.ModelNew(*contract["input_rule"]["init_inputs"])
        if model.state_dict():
            raise RuntimeError("ABBA supports the same stateless reduction contract only")
        models[side] = model.to(device="cuda:0").eval()
    if sha256("/input/expected.pt") != request["expected_sha256"]:
        raise RuntimeError("Bound strict-harness expected output changed")
    expected = torch.load("/input/expected.pt", map_location="cpu", weights_only=True)
    gpu_input = generate_input(request["timing_case"], contract).to("cuda:0")
    allocation = gpu_input.data_ptr()
    rows = []
    with torch.no_grad():
        for index, step in enumerate(request["schedule"]):
            started = time.monotonic()
            side = step["revision"]
            custom = side != "incumbent" or not request["incumbent_anchor"]
            model = models[side]
            # Additional shared-process trace checks; the complete random and
            # boundary gate already ran in independent processes for both sides.
            if custom:
                trace_path = Path("/work") / f"abba-{index}.trace.json"
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as profiler:
                    with dispatch_guard():
                        output = model(gpu_input)
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(str(trace_path))
                audit = dict(trace_audit(json.loads(trace_path.read_text())), trace_sha256=sha256(trace_path))
                compare_tensors(expected, output.cpu(), contract)
                del output
            else:
                audit = {"scope": "reference-anchor"}
            measured = timing(model, [gpu_input], contract, custom)
            expected_input = generate_input(request["timing_case"], contract)
            observed_input = gpu_input if expected_input.is_cuda else gpu_input.cpu()
            mutation_detected = (gpu_input.data_ptr() != allocation or not torch.equal(observed_input, expected_input))
            del expected_input, observed_input
            if mutation_detected:
                raise RuntimeError("ABBA input allocation/content changed")
            with dispatch_guard() if custom else nullcontext():
                output = model(gpu_input)
            torch.cuda.synchronize()
            compare_tensors(expected, output.cpu(), contract)
            del output
            elapsed = time.monotonic() - started
            if elapsed > request["per_run_timeout"]:
                raise TimeoutError("ABBA row exceeded its configured timeout")
            rows.append(dict(step, timing=measured, pid=os.getpid(), input_allocation=allocation,
                             source_sha256=request["sources"][side], audit=audit, wall_seconds=elapsed))
    value = {"protocol": "gated_single_process_shared_input_abba_v1", "pid": os.getpid(),
             "same_allocation": True, "rows": rows, "timing_case": request["timing_case"],
             "isolation_observed": boundary, "gpu_uuid": request["gpu_uuid"]}
    Path("/work/abba.json").write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    print("[sandbox] ABBA_JSON=" + json.dumps(value, allow_nan=False))


if __name__ == "__main__":
    main()
