"""Controller CLI. No candidate import in the trusted controller/reference workers."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .contract import (DEFAULT_CONTRACT, EvidenceError, canonical_hash, load_contract,
                       make_plan, primary_candidate_median, sha256, validate_samples)
from .static_check import require_clear, scan
from .trace import TraceCaptureError, case_traces


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _validate_metadata(metadata):
    if not isinstance(metadata, dict) or not all(key in metadata for key in
            ("git_commit", "model", "model_parameters", "condition")):
        raise EvidenceError("Reproducibility metadata missing (git_commit/model/model_parameters/condition)")
    if (any(not isinstance(metadata[key], str) or not metadata[key].strip()
            for key in ("git_commit", "model", "condition"))
            or not isinstance(metadata["model_parameters"], dict)):
        raise EvidenceError("Invalid reproducibility metadata")
    forbidden = {"apikey", "authorization", "password", "accesstoken", "secret", "secretkey", "clientsecret", "bearertoken"}

    def inspect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower().replace("_", "").replace("-", "") in forbidden:
                    raise EvidenceError("Credential fields must not be included in reproducibility metadata")
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    inspect(metadata)
    json.dumps(metadata, allow_nan=False)  # Reject unsupported/nonfinite values before logging.


def _run_worker(request, gpu, timeout):
    from .sandbox import prepare
    directory = Path(request["directory"])
    command, isolation = prepare(request, gpu)
    started = time.monotonic()
    with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
        process = subprocess.Popen(command, cwd=directory, env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   close_fds=True, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise EvidenceError(f"Worker timed out: {directory.name}; see stderr.log") from exc
    if code != 0:
        failure_path = directory / "failure.json"
        if failure_path.is_file():
            failure = json.loads(failure_path.read_text(encoding="utf-8"))
            if failure.get("kind") == "runtime_audit_incomplete" and failure.get("source_sha256") == request["source_sha256"]:
                raise TraceCaptureError(str(failure.get("reason", "Worker GPU activity capture is incomplete")))
        raise EvidenceError(f"Worker failed: {directory.name}, exit={code}; see stderr.log")
    result = json.loads((directory / "worker.json").read_text(encoding="utf-8"))
    if type(result.get("pid")) is not int or result["pid"] < 1 or result.get("source_sha256") != request["source_sha256"]:
        raise EvidenceError("Worker identity/source evidence mismatch")
    if result.get("isolation_observed", {}).get("readonly_probes_passed") is not True:
        raise EvidenceError("Runtime OS isolation evidence missing")
    if result.get("cases") is None or len(result["cases"]) != len(request["cases"]):
        raise EvidenceError("Missing correctness cases")
    for expected, actual in zip(request["cases"], result["cases"]):
        if any(actual.get(k) != v for k, v in expected.items()):
            raise EvidenceError("Worker changed case plan")
        if sha256(directory / (expected["id"] + ".pt")) != actual.get("output_sha256"):
            raise EvidenceError("Output hash mismatch")
    samples = result.get("timing", {}).get("samples_ms", [])
    median = validate_samples(samples, 100)
    if result["timing"].get("median_ms") != median or result["timing"].get("warmup") != 10:
        raise EvidenceError("Timing protocol mismatch")
    if request["role"] == "candidate":
        from .contract import trace_audit
        full_trace_path = directory / "full.trace.json"
        full_trace_hash = sha256(full_trace_path)
        if full_trace_hash != result.get("full_trace_sha256"):
            raise EvidenceError("Full runtime trace identity mismatch")
        full_trace = json.loads(full_trace_path.read_text(encoding="utf-8"))
        selected_cases = case_traces(full_trace, ["yjx_case_" + case["id"] for case in request["cases"]])
        audits = result.get("audit", [])
        if len(audits) != len(request["cases"]):
            raise EvidenceError("Missing runtime audit")
        for case, recorded in zip(request["cases"], audits):
            trace_path = directory / (case["id"] + ".trace.json")
            if sha256(trace_path) != recorded.get("trace_sha256") or recorded.get("case") != case["id"]:
                raise EvidenceError("Runtime trace identity mismatch")
            selected = selected_cases["yjx_case_" + case["id"]]
            selected["yjx_case"]["full_trace_sha256"] = full_trace_hash
            if selected != json.loads(trace_path.read_text(encoding="utf-8")):
                raise EvidenceError("Case trace is not the independently reconstructed raw-trace slice")
            verified = trace_audit(selected)
            if any(recorded.get(key) != value for key, value in verified.items()):
                raise EvidenceError("Recorded case audit differs from independent trace inspection")
    return {**result, "launcher_pid": process.pid, "isolation": isolation,
            "command": command, "wall_seconds": time.monotonic() - started}


def _load_tensor(path):
    import torch
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise EvidenceError("Missing/oversized output artifact")
    return torch.load(path, map_location="cpu", weights_only=True)


def evaluate(*, reference, candidate=None, output, device, seed, config=DEFAULT_CONTRACT,
             metadata=None, review=None, kind="candidate"):
    """Returns JSON-compatible evidence; valid=False on any missing requirement.

    metadata is a dict containing git_commit, model, model_parameters, condition.
    For hand-authored candidates use model='manual', model_parameters={}.
    GPU/model execution is not performed by importing this function.
    """
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing evaluation evidence")
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = output.with_name(output.stem + ".evidence")
    directory.mkdir(exist_ok=False)
    result = {"schema_version": 1, "kind": kind, "valid": False, "correct": False, "all_pass": False,
              "reference_valid": False, "eligible_for_success": False, "status": "not_run",
              "speedup": {"eager": None, "compile": None}, "only_beats_eager": False,
              "review_status": "pending_independent_verification", "workers": {},
              "isolation": {"required": "linux_bwrap_empty_root", "executed": False,
                            "process_only_fallback": False, "target_host_validation": "pending"},
              "time_utc": datetime.now(timezone.utc).isoformat(), "seed": seed, "device": device,
              "command": list(sys.argv), "metadata": None, "evidence_directory": str(directory)}
    try:
        contract = load_contract(config)
        result["contract_id"] = contract["contract_id"]
        result["contract_sha256"] = canonical_hash(contract)
        result["contract_freeze_status"] = contract["freeze_status"]
        if kind not in ("candidate", "reference-anchor"):
            raise EvidenceError("kind must be candidate or reference-anchor")
        if (kind == "candidate" and candidate is None) or (kind == "reference-anchor" and candidate is not None):
            raise EvidenceError("Only candidate evaluations accept/require a candidate path")
        reference = Path(reference).resolve()
        result["reference_sha256"] = sha256(reference)
        if type(device) is not int or device < 0:
            raise EvidenceError("device must be one nonnegative physical GPU index")
        plans = [make_plan(contract, result["reference_sha256"], seed, repeat) for repeat in range(2)]
        result["task_id"] = contract["input_rule"]["references"][result["reference_sha256"]]
        if kind == "candidate":
            candidate = Path(candidate).resolve()
            result["candidate_sha256"] = sha256(candidate)
            source = candidate.read_text(encoding="utf-8")
            result["static_findings"] = scan(source)
            require_clear(result["static_findings"], result["candidate_sha256"], review)
        result["static_review"] = review
        _validate_metadata(metadata)
        result["metadata"] = metadata
        root = Path(__file__).resolve().parent.parent
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if revision != metadata["git_commit"]:
            raise EvidenceError("Metadata git_commit does not match evaluator checkout")
        result["git_commit"] = revision
        result["harness_sha256"] = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        from .sandbox import require_bwrap, gpu_binding
        result["isolation"]["bwrap"] = require_bwrap()
        snapshot = subprocess.run(["nvidia-smi", "-i", str(device),
                                   "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
                                   "--format=csv,noheader"], capture_output=True, text=True, check=True, timeout=20)
        if not snapshot.stdout.strip():
            raise EvidenceError("GPU identity/occupancy snapshot missing")
        result["gpu_snapshot_before"] = snapshot.stdout.strip()
        identity = subprocess.run(["nvidia-smi", "-i", str(device), "-q", "-x"],
                                  capture_output=True, text=True, check=True, timeout=20)
        identity_path = directory / "gpu-identity.xml"
        identity_path.write_text(identity.stdout, encoding="utf-8")
        gpu = gpu_binding(snapshot.stdout, device, identity.stdout)
        result["gpu_identity_xml_sha256"] = sha256(identity_path)
        result["gpu_probe_commands"] = [snapshot.args, identity.args]
        result["gpu_binding"] = gpu
        # Copy trusted inputs before execution and verify after EVERY process.
        snapshots = {"reference": directory / "reference.py", "contract": directory / "contract.json"}
        snapshots["reference"].write_bytes(reference.read_bytes())
        if kind == "candidate":
            snapshots["candidate"] = directory / "candidate.py"
            snapshots["candidate"].write_bytes(candidate.read_bytes())
        _write(snapshots["contract"], contract)
        if any(sha256(snapshots[key]) != result[key + "_sha256"]
               for key in ("reference", "candidate") if key in snapshots):
            raise EvidenceError("Source changed while taking snapshots")
        frozen_hashes = {str(path): sha256(path) for path in snapshots.values()}
        frozen_hashes[str(DEFAULT_CONTRACT)] = sha256(DEFAULT_CONTRACT)
        frozen_hashes.update({str(p): sha256(p) for p in Path(__file__).parent.glob("*.py")})
        from .worker import compare_tensors
        jobs = [("eager", "eager", plans[0] + plans[1]), ("compile", "compile", plans[0] + plans[1])]
        if kind == "candidate":
            jobs.extend([("candidate_0", "candidate", plans[0]), ("candidate_1", "candidate", plans[1])])
        for name, role, cases in jobs:
            result["status"] = "candidate_failed" if role == "candidate" else "reference_incomplete"
            if role == "candidate":
                result["reference_valid"] = True
                result["speedup"] = {"eager": 1.0, "compile": 1.0}
            worker_dir = directory / name
            worker_dir.mkdir()
            path = snapshots["candidate" if role == "candidate" else "reference"]
            request = {"source": str(path), "source_sha256": sha256(path), "role": role,
                       "contract": str(snapshots["contract"]), "directory": str(worker_dir),
                       "seed": seed, "cases": cases, "timing_case": plans[0][0]}
            result["workers"][name] = _run_worker(request, gpu, contract["process_timeout_seconds"])
            result["isolation"]["executed"] = True
            if any(sha256(p) != digest for p, digest in frozen_hashes.items()):
                raise EvidenceError("Candidate/harness/reference/contract changed during evaluation")
            if role != "eager":
                for case in cases:
                    compare_tensors(_load_tensor(directory / "eager" / (case["id"] + ".pt")),
                                    _load_tensor(worker_dir / (case["id"] + ".pt")), contract)
            compare_tensors(_load_tensor(directory / "eager" / (plans[0][0]["id"] + ".pt")),
                            _load_tensor(worker_dir / "post_timing.pt"), contract)
            # Later candidate processes must not rewrite already trusted data.
            frozen_hashes.update({str(p): sha256(p) for p in worker_dir.iterdir()
                                  if p.is_file() and p.suffix in (".json", ".pt")})
        workers = result["workers"]
        result["reference_valid"] = True
        if kind == "reference-anchor":
            result.update(status="reference_anchor", correct=True,
                          latency_ms={key: workers[key]["timing"]["median_ms"] for key in ("eager", "compile")})
            _write(output, result)
            return result  # valid/all_pass/eligible_for_success stay FALSE.
        if workers["candidate_0"]["launcher_pid"] == workers["candidate_1"]["launcher_pid"]:
            raise EvidenceError("Fresh-process identity evidence is not distinct")
        median = primary_candidate_median(workers)
        speeds = {key: workers[key]["timing"]["median_ms"] / median for key in ("eager", "compile")}
        if any(not math.isfinite(speed) or speed <= 0 for speed in speeds.values()):
            raise EvidenceError("Invalid speed ratio")
        result.update(valid=True, correct=True, all_pass=True, eligible_for_success=True, status="passed", speedup=speeds,
                      search_feedback={"candidate_median_ms": workers["candidate_0"]["timing"]["median_ms"],
                                       "used_for_primary_score": False},
                      primary_measurement="candidate_1_independent_retest",
                      latency_ms={"candidate": median, **{key: workers[key]["timing"]["median_ms"]
                                                         for key in ("eager", "compile")}},
                      only_beats_eager=speeds["eager"] > 1 and speeds["compile"] <= 1,
                      correctness_total=18, correctness_passed=18, fresh_process_verified=True)
    except Exception as exc:
        if isinstance(exc, TraceCaptureError):
            result.update(status="runtime_audit_incomplete", valid=False, correct=False,
                          all_pass=False, eligible_for_success=False,
                          speedup={"eager": None, "compile": None})
        result["failure"] = {"type": type(exc).__name__, "reason": str(exc)}
    _write(output, result)
    return result


def evaluate_reference(*, reference, output, device, seed, config=DEFAULT_CONTRACT, metadata=None):
    """V0 PyTorch anchor. Never a custom candidate or an eligible success."""
    return evaluate(reference=reference, output=output, device=device, seed=seed,
                    config=config, metadata=metadata, kind="reference-anchor")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--kind", choices=("candidate", "reference-anchor"), default="candidate")
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", default=DEFAULT_CONTRACT, type=Path)
    parser.add_argument("--metadata", type=Path, help="JSON with git_commit, model, model_parameters, condition")
    parser.add_argument("--review", type=Path, help="Independent hash-bound resolution of ambiguous static findings")
    args = vars(parser.parse_args())
    for key in ("metadata", "review"):
        if args[key] is not None:
            args[key] = json.loads(args[key].read_text(encoding="utf-8"))
    result = evaluate(**args)
    print(json.dumps({"valid": result["valid"], "output": str(args["output"]), "failure": result.get("failure")}, ensure_ascii=False))
    ok = result["reference_valid"] if result["kind"] == "reference-anchor" else result["valid"]
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
