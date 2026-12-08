"""Controller CLI. No candidate import in the trusted controller/reference workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import json
import math
import os
import signal
import shutil
import subprocess
import sys
import time
import uuid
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
        output_file = actual.get("output_file", expected["id"] + ".pt")
        if Path(output_file).name != output_file:
            raise EvidenceError("Invalid output filename")
    hash_checks = []
    for expected, actual in zip(request["cases"], result["cases"]):
        output_file = actual.get("output_file", expected["id"] + ".pt")
        if request["role"] == "eager" or actual.get("output_mode") != "full_raw_v1":
            hash_checks.append((directory / output_file, actual.get("output_sha256"), "Output hash mismatch"))
    if "post_timing_file" in result:
        post_file = result["post_timing_file"]
        if Path(post_file).name != post_file:
            raise EvidenceError("Invalid post-timing filename")
        if request["role"] == "eager" or result.get("post_timing_mode") != "full_raw_v1":
            hash_checks.append((directory / post_file, result.get("post_timing_sha256"), "Post-timing output hash mismatch"))
    if hash_checks:
        with ThreadPoolExecutor(max_workers=min(12, len(hash_checks))) as pool:
            futs = [(pool.submit(sha256, p), expected_digest, err_msg) for p, expected_digest, err_msg in hash_checks]
            for fut, expected_digest, err_msg in futs:
                if fut.result() != expected_digest:
                    raise EvidenceError(err_msg)
    samples = result.get("timing", {}).get("samples_ms", [])
    contract = load_contract(request["contract"])
    median = validate_samples(samples, contract["measure"])
    if result["timing"].get("median_ms") != median or result["timing"].get("warmup") != contract["warmup"]:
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


def _require_sha256(value, message):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise EvidenceError(message)
    return value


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
        repeats = contract["fresh_candidate_processes"]
        plans = [make_plan(contract, result["reference_sha256"], seed, repeat) for repeat in range(repeats)]
        result["eval_tier"] = contract.get("eval_tier", "final")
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
        from .worker import compare_raw_files, compare_tensors
        reference_cases = [case for plan in plans for case in plan]
        cache_identity = {"reference": result["reference_sha256"], "contract": result["contract_sha256"],
                          "seed": seed, "gpu": gpu, "harness": result["harness_sha256"],
                          "python": sys.executable, "gpu_driver": snapshot.stdout.strip().split(",")[-1].strip()}
        cache_root = root / "runs" / "ref_cache" / canonical_hash(cache_identity)
        result["reference_cache"] = {"identity": cache_identity, "max_age_seconds": 300, "hits": []}
        jobs = [("eager", "eager", reference_cases), ("compile", "compile", reference_cases)]
        if kind == "candidate":
            jobs.extend((f"candidate_{repeat}", "candidate", plan) for repeat, plan in enumerate(plans))
        shm_root = Path("/dev/shm")
        large_shape_elems = 1
        for dim in contract["input_rule"]["original_shape"]:
            large_shape_elems *= int(dim)
        elem_bytes = 8 if contract.get("output_dtype") == "int64" else 4
        may_exceed_60m = (not contract["input_rule"]["name"].startswith("reduction_")) and (large_shape_elems * elem_bytes > 60 * 1024**2)
        shm_eval_dir = None
        shm_lock = None
        if may_exceed_60m and os.name != "nt" and shm_root.is_dir():
            import fcntl
            shm_lock = (shm_root / ".yjx_shm_eval.lock").open("a")
            fcntl.flock(shm_lock, fcntl.LOCK_EX)
            if shutil.disk_usage(shm_root).free >= 175 * 1024**3:
                shm_eval_dir = shm_root / ("yjx_eval_" + uuid.uuid4().hex)
                shm_eval_dir.mkdir(mode=0o700, exist_ok=False)
            else:
                fcntl.flock(shm_lock, fcntl.LOCK_UN)
                shm_lock.close()
                shm_lock = None
        raw_files_to_clean = []
        try:
          for name, role, cases in jobs:
            result["status"] = "candidate_failed" if role == "candidate" else "reference_incomplete"
            if role == "candidate":
                result["reference_valid"] = True
                result["speedup"] = {"eager": 1.0, "compile": 1.0}
            worker_dir = directory / name
            worker_dir.mkdir()
            exec_dir = (shm_eval_dir / name) if shm_eval_dir is not None else worker_dir
            if exec_dir is not worker_dir:
                exec_dir.mkdir()
            eager_dir = (shm_eval_dir / "eager") if shm_eval_dir is not None else (directory / "eager")
            path = snapshots["candidate" if role == "candidate" else "reference"]
            request = {"source": str(path), "source_sha256": sha256(path), "role": role,
                       "contract": str(snapshots["contract"]), "directory": str(exec_dir),
                       "seed": seed, "cases": cases, "timing_case": plans[0][0]}
            cached = cache_root / role
            receipt_path = cached / "receipt.json"
            reused = False
            try:
                if role != "candidate" and receipt_path.is_file():
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                    age = time.time() - receipt["created_at"]
                    if 0 <= age <= 300 and receipt["identity"] == cache_identity:
                        for filename, expected_hash in receipt["files"].items():
                            if Path(filename).name != filename or sha256(cached / filename) != expected_hash:
                                raise EvidenceError("Reference cache integrity mismatch")
                            shutil.copyfile(cached / filename, exec_dir / filename)
                        result["workers"][name] = receipt["worker"]
                        result["reference_cache"]["hits"].append({"role": role, "age_seconds": age,
                                                                   "receipt_sha256": sha256(receipt_path)})
                        reused = True
                if not reused:
                    result["workers"][name] = _run_worker(request, gpu, contract["process_timeout_seconds"])
                result["isolation"]["executed"] = True
                if any(sha256(p) != digest for p, digest in frozen_hashes.items()):
                    raise EvidenceError("Candidate/harness/reference/contract changed during evaluation")
                if role != "eager":
                    eager_cases = {c["id"]: c for c in result["workers"]["eager"]["cases"]}
                    actual_cases = {c["id"]: c for c in result["workers"][name]["cases"]}
                    raw_compare_tasks = []
                    for case in cases:
                        ec = eager_cases.get(case["id"], {})
                        ac = actual_cases.get(case["id"], {})
                        for meta_key in ("output_shape", "output_dtype", "output_mode"):
                            if meta_key in ec and ac.get(meta_key) != ec.get(meta_key):
                                raise EvidenceError(f"Output metadata mismatch for {meta_key}")
                        if ec.get("output_mode") == "full_raw_v1":
                            act_sha = _require_sha256(ac.get("output_sha256"), "Missing raw output digest")
                            raw_compare_tasks.append((
                                eager_dir / ec["output_file"],
                                exec_dir / ac["output_file"],
                                ec["output_shape"],
                                ec["output_dtype"],
                                act_sha,
                            ))
                        else:
                            compare_tensors(_load_tensor(eager_dir / (case["id"] + ".pt")),
                                            _load_tensor(exec_dir / (case["id"] + ".pt")), contract)
                    if raw_compare_tasks:
                        import torch
                        prev_threads = torch.get_num_threads()
                        torch.set_num_threads(2)
                        try:
                            with ThreadPoolExecutor(max_workers=min(10, len(raw_compare_tasks))) as pool:
                                futs = [
                                    pool.submit(compare_raw_files, ep, ap, shape=shp, dtype_str=dt,
                                                contract=contract, actual_sha256=act_sha)
                                    for ep, ap, shp, dt, act_sha in raw_compare_tasks
                                ]
                                for fut in futs:
                                    fut.result()
                        finally:
                            torch.set_num_threads(prev_threads)
                eager_first = result["workers"]["eager"]["cases"][0]
                actual_worker = result["workers"][name]
                if actual_worker.get("post_timing_mode", eager_first.get("output_mode")) != eager_first.get("output_mode"):
                    raise EvidenceError("Output metadata mismatch for post_timing_mode")
                if eager_first.get("output_mode") == "full_raw_v1":
                    if actual_worker.get("post_timing_shape") != eager_first.get("output_shape") or actual_worker.get("post_timing_dtype") != eager_first.get("output_dtype"):
                        raise EvidenceError("Output metadata mismatch for post_timing")
                    post_sha = _require_sha256(actual_worker.get("post_timing_sha256"), "Missing post-timing raw output digest")
                    compare_raw_files(eager_dir / eager_first["output_file"],
                                      exec_dir / actual_worker["post_timing_file"],
                                      shape=eager_first["output_shape"], dtype_str=eager_first["output_dtype"],
                                      contract=contract,
                                      actual_sha256=post_sha if role != "eager" else None)
                else:
                    compare_tensors(_load_tensor(eager_dir / (plans[0][0]["id"] + ".pt")),
                                    _load_tensor(exec_dir / "post_timing.pt"), contract)
                has_raw_artifacts = any(p.suffix == ".raw" for p in exec_dir.iterdir() if p.is_file())
                if role != "candidate" and not reused and not has_raw_artifacts:
                    cached.mkdir(parents=True, exist_ok=True)
                    files = {}
                    for artifact in exec_dir.iterdir():
                        if artifact.is_file() and artifact.suffix in (".pt", ".json"):
                            shutil.copyfile(artifact, cached / artifact.name)
                            files[artifact.name] = sha256(artifact)
                    receipt = {"identity": cache_identity, "created_at": time.time(),
                               "worker": result["workers"][name], "files": files}
                    _write(cached / "receipt.tmp", receipt)
                    (cached / "receipt.tmp").replace(receipt_path)
            finally:
                if exec_dir is not worker_dir:
                    for artifact in exec_dir.iterdir():
                        if artifact.is_file() and artifact.suffix != ".raw":
                            shutil.copyfile(artifact, worker_dir / artifact.name)
                    exec_inputs = exec_dir.with_name(exec_dir.name + ".inputs")
                    if exec_inputs.is_dir():
                        dst_inputs = worker_dir.with_name(worker_dir.name + ".inputs")
                        dst_inputs.mkdir(exist_ok=True)
                        for inp in exec_inputs.iterdir():
                            if inp.is_file():
                                shutil.copyfile(inp, dst_inputs / inp.name)
                if role == "eager":
                    eager_post = exec_dir / "post_timing.raw"
                    if eager_post.is_file():
                        eager_post.unlink()
                    raw_files_to_clean.extend(p for p in exec_dir.iterdir() if p.is_file() and p.suffix == ".raw")
                else:
                    for raw_file in exec_dir.iterdir():
                        if raw_file.is_file() and raw_file.suffix == ".raw":
                            raw_file.unlink()
                    if name == "candidate_0":
                        for case in cases[1:]:
                            stale = eager_dir / (case["id"] + ".raw")
                            if stale.is_file():
                                stale.unlink()
            # Later candidate processes must not rewrite already trusted data.
            frozen_hashes.update({str(p): sha256(p) for p in worker_dir.iterdir()
                                  if p.is_file() and p.suffix in (".json", ".pt")})
        finally:
            for raw_file in raw_files_to_clean:
                if raw_file.is_file():
                    raw_file.unlink()
            if shm_eval_dir is not None and shm_eval_dir.exists():
                shutil.rmtree(shm_eval_dir, ignore_errors=True)
            if shm_lock is not None:
                import fcntl
                fcntl.flock(shm_lock, fcntl.LOCK_UN)
                shm_lock.close()
        workers = result["workers"]
        result["reference_valid"] = True
        if kind == "reference-anchor":
            result.update(status="reference_anchor", correct=True,
                          latency_ms={key: workers[key]["timing"]["median_ms"] for key in ("eager", "compile")})
            _write(output, result)
            return result  # valid/all_pass/eligible_for_success stay FALSE.
        if repeats == 2 and workers["candidate_0"]["launcher_pid"] == workers["candidate_1"]["launcher_pid"]:
            raise EvidenceError("Fresh-process identity evidence is not distinct")
        median = primary_candidate_median(workers) if repeats == 2 else workers["candidate_0"]["timing"]["median_ms"]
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
                      correctness_total=len(reference_cases), correctness_passed=len(reference_cases), fresh_process_verified=repeats == 2)
        if result["eval_tier"] == "inner":
            result.update(eligible_for_success=False, status="inner_passed", primary_measurement="candidate_0_search_only")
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
