"""Explicit GPU0 preflight profiling job, no model calls or campaign execution."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from .common import ROOT, PYTHON, bootstrap, confined, digest, read_json, runtime_environment, write_json
from .profiling import NCU, prepare, result as adapt_profile

CANDIDATE_HASH = "5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f"
REFERENCE_HASH = "537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab"
OUTPUT = ROOT / "runs/profile-preflight-p47"


def snapshot_gpu():
    from harness.sandbox import gpu_binding
    snapshot = subprocess.check_output(["nvidia-smi", "-i", "0",
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
        "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
    xml = subprocess.check_output(["nvidia-smi", "-i", "0", "-q", "-x"], text=True, timeout=15)
    fields = [p.strip() for p in snapshot.split(",")]
    if "A30" not in fields[2]:
        raise RuntimeError("The explicit lease is for GPU0/A30 only")
    return dict(gpu_binding(snapshot, 0, xml), name=fields[2], driver_version=fields[6]), snapshot, xml


def prepare_job(directory):
    from harness.contract import canonical_hash, load_contract
    from harness.static_check import scan, require_clear
    base = ROOT / "runs/preflight-sum-20261108-a1"
    source, reference = (base / "candidate.py").read_bytes(), (base / "reference.py").read_bytes()
    if digest(source) != CANDIDATE_HASH or digest(reference) != REFERENCE_HASH:
        raise RuntimeError("Explicitly authorized preflight inputs changed")
    review = read_json(ROOT / "reviews/preflight-sum-20261108-a1-review.json")
    if review.get("reference_sha256") != REFERENCE_HASH:
        raise RuntimeError("Saved independent review reference mismatch")
    require_clear(scan(source.decode()), CANDIDATE_HASH, review)
    (directory / "kernel.py").write_bytes(source)
    (directory / "reference.py").write_bytes(reference)
    write_json(directory / "independent-review.json", review)
    gpu, snapshot, xml = snapshot_gpu()
    write_json(directory / "gpu-before.json", {"gpu": gpu, "csv": snapshot})
    (directory / "gpu-before.xml").write_text(xml, encoding="utf-8")
    contract = load_contract()
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    metadata = {"git_commit": revision, "purpose": "preflight_profiling_debug_only",
        "candidate_sha256": CANDIDATE_HASH, "reference_sha256": REFERENCE_HASH,
        "harness_contract_sha256": canonical_hash(contract), "llm_requests": 0, "formal_pilot_eligible": False}
    config = {"seed": 42, "harness_config": str(ROOT / "harness/contract.json"),
              "profiling_enabled": True, "ncu_path": str(NCU), "metadata": metadata}
    problem = {"task_id": "L1_P47", "source": reference.decode(), "reference_sha256": REFERENCE_HASH}
    command, env = prepare(directory, problem, config, gpu, review=review)
    version = subprocess.run([str(NCU), "--version"], capture_output=True, text=True, check=True, timeout=20,
                             env={**runtime_environment(directory), "USER": "yjx-profile"})
    write_json(directory / "ncu-version.json", {"command": version.args, "exit_code": version.returncode,
        "stdout": version.stdout, "stderr": version.stderr})
    sources = {str(p): digest(p.read_bytes()) for p in (ROOT / "harness").glob("*.py")}
    sources.update({str(ROOT / "integration" / name): digest((ROOT / "integration" / name).read_bytes())
                    for name in ("common.py", "profiling.py", "profile_once.py")})
    write_json(directory / "frozen-code.json", sources)
    return command, env, gpu


def run(directory, *, prepare_only=False):
    import fcntl
    directory = confined(directory, OUTPUT)
    os.environ.pop("YJX_BRIDGE_KEY", None)
    os.environ.pop("YJX_PROXY_TOKEN", None)
    os.environ.update(runtime_environment(directory))
    tempfile.tempdir = os.environ["TMPDIR"]
    bootstrap()
    from baseline.execution import compute_processes, group_members, run_process
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    started = time.monotonic()
    deadline = started + 570
    state = {"status": "preparing", "pid": os.getpid(), "started_at": time.time(),
             "candidate_sha256": CANDIDATE_HASH, "llm_requests": 0, "formal_pilot_eligible": False,
             "gpu_lease_released": False, "hard_limit_seconds": 600, "prepare_only": prepare_only}
    write_json(directory / "state.json", state)
    try:
        command, env, gpu = prepare_job(directory)
        if prepare_only:
            state.update(status="prepared_only", gpu_executed=False, gpu_lease_released=True)
            return 0
        with ExitStack() as locks:
            paths = []
            for subdir in ("integration", "baseline1"):
                path = ROOT / ".cache" / subdir / (gpu["uuid"] + ".lock")
                path.parent.mkdir(parents=True, exist_ok=True)
                handle = locks.enter_context(path.open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                paths.append(str(path))
            if compute_processes(gpu["uuid"]):
                raise RuntimeError("GPU0 is occupied; nothing dispatched")
            state.update(status="running", gpu=gpu, lock_paths=paths, command=command,
                         gpu_executed=True, dispatched_at=time.time())
            write_json(directory / "state.json", state)
            last_check = 0.0

            def monitor(pgid):
                nonlocal last_check
                if time.monotonic() - last_check < 1:
                    return False
                last_check = time.monotonic()
                return bool(compute_processes(gpu["uuid"]) - group_members(pgid))

            process, failure = run_process(command, directory, env, deadline=deadline,
                live=lambda: not stopped.is_set(), monitor=monitor)
            state.update(worker_exit_code=process.returncode, execution_failure=failure)
            if failure or process.returncode:
                raise RuntimeError(failure or "profile_worker_nonzero_exit")
            frozen = read_json(directory / "frozen-code.json")
            if any(digest(Path(path).read_bytes()) != expected for path, expected in frozen.items()):
                raise RuntimeError("Trusted code changed during profile")
            raw = read_json(directory / "worker/report/profile.json")
            if raw.get("passed") is not True:
                raise RuntimeError("NCU profile receipt did not pass collection")
            report = directory / "worker/report/ncu.ncu-rep"
            if not report.is_file():
                raise RuntimeError("NCU raw report missing")
            # Native public exports are bounded. Export the same report again on
            # CPU to retain EVERY kernel/metric; this does not launch a GPU job.
            export_command = [str(NCU), "--import", str(report), "--page", "raw", "--csv", "--print-units", "base"]
            full_csv = directory / "metrics-full.csv"
            with full_csv.open("wb") as out, (directory / "export-stderr.log").open("wb") as err:
                exported = subprocess.run(export_command, env={**runtime_environment(directory), "LC_ALL": "C"},
                    stdout=out, stderr=err, timeout=max(1, min(60, deadline - time.monotonic())), check=False)
            write_json(directory / "export.json", {"command": export_command, "exit_code": exported.returncode})
            if exported.returncode:
                raise RuntimeError("Full NCU metric export failed; raw report retained")
            spec = importlib.util.spec_from_file_location("_retained_ncu_parser", directory / "inputs/ncu_profile.py")
            parser = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(parser)
            kernels = parser.kernels(full_csv.read_text(encoding="utf-8", errors="replace"))
            if not kernels or len(kernels) != raw["kernel_count"]:
                raise RuntimeError("Full CSV kernel count differs from NCU receipt")
            write_json(directory / "all-kernel-metrics.json", {"kernel_count": len(kernels), "kernels": kernels,
                "candidate_sha256": CANDIDATE_HASH, "gpu": gpu, "source": "metrics-full.csv", "truncated": False})
            adapted = adapt_profile(raw, directory)
            state.update(status="completed", kernel_count=len(kernels),
                         profile_result=str(directory / "profile-result.json"),
                         eligible_for_success=adapted["eligible_for_success"], correctness_measured=False)
        state["gpu_lease_released"] = True
        return 0
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, reason=str(error), gpu_lease_released=True)
        raise
    finally:
        state.update(finished_at=time.time(), elapsed_seconds=time.monotonic() - started)
        write_json(directory / "state.json", state)
        print(json.dumps({"status": state["status"], "directory": str(directory), "pid": os.getpid()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.run:
        if args.directory is None:
            parser.error("--run requires the controller-owned directory")
        return run(args.directory)
    directory = confined(OUTPUT / (("cpu-" if args.prepare_only else "attempt-") + uuid.uuid4().hex))
    directory.mkdir(parents=True, exist_ok=False)
    if args.prepare_only:
        return run(directory, prepare_only=True)
    command = ["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s", "595s", str(PYTHON), "-B", "-m",
               "integration.profile_once", "--run", "--directory", str(directory)]
    environment = runtime_environment(directory)
    with (directory / "controller.log").open("ab") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    launch = {"guard_pid": process.pid, "directory": str(directory), "command": command,
              "status": "launched", "maximum_seconds_including_kill_grace": 600}
    write_json(directory / "launch.json", launch)
    print(json.dumps(launch), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
