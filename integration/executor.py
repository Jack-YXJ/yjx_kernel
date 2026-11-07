"""Use baseline Executor lifecycle and Atrex gateway/ABBA; dispatch strict harness."""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid

from .common import ROOT, digest, write_json
from .evaluation import Evaluation


def executor_class(native):
    from baseline.execution import compute_processes, group_members, run_process

    class Executor(native.Executor):
        def invoke(self, source, *, operation="evaluate", deadline=None, live=lambda: True,
                   anchor=False, **unused):
            import fcntl
            if operation != "evaluate":
                raise ValueError("Profiling/dev have no strict-harness adapter; no fallback")
            deadline = min(deadline or float("inf"), time.monotonic() + self.config["evaluation_timeout"])
            directory = self.root / "evaluations" / uuid.uuid4().hex
            directory.mkdir(parents=True)
            (directory / "kernel.py").write_bytes(source)
            (directory / "reference.py").write_text(self.problem["source"], encoding="utf-8")
            kind = "reference-anchor" if anchor else "candidate"
            request = {"directory": str(directory), "kind": kind, "device": self.gpu["index"],
                       "seed": self.config["seed"], "config": self.config["harness_config"],
                       "metadata": self.config["metadata"]}
            write_json(directory / "request.json", request)
            command = [sys.executable, "-B", "-m", "integration.worker", "--request", str(directory / "request.json")]
            environment = {key: value for key, value in os.environ.items()
                           if key in {"PATH", "HOME", "TMPDIR", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"}
                           or key.startswith(("XDG_", "TORCH", "TRITON", "CUDA_CACHE"))}
            environment.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
            status = {"status": "queued", "kind": kind, "candidate_sha256": digest(source),
                      "command": command, "environment": environment, "gpu": self.gpu,
                      "started_at": time.time(), "candidate_boundary": "harness.sandbox"}
            write_json(directory / "status.json", status)
            lock_path = ROOT / ".cache/integration" / (self.gpu["uuid"] + ".lock")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with lock_path.open("a") as lock:
                    queue_deadline = min(deadline, time.monotonic() + self.config["queue_timeout"])
                    while True:
                        if not live() or time.monotonic() >= queue_deadline:
                            raise TimeoutError("GPU queue deadline exceeded")
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            time.sleep(0.2)
                    while compute_processes(self.gpu["uuid"]):
                        if not live() or time.monotonic() >= queue_deadline:
                            raise TimeoutError("Selected GPU has an external compute process")
                        time.sleep(0.5)
                    last_poll = 0.0

                    def monitor(pgid):
                        nonlocal last_poll
                        if time.monotonic() - last_poll < 1:
                            return False
                        last_poll = time.monotonic()
                        return bool(compute_processes(self.gpu["uuid"]) - group_members(pgid))

                    process, failure = run_process(command, directory, environment,
                        deadline=deadline, live=live, monitor=monitor)
                    if compute_processes(self.gpu["uuid"]):
                        failure = "gpu_interference"
                result = None
                prefix = "[test_kernel] RESULT_JSON="
                for line in reversed(process.stdout.splitlines()):
                    if line.startswith(prefix):
                        result = json.loads(line[len(prefix):])
                        break
                if failure or result is None:
                    raise RuntimeError(failure or "controller_failed_see_stdout_stderr")
                status.update(status="ok" if process.returncode == 0 else "failed",
                              exit_code=process.returncode, result=result, finished_at=time.time())
                write_json(directory / "status.json", status)
                return result, directory
            except Exception as error:
                write_json(directory / "status.json", {**status, "status": "failed",
                    "error_type": type(error).__name__, "reason": str(error), "finished_at": time.time()})
                raise

        def run_gateway(self, command, cwd, environment, control):
            from aka.light.runtime.server import parse_gateway
            from aka.light.experiment.store import JOB_ROOT_ENV
            from aka.light.evaluation.public_result import PREFIXES
            from aka.legacy.evaluation.abba import verification_schedule
            if command[1:4] == ["-B", "-m", "integration.wiki_runner"]:
                control.acquire_slot()
                try:
                    process, failure = run_process(command, cwd, environment,
                        deadline=control.deadline, live=control.is_live)
                    if failure:
                        raise RuntimeError("Wiki bridge " + failure)
                    return process
                finally:
                    control.release_slot()
            args = parse_gateway(command[2:])
            plan = Evaluation(self.problem, self.config).prepare(args, Path(cwd), environment,
                identity_key=b"", mode="leaderboard", repetitions=1)
            control.acquire_slot()
            try:
                source = plan.inputs["kernel.py"]
                v0 = (self.problem["source"] + "\nModelNew = Model\n").encode()
                if plan.operation == "same_allocation_abba":
                    rows, schedule = [], verification_schedule(args.comparison_repeats)
                    for step in schedule:
                        incumbent = step["revision"] == "incumbent"
                        selected = plan.inputs[args.baseline_path] if incumbent else source
                        measured, _ = self.invoke(selected, anchor=incumbent and selected == v0,
                            deadline=min(control.deadline, time.monotonic() + args.comparison_run_timeout),
                            live=control.is_live)
                        rows.append(dict(step, result=measured))
                        valid = measured["all_pass"] or (incumbent and measured["kind"] == "reference-anchor"
                                                          and measured["correct"] and measured["reference_valid"])
                        if not valid:
                            break
                    passed = len(rows) == len(schedule) and all(
                        row["result"]["all_pass"] or (row["revision"] == "incumbent"
                        and row["result"]["kind"] == "reference-anchor" and row["result"]["correct"])
                        for row in rows)
                    result = {"correct": passed, "comparison": {"method": "abba", "repeats": args.comparison_repeats},
                              "measurements": rows, "comparison_statistic": "median_of_full_harness_run_medians"}
                    if passed:
                        for side, label in (("baseline", "incumbent"), ("candidate", "candidate")):
                            samples = [r["result"] for r in rows if r["revision"] == label]
                            latency = statistics.median(r["latency_us_geomean"] for r in samples)
                            metrics = {k: v for k, v in samples[-1].items()
                                       if k not in {"speedup", "speedup_vs_ref_geomean", "speedup_vs_compile"}}
                            result[side] = dict(metrics, latency_us_geomean=latency,
                                latency_us_arith_mean=latency, latency_us_by_shape={"original": latency},
                                measurement_evidence=[r["harness_evidence"] for r in samples])
                        result["speedup"] = result["baseline"]["latency_us_geomean"] / result["candidate"]["latency_us_geomean"]
                    else:
                        result["reason"] = rows[-1]["result"].get("reason") or "comparison_incomplete"
                else:
                    # Exact V0 is always visibly a reference; it is never candidate success.
                    result, _ = self.invoke(source, anchor=source == v0,
                                            deadline=control.deadline, live=control.is_live)
                    from aka.light.evaluation.gateway import _record_episode_evaluation
                    _record_episode_evaluation(Path(cwd), result, gateway_kind="run")
                successful = result.get("all_pass", result.get("correct", False)) is True
                if result.get("kind") == "reference-anchor":
                    successful = result["reference_valid"] and result["correct"]
                job = {"status": "succeeded", "result": result}
                receipt = Path(environment[JOB_ROOT_ENV]) / "jobs" / uuid.uuid4().hex / "state.json"
                write_json(receipt, {"phase": "terminal", "identity": {"kind": "yjx_harness", "request": plan.request},
                    "process": {"returncode": 0, "stdout": json.dumps(job), "stderr": ""}})
                return subprocess.CompletedProcess(command, 0 if successful else 1,
                    PREFIXES[plan.operation] + json.dumps(result, allow_nan=False) + "\n", "")
            finally:
                control.release_slot()

    return Executor
