"""Use baseline Executor lifecycle and Atrex gateway/ABBA; dispatch strict harness."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .common import ROOT, digest, write_json
from .evaluation import Evaluation


def executor_class(native, *, review_source=None):
    from baseline.execution import compute_processes, group_members, run_process

    class Executor(native.Executor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.full_gates = {}
            self.review_source = review_source

        def invoke(self, source, *, operation="evaluate", deadline=None, live=lambda: True,
                   anchor=False, collect_source=False, incumbent=None, gates=None,
                   schedule=None, per_run_timeout=None, **unused):
            import fcntl
            if operation not in {"evaluate", "profile", "abba"}:
                raise ValueError("Only fixed evaluation and full-forward NCU profiling are supported")
            limit = self.config["profile_timeout" if operation == "profile" else "evaluation_timeout"]
            if operation == "abba":
                limit = len(schedule) * per_run_timeout + 30
            deadline = min(deadline or float("inf"), time.monotonic() + limit)
            directory = self.root / {"profile": "profiles", "evaluate": "evaluations", "abba": "comparisons"}[operation] / uuid.uuid4().hex
            directory.mkdir(parents=True)
            (directory / "kernel.py").write_bytes(source)
            (directory / "reference.py").write_text(self.problem["source"], encoding="utf-8")
            from .static_review import check_source, StaticGateRejected
            reference_anchor = anchor or (operation == "profile" and source == (
                self.problem["source"] + "\nModelNew = Model\n").encode())
            try:
                review = check_source(source, self.problem, self.config, directory,
                                      reviewer=self.review_source, anchor=reference_anchor)
            except StaticGateRejected as error:
                from aka.light.runtime.request_errors import AgentRequestError
                raise AgentRequestError("Candidate static gate did not approve execution",
                    code=error.code, candidate_sha256=digest(source), gate_decision="not_approved") from None
            kind = "reference-anchor" if anchor else "candidate"
            request = {"directory": str(directory), "kind": kind, "device": self.gpu["index"],
                       "seed": self.config["seed"], "config": self.config["harness_config"],
                       "metadata": self.config["metadata"], "review": review}
            write_json(directory / "request.json", request)
            command = [sys.executable, "-B", "-m", "integration.worker", "--request", str(directory / "request.json")]
            environment = {key: value for key, value in os.environ.items()
                           if key in {"PATH", "HOME", "TMPDIR", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"}
                           or key.startswith(("XDG_", "TORCH", "TRITON", "CUDA_CACHE"))}
            environment.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
            if operation == "profile":
                from .profiling import prepare
                command, environment = prepare(directory, self.problem, self.config, self.gpu,
                                               collect_source=collect_source, review=review)
                kind = "profile"
            elif operation == "abba":
                from .abba import prepare
                command, environment = prepare(directory, source, incumbent, gates, self.problem, self.config,
                    self.gpu, schedule=schedule, per_run_timeout=per_run_timeout)
                kind = "gated_single_process_shared_input_abba"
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
                prefix = {"profile": "[sandbox] PROFILE_JSON=", "abba": "[sandbox] ABBA_JSON=",
                          "evaluate": "[test_kernel] RESULT_JSON="}[operation]
                for line in reversed(process.stdout.splitlines()):
                    if line.startswith(prefix):
                        result = json.loads(line[len(prefix):])
                        break
                if failure or result is None:
                    raise RuntimeError(failure or "controller_failed_see_stdout_stderr")
                if operation == "profile":
                    from .profiling import result as profile_result
                    if process.returncode:
                        result.update(status="failed", passed=False)
                    result = profile_result(result, directory)
                elif operation == "abba":
                    from .abba import result as abba_result
                    if process.returncode:
                        raise RuntimeError("Shared-input ABBA worker failed; raw evidence retained")
                    result = abba_result(result, directory, self.config)
                elif process.returncode == 0 and (result.get("all_pass") is True
                        or result.get("kind") == "reference-anchor" and result.get("reference_valid") is True):
                    self.full_gates[digest(source)] = result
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
                if plan.operation == "profile":
                    from .profiling import publish
                    result, directory = self.invoke(source, operation="profile", collect_source=args.profile_source,
                        deadline=control.deadline, live=control.is_live)
                    publish(directory, cwd, args)
                elif plan.operation == "same_allocation_abba":
                    selected = {"candidate": source, "incumbent": plan.inputs[args.baseline_path]}
                    gates = {}
                    for side, content in selected.items():
                        gate = self.full_gates.get(digest(content))
                        if gate is None:
                            gate, _ = self.invoke(content, anchor=side == "incumbent" and content == v0,
                                                  deadline=control.deadline, live=control.is_live)
                        if (gate.get("correct") is not True or not (gate.get("all_pass") is True
                                or side == "incumbent" and content == v0 and gate.get("reference_valid") is True)):
                            from aka.light.runtime.request_errors import AgentRequestError
                            raise AgentRequestError("Strict gate failed; no ABBA timing was dispatched",
                                code="candidate_correctness_failed", side=side,
                                harness_evidence=gate.get("harness_evidence"))
                        gates[side] = gate
                    from .abba import validate_gate
                    for side, content in selected.items():
                        validate_gate(gates[side], content, self.problem, self.config, self.gpu,
                                      anchor=side == "incumbent" and content == v0)
                    result, _ = self.invoke(source, operation="abba", incumbent=selected["incumbent"],
                        gates=gates, schedule=verification_schedule(args.comparison_repeats),
                        per_run_timeout=args.comparison_run_timeout,
                        deadline=control.deadline, live=control.is_live)
                else:
                    # Exact V0 is always visibly a reference; it is never candidate success.
                    result, _ = self.invoke(source, anchor=source == v0,
                                            deadline=control.deadline, live=control.is_live)
                    from aka.light.evaluation.gateway import _record_episode_evaluation
                    _record_episode_evaluation(Path(cwd), result, gateway_kind="run")
                successful = result.get("all_pass", result.get("correct", False)) is True
                if plan.operation == "profile":
                    successful = result.get("passed") is True and result.get("status") == "succeeded"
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
