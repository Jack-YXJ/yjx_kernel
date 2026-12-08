"""Map strict harness evidence onto Atrex fields without weakening acceptance."""
from __future__ import annotations

import math
from pathlib import Path

from .common import ROOT, digest, read_json


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Missing/nonpositive measured latency")
    return value


def adapt_result(raw, *, source_sha256, evidence_file, contract_sha256):
    """V0 can be a valid reference but NEVER all_pass/eligible custom success."""
    anchor = raw.get("kind") == "reference-anchor"
    if not anchor and raw.get("candidate_sha256") != source_sha256:
        raise ValueError("Harness candidate identity mismatch")
    if raw.get("contract_sha256") != contract_sha256:
        raise ValueError("Harness contract identity mismatch")
    passed = (not anchor and raw.get("valid") is True and raw.get("all_pass") is True
              and raw.get("correct") is True and raw.get("eligible_for_success") is True
              and raw.get("fresh_process_verified") is True)
    inner_ok = (not anchor and raw.get("eval_tier") == "inner" and raw.get("status") == "inner_passed"
                and raw.get("valid") is True and raw.get("all_pass") is True and raw.get("correct") is True)
    reference_ok = anchor and raw.get("reference_valid") is True and raw.get("status") == "reference_anchor"
    failure = raw.get("failure") or {}
    result = {"all_pass": passed, "inner_pass": inner_ok, "eval_tier": raw.get("eval_tier", "final"),
              "correct": passed or inner_ok or reference_ok, "valid": passed or inner_ok,
              "eligible_for_success": passed, "reference_valid": raw.get("reference_valid") is True,
              "kind": raw.get("kind"),
              "candidate_sha256": source_sha256, "reference_sha256": raw.get("reference_sha256"),
              "contract_sha256": contract_sha256, "harness_evidence": str(evidence_file),
              "harness_evidence_sha256": digest(Path(evidence_file).read_bytes()),
              "correctness_total": raw.get("correctness_total"),
              "correctness_passed": raw.get("correctness_passed"),
              "latency_us_by_shape": {}, "latency_us_geomean": None,
              "reason": failure.get("reason"), "failures": [failure] if failure else [],
              "timing_statistic": "median", "speedup": raw.get("speedup"),
              "review_status": raw.get("review_status"), "harness_status": raw.get("status")}
    if not (passed or inner_ok or reference_ok):
        result["reason"] = result["reason"] or "incomplete_harness_evidence"
        if not result["failures"]:
            result["failures"] = [result["reason"]]
        return result
    latency = raw["latency_ms"]
    eager, compiled = positive(latency["eager"]), positive(latency["compile"])
    measured = eager if anchor else positive(latency["candidate"])
    micros = measured * 1000
    result.update(latency_us_geomean=micros, latency_us_arith_mean=micros,
                  latency_us_by_shape={"original": micros},
                  reference_runtime_stats={"median": eager, "unit": "ms", "statistic": "median"},
                  compile_runtime_stats={"median": compiled, "unit": "ms", "statistic": "median"},
                  speedup_vs_ref_geomean=eager / measured,
                  speedup_vs_compile=compiled / measured,
                  primary_measurement=raw.get("primary_measurement", "reference_anchor"))
    return result


class Evaluation:
    def __init__(self, problem, config):
        self.problem, self.config = problem, config

    def prepare(self, args, staged, environment, *, identity_key, mode, repetitions):
        from aka.light.evaluation.provider import EvaluationPlan
        from aka.light.workspace.files import read_input
        from harness.contract import canonical_hash, load_contract
        profile = args.kind == "profile"
        if args.kind not in {"run", "profile"}:
            raise ValueError("Only full fixed harness run and full-forward NCU profile are supported")
        for name in ("env", "input", "evaluation_input_path", "evaluation_shapes_path", "shape_id",
                     "command", "profiler", "profile_counter", "kernel_regex", "top_kernels",
                     "kernel_name", "launch_skip", "launch_count", "profile_shape_id", "arch",
                     "sanitize", "requirement", "deps_mode"):
            if getattr(args, name, None):
                raise ValueError("Cannot override fixed harness policy: " + name)
        if (not profile and args.evaluation_mode != "full") or args.timed_runs is not None:
            raise ValueError("Full correctness and timing contract is mandatory")
        if profile:
            if (not self.config.get("profiling_enabled") or args.evaluation_mode is not None
                    or args.baseline_path or args.multi_seed is not None or args.profile_level != "sol"):
                raise ValueError("Profile uses only the pinned complete-forward driver; no evaluator overrides")
            from .profiling import output_path
            output_path(args)  # Validate the Agent-visible artifact destination.
        elif args.profile_source:
            raise ValueError("--profile-source requires --kind profile")
        if args.multi_seed is not None and not (args.baseline_path and args.multi_seed == 0):
            raise ValueError("No random-seed override")
        if args.baseline_path and (args.comparison_repeats != 2 or args.comparison_run_timeout != 7800):
            raise ValueError("Use the exact native acceptance request (2 repeats, 7800s per full run)")
        source = read_input(Path(staged), "kernel.py")
        if not 0 < len(source) <= 2 * 1024 * 1024:
            raise ValueError("Candidate source must contain 1 byte to 2 MiB")
        contract = load_contract(self.config["harness_config"])
        inputs = {"kernel.py": source, "reference.py": self.problem["source"].encode(),
                  "evaluator.py": Path(__file__).read_bytes(),
                  "contract.json": Path(self.config["harness_config"]).read_bytes()}
        for directory in (ROOT / "harness", ROOT / "integration"):
            for path in sorted(directory.glob("*.py")):
                inputs["trusted/" + directory.name + "/" + path.name] = path.read_bytes()
        if args.baseline_path:
            inputs[args.baseline_path] = read_input(Path(staged), args.baseline_path)
        operation = "profile" if profile else ("same_allocation_abba" if args.baseline_path else "evaluate")
        policy = {"evaluator": "yjx_harness", "contract_sha256": canonical_hash(contract),
                  "mode": "full", "seed": self.config["seed"], "statistic": "median",
                  "warmup": contract["warmup"], "timing_trials": contract["measure"],
                  "random_trials": contract["random_trials"], "fresh_processes": 2,
                  "boundary_shapes": contract["input_rule"]["boundary_shapes"]}
        options = {"evaluation_policy": policy, "baseline_path": args.baseline_path or "",
                   "comparison_repeats": args.comparison_repeats,
                   "comparison_run_timeout": args.comparison_run_timeout,
                   "gpu": self.config["gpu_uuid"], "evaluation_mode": "full"}
        if args.baseline_path:
            from .abba import PROTOCOL
            options["comparison_protocol"] = PROTOCOL
            options["prerequisite"] = "complete_strict_gates_bound_to_source_reference_contract_seed_gpu_code"
        if profile:
            from .profiling import BASELINE, NCU
            for name in ("resources.py", "kernelbench/task.py", "kernelbench/profile_driver.py",
                         "kernelbench/profile_wrapper.py", "patches/profile-driver-range.patch"):
                inputs["trusted/profile/" + name] = (BASELINE / name).read_bytes()
            profiler = ROOT / "vendor/atrex-kernel-agent/src/aka/legacy/evaluation/ncu_profile.py"
            inputs["trusted/profile/ncu_profile.py"] = profiler.read_bytes()
            options.update(evaluation_mode=None, profile_source=args.profile_source,
                profile_protocol="ncu_full_forward_driver_range_v1", ncu_path=str(NCU),
                ncu_executable_sha256=digest(NCU.read_bytes()),
                profile_scope="all_kernels_in_complete_forward", correctness_measured=False)
        request = {"operation": operation, "inputs": {k: digest(v) for k, v in inputs.items()},
                   "options": options, "supervisor_policy": {"mode": mode, "repetitions": 1}}
        return EvaluationPlan(request, inputs, 1, {})

    def project(self, process, plan, **kwargs):
        return {"exit_code": process.returncode, "stdout": process.stdout, "stderr": process.stderr}

    def result(self, response, operation):
        from aka.light.evaluation.provider import result_from_response
        return result_from_response(response, operation)

    def aggregate(self, samples, plan):
        if len(samples) != 1:
            raise ValueError("Harness already performs independent retest; unexpected external aggregation")
        return samples[0]
