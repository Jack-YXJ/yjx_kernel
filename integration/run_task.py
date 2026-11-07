"""Minimal executable entry: pinned baseline.light.build -> native campaign.run."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .common import (ROOT, PYTHON, NODE, PI, MODEL, bootstrap, confined,
                     digest, read_json, runtime_environment, write_json, episode_count)


def check(light, *, episodes=3):
    """CPU-only imports, signatures and file checks; no model/GPU requests."""
    from harness.evaluate import evaluate
    from harness.contract import load_contract
    from aka.light.agent.provider import AgentOptions
    from aka.light.workflow.campaign import ManagedCampaign
    from aka.light.agent.runtime.adapter import PiAdapter
    from .resources import verify
    from .profiling import NCU
    required = {"reference", "candidate", "output", "device", "seed", "config", "metadata", "kind"}
    if not required <= set(inspect.signature(evaluate).parameters):
        raise RuntimeError("Harness evaluate interface changed")
    contract = load_contract(ROOT / "harness/contract.json")
    checks = {"python": sys.version.split()[0], "baseline_build": str(inspect.signature(light.build)),
        "native_campaign": issubclass(light.Campaign, ManagedCampaign),
        "native_pi_adapter": issubclass(light.BaselinePiAdapter, PiAdapter),
        "agent_options": AgentOptions(sandbox="bwrap").sandbox,
        "harness_signature": str(inspect.signature(evaluate)),
        "contract_id": contract["contract_id"], "contract_freeze_status": contract["freeze_status"],
        "model": MODEL, "reasoning_effort": "high", "token_boundary": 512000,
        "episodes": episode_count(episodes), "GPU_or_model_called": False, "problems": []}
    try:
        from agent.runtime_review import review_static
        review_parameters = {"task_id", "source", "source_id", "reference", "reference_id", "contract_id",
                             "supported_domain", "numerical_contract", "findings", "call_model", "audit_dir"}
        if not review_parameters <= set(inspect.signature(review_static).parameters):
            checks["problems"].append("Runtime static reviewer interface changed")
        checks["runtime_static_reviewer"] = "agent.runtime_review.review_static via task BudgetProxy"
    except ImportError:
        checks["problems"].append("Missing agent.runtime_review; Lead must sync the helper before pilot")
    if Path(sys.executable).absolute() != PYTHON:
        checks["problems"].append("Use the pinned /data/weiruiyang2024/starmind/.venv/bin/python -B")
    for path in (NODE, PI / "dist/cli.js", PI / "node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js"):
        if not path.is_file():
            checks["problems"].append("Missing dependency: " + str(path))
    if (PI / "package.json").exists():
        checks["pi_version"] = read_json(PI / "package.json")["version"]
        if checks["pi_version"] != "0.85.1":
            checks["problems"].append("Pi version mismatch")
    if NODE.exists():
        checks["node_version"] = subprocess.check_output([str(NODE), "--version"], text=True, timeout=10).strip()
        if checks["node_version"] != "v22.23.2":
            checks["problems"].append("Node version mismatch")
    if not shutil.which("bwrap"):
        checks["problems"].append("bwrap missing; no sandbox=none fallback")
    checks["ncu_path"] = str(NCU)
    if not NCU.is_file():
        checks["problems"].append("Pinned NCU executable missing; profiling must remain available")
    try:
        manifest = verify()
        checks["resource_trees"] = {k: v["git_tree"] for k, v in manifest["resources"].items()}
    except (OSError, ValueError, RuntimeError) as error:
        checks["problems"].append("Static resources not prepared/verified: " + str(error))
    # CPU package metadata only. Importing torch is not needed here.
    from importlib.metadata import version
    for name, expected in (("torch", "2.9.1"), ("triton", "3.5.1")):
        checks[name] = version(name)
        if checks[name].split("+")[0] != expected:
            checks["problems"].append(name + " version mismatch")
    return checks


def get_problem(identifier):
    from baseline.kernelbench.task import task
    number = identifier.split("_P")[1]
    files = sorted((ROOT / "vendor/KernelBench/KernelBench/level1").glob(number + "_*.py"))
    if len(files) != 1:
        raise RuntimeError("Missing/ambiguous pinned reference file: " + identifier)
    problem = task(files[0].relative_to(ROOT / "vendor/KernelBench").as_posix())
    from harness.contract import load_contract
    expected = load_contract()["input_rule"]["references"].get(problem["reference_sha256"])
    if expected != identifier:
        raise RuntimeError("Reference does not match source-bound harness rule")
    return problem


def task_configuration(task_id, metadata, *, episodes=3):
    from .profiling import NCU
    return {"task_id": task_id, "token_budget": 512000, "episodes": episode_count(episodes), "seed": 42,
            "precision": "float32", "warmup": 10, "correctness_trials": 5, "timing_trials": 100,
            "discard_first": 0, "evaluation_timeout": 7800, "verify_repeats": 2,
            "queue_timeout": 300, "profiling_enabled": True, "ncu_path": str(NCU), "profile_timeout": 1200,
            "runtime_static_review": {"enabled": True, "model": MODEL, "reasoning_effort": "high",
                "budget": "shared_task_BudgetProxy", "scope": "static_ambiguities_only",
                "cache": "this_task_source_reference_contract", "final_verifier_replaced": False},
            "harness_config": str(ROOT / "harness/contract.json"), "metadata": metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("L1_P47", "L1_P48", "L1_P49"))
    parser.add_argument("--run-id")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--condition", choices=("C0", "C1", "C2", "C3"), default="C0")
    parser.add_argument("--order", default="pilot")
    parser.add_argument("--episodes", type=int, choices=(1, 3), default=3,
                        help="Formal episode limit; default 3, initial cost pilot explicitly uses 1")
    parser.add_argument("--check", action="store_true", help="CPU-only dependency/interface/resource checks")
    args = parser.parse_args()
    # The trusted proxy alone retains the upstream key in memory. Atrex/Pi
    # capture and child environment cannot read it, including through os.environ.
    bridge_key = os.environ.pop("YJX_BRIDGE_KEY", None)
    light = bootstrap()
    checks = check(light, episodes=args.episodes)
    if args.check:
        print(json.dumps(checks, ensure_ascii=False, indent=2))
        return 2 if checks["problems"] else 0
    if not args.task or not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", args.run_id):
        parser.error("--task and a simple --run-id are required")
    if args.condition != "C0":
        raise RuntimeError("Experience adapter not connected; refusing to mislabel C1/C2/C3 as C0")
    if args.device < 0 or checks["problems"]:
        raise RuntimeError("Preflight blocked: " + json.dumps(checks["problems"]))
    if not bridge_key or len(bridge_key) < 24:
        raise RuntimeError("YJX_BRIDGE_KEY must be supplied only through the launch environment")
    # Opaque directory avoids exposing condition/task/order labels in agent cwd.
    identity = digest(json.dumps([args.run_id, args.task, args.condition, args.order]).encode())[:24]
    task_root = confined(ROOT / "runs/integration" / identity)
    task_root.mkdir(parents=True, exist_ok=False)  # no silent restart/reset of unresolved usage
    os.environ.update(runtime_environment(task_root))
    import tempfile
    tempfile.tempdir = os.environ["TMPDIR"]
    problem = get_problem(args.task)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    metadata = {"git_commit": revision, "model": MODEL, "model_parameters": {
                    "reasoning_effort": "high", "provider": "openai", "service_tier": "default",
                    "fast_mode": False, "ultrafast_mode": False},
                "condition": args.condition, "task_id": args.task, "order": args.order, "run_id": args.run_id,
                "resource_limits": {"episodes": args.episodes, "token_boundary": 512000},
                "budget_stratum": f"episodes-{args.episodes}_tokens-512000"}
    config = task_configuration(args.task, metadata, episodes=args.episodes)
    write_json(task_root / "preflight.json", checks)
    write_json(task_root / "manifest.json", {"metadata": metadata, "configuration": config,
        "command": [sys.executable, "-B", "-m", "integration.run_task", *sys.argv[1:]],
        "integration_sha256": {p.name: digest(p.read_bytes()) for p in (ROOT / "integration").glob("*.py")},
        "extension_sha256": digest((ROOT / "integration/pi_extension.ts").read_bytes()),
        "initial_source": "mechanical reference plus ModelNew alias; no pilot candidate",
        "baseline_flow": "baseline.light.build / ManagedCampaign / PiAdapter / Executor"})
    from .adapters import render_contract, install
    # Common prompt contains no experiment transport labels, task ID, or run ID.
    environment_file = task_root / "environment.md"
    environment_file.write_text("Target: NVIDIA A30, sm_80; Python 3.12, PyTorch 2.9.1, Triton 3.5.1.\n"
        + render_contract(args.episodes) + "\nModel and reasoning are fixed across conditions.\n", encoding="utf-8")
    # This query selects an actual physical identity; the Executor checks occupancy again.
    gpu_line = subprocess.check_output(["nvidia-smi", "-i", str(args.device),
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
        "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
    fields = [x.strip() for x in gpu_line.split(",")]
    if len(fields) != 7 or fields[0] != str(args.device) or "A30" not in fields[2]:
        raise RuntimeError("Pinned A30 target required")
    from harness.sandbox import gpu_binding
    xml = subprocess.check_output(["nvidia-smi", "-i", str(args.device), "-q", "-x"], text=True, timeout=20)
    gpu = dict(gpu_binding(gpu_line, args.device, xml), name=fields[2], driver_version=fields[6],
               identity_xml_sha256=digest(xml.encode()))
    write_json(task_root / "gpu.json", gpu)
    from .budget_proxy import BudgetProxy, Ledger
    ledger = Ledger(task_root / "budget.json")
    campaign = agent = None
    result = {"task_id": args.task, "status": "failed", "run_directory": str(task_root),
              "episode_limit": args.episodes, "budget_stratum": metadata["budget_stratum"]}
    try:
        with BudgetProxy(ledger, bridge_key) as proxy:
            light = install(light, config, task_root, proxy)
            campaign, agent = light.build(problem, config, task_root, gpu, environment_file)
            try:
                reason = campaign.run()  # the ONLY optimization loop; entirely native Atrex
                budget = ledger.read()
                if budget["unknown"] or budget["inflight"] or budget["overshoot"]:
                    raise RuntimeError("Campaign stopped with unresolved/exceeded usage; no completion claim")
                state = read_json(task_root / "workspace/.atrex_long_horizon/state.json")
                result.update(status="completed", stop_reason=reason, budget=budget,
                              episodes=state["episodes"], promotions=state["accepted"],
                              attempts=state["attempts"], review_status="pending_independent_verification")
            finally:
                try:
                    if campaign is not None:
                        campaign.close_runtime()
                finally:
                    if agent is not None:
                        agent.close()
    except Exception as error:
        # Do not log exception bodies that could contain captured requests.
        result.update(error_type=type(error).__name__, budget=ledger.read(),
                      failure="Native campaign failed; inspect retained runtime/evaluation/usage evidence")
        write_json(task_root / "result.json", result)
        raise
    write_json(task_root / "result.json", result)
    print(json.dumps({"status": result["status"], "run_directory": str(task_root),
                      "promotions": result["promotions"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
