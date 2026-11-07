"""CPU-only native build/draft/Pi/bwrap/capture check. Never run a campaign.

Lead runs this after sync. All retained artifacts live under integration/checks.
The proxy identity is a nonfunctional synthetic sentinel, not a model endpoint.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import uuid

from .common import ROOT, NODE, bootstrap, runtime_environment, write_json, agent_environment
from .run_task import check, get_problem, task_configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("L1_P47", "L1_P48", "L1_P49"), default="L1_P47")
    parser.add_argument("--episodes", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    # No real credential enters this check or the native capture boundary.
    os.environ.pop("YJX_BRIDGE_KEY", None)
    root = ROOT / "integration/checks" / (args.task + "-" + uuid.uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(runtime_environment(root))
    tempfile.tempdir = os.environ["TMPDIR"]
    light = bootstrap()
    preflight = check(light, episodes=args.episodes)
    write_json(root / "preflight.json", preflight)
    if preflight["problems"]:
        raise RuntimeError("Dependency check failed; see " + str(root / "preflight.json"))
    from .adapters import install, render_contract
    from aka.contracts.content import SourceContent, WorkspaceFile
    from aka.light.runtime.catalog import PluginRegistry
    from aka.light.runtime.server import parse_gateway
    from aka.light.workspace.adaptive import PROTECTED_PATHS_ENV
    from aka.light.agent.runtime.process import run_bounded
    from aka.light.agent.home import prepare_agent_environment
    from aka.light.agent.sandbox import wrap_agent_command
    from aka.light.workspace.versions import save_version_record

    environment_file = root / "environment.md"
    environment_file.write_text(render_contract(args.episodes), encoding="utf-8")
    proxy = SimpleNamespace(key="SYNTHETIC_UPSTREAM_NO_AUTHORITY_" + uuid.uuid4().hex,
                            token="SYNTHETIC_PROXY_NO_AUTHORITY_" + uuid.uuid4().hex,
                            url="http://127.0.0.1:9/v1")
    config = task_configuration(args.task, {"purpose": "offline_configuration_check"}, episodes=args.episodes)
    problem = get_problem(args.task)
    # UUID only supplies configuration identity; there is no device lookup/call.
    gpu = {"index": 0, "uuid": "OFFLINE-NO-GPU", "name": "OFFLINE-NO-GPU", "device_node": "/dev/nvidia0"}
    light = install(light, config, root, proxy)
    campaign = agent = None
    report = {"status": "failed", "model_or_gpu_called": False}
    try:
        campaign, agent = light.build(problem, config, root, gpu, environment_file)
        assert campaign.name == campaign.problem.name == "assigned-kernel"
        assert campaign.verify_run_timeout == 7800
        assert campaign.sandbox_timeout >= 4 * 7800
        assert campaign.max_iters == campaign.request.settings.max_iters == args.episodes
        assert campaign.module_options.generate_memory is False
        campaign.ensure_framework_baseline()
        boundary = json.loads((root / "episode-limit.json").read_text())
        assert boundary["formal_episode_slots"] == boundary["max_version"] == campaign.max_iters == args.episodes
        assert agent.values["YJX_EPISODES"] == str(args.episodes)
        assert render_contract(args.episodes) in campaign.notes
        report["episode_limit"] = {"requested": args.episodes, "campaign_max_iters": campaign.max_iters,
                                  "boundary": boundary, "token_boundary": config["token_budget"]}
        registry = PluginRegistry(enabled=True, provider=campaign.tool_runtime.wiki_provider)
        workspace = campaign.workspace
        candidate = campaign.candidate_workspace
        candidate.initialize_at(workspace, SourceContent(files=(WorkspaceFile(
            "kernel.py", text=light.initial_source(problem)),)))
        candidate.install_files(workspace, campaign.problem.agent.files)
        candidate.install_runtime(workspace, plugin_registry=registry)
        subprocess.run(["git", "add", "."], cwd=workspace, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-qm", "Offline reference fixture, not an evaluation"],
                       cwd=workspace, check=True, capture_output=True)
        draft = candidate.open_draft(workspace, root / "draft", plugin_registry=registry)
        draft.prepare()
        protected = draft.prepare_session()
        assert "tools/sandbox_native.py" not in protected
        assert "skills/gpu-measurement" in protected
        services = campaign.tool_runtime.services
        assert callable(services.executor.review_source)
        report["runtime_review_binding"] = "trusted_executor_to_task_BudgetProxy"
        evaluation = services.experiments.evaluation
        # No physical executor is invoked. Prepare real native request objects only.
        options = parse_gateway(["--kind", "run", "--mode", "full", "--no-sync"])
        plan = evaluation.prepare(options, draft.root, {}, identity_key=b"offline", mode="leaderboard", repetitions=1)
        assert plan.operation == "evaluate" and plan.repetitions == 1
        assert plan.inputs["kernel.py"] == light.initial_source(problem).encode()
        def forbidden_execute(*args, **kwargs):
            raise RuntimeError("Physical evaluation forbidden in configuration check")
        verifier = services.acceptance.verifier(execute=forbidden_execute, hardware="A30",
            repeats=2, per_run_timeout=7800, timeout=campaign.sandbox_timeout)
        acceptance_argv = verifier.request_argv()
        (draft.root / verifier.BASELINE_PATH).parent.mkdir(parents=True, exist_ok=True)
        (draft.root / verifier.BASELINE_PATH).write_bytes(plan.inputs["kernel.py"])
        abba_plan = evaluation.prepare(parse_gateway(acceptance_argv), draft.root, {},
            identity_key=b"offline", mode="leaderboard", repetitions=1)
        assert abba_plan.operation == "same_allocation_abba"
        assert abba_plan.inputs[verifier.BASELINE_PATH] == plan.inputs["kernel.py"]
        assert "one shared input allocation" in verifier.agent_instructions(
            baseline_kernel_id="offline", measurement_repetitions=1)
        profile_options = parse_gateway(["--kind", "profile", "--sync", "profiles/offline"])
        profile_plan = evaluation.prepare(profile_options, draft.root, {},
            identity_key=b"offline", mode="leaderboard", repetitions=1)
        assert profile_plan.operation == "profile" and profile_plan.repetitions == 1
        from .profiling import prepare as prepare_profile
        profile_directory = root / "profile-configuration-only"
        profile_directory.mkdir()
        (profile_directory / "kernel.py").write_bytes(plan.inputs["kernel.py"])
        profile_command, profile_parent_env = prepare_profile(profile_directory, problem, config, gpu)
        assert "--driver-range" in profile_command and "--unshare-all" in profile_command
        assert "YJX_PROXY_TOKEN" not in profile_parent_env
        assert "YJX_BRIDGE_KEY" not in profile_parent_env
        wrapper_help = subprocess.run([sys.executable, "-B", str(profile_directory / "inputs/ncu_profile.py"),
                                       "--help"], capture_output=True, text=True, timeout=20)
        assert wrapper_help.returncode == 0 and "--driver-range" in wrapper_help.stdout
        report["profile_configuration"] = {"passed": True, "executed": False,
            "launch_manifest": str(profile_directory / "profile-launch.json")}
        # Verify native FACT_FIELDS preserves the nested anchor discriminator.
        fact = {"version": "v0", "quality_gate": {"kind": "reference-anchor", "all_pass": False,
                "eligible_for_success": False, "scope": "reference_only"}}
        record = save_version_record(workspace, 0, fact, generate_memory=False)
        assert json.loads(record.read_text())["quality_gate"] == fact["quality_gate"]

        # Real Pi loader, no HTTP session or model request. Guard network in JS.
        node_env = agent_environment(dict(os.environ) | agent.values)
        node_env.update(JITI_FS_CACHE="false", YJX_ENVIRONMENT_FILE=str(environment_file))
        loaded = subprocess.run([str(NODE), str(ROOT / "integration/check_pi.mjs"), str(ROOT)],
                                env=node_env, capture_output=True, text=True, timeout=60)
        if loaded.returncode:
            raise RuntimeError("Pi loader check failed: " + loaded.stderr[-2000:])
        report["pi_loader"] = json.loads(loaded.stdout)

        # Use real native managed bwrap assembly. Anonymous FD contains sentinels;
        # argv must not. Only node --version executes; no CLI prompt is supplied.
        env = node_env | {"ATREX_AGENT_CLI": "pi", "ATREX_EPISODE_WORKSPACE": str(draft.root),
            PROTECTED_PATHS_ENV: json.dumps(protected), "ATREX_AKA_RUNTIME_URL": "http://127.0.0.1:9",
            "ATREX_EPISODE_PRIVATE_PATHS": json.dumps([str(workspace), str(root / "private-runtime"),
                                                       str(workspace / ".git")]),
            "ATREX_SESSION_CAPTURE_DIR": str(root / "capture"), "ATREX_SESSION_CAPTURE": "1"}
        env["ATREX_AGENT_READ_ONLY_PATHS"] = json.dumps([
            *json.loads(env["ATREX_AGENT_READ_ONLY_PATHS"]), str(ROOT / "integration/check_pi.mjs")])
        prepared = prepare_agent_environment(draft.root, env, "offline")
        command = [str(NODE), "--version"]
        launch, view = wrap_agent_command(command, draft.root, prepared)
        try:
            assert proxy.key not in json.dumps(launch.command) and proxy.token not in json.dumps(launch.command)
            assert launch.pass_fds and launch.environment["YJX_PROXY_TOKEN"] == proxy.token
            report["sandbox_argv"] = launch.command
        finally:
            launch.close()
            if view:
                view.close()
        stdout, stderr, code, timed_out = run_bounded(command, draft.root, 30, env=prepared)
        if code or timed_out or stdout.strip() != "v22.23.2":
            raise RuntimeError("Native bwrap node probe failed: " + stderr[-2000:])
        sandbox_check = [str(NODE), str(ROOT / "integration/check_pi.mjs"), str(ROOT), "--sandbox"]
        stdout, stderr, code, timed_out = run_bounded(sandbox_check, draft.root, 60, env=prepared)
        if code or timed_out:
            raise RuntimeError("Native bwrap Pi configuration probe failed: " + stderr[-2000:])
        report["sandbox_pi_loader"] = json.loads(stdout)
        if not list((root / "capture").glob("run-*/conversation.jsonl")):
            raise RuntimeError("Native capture probe produced no conversation artifact")
        report.update(status="passed", native_build=True, native_draft=True,
                      evaluation_plan=True, native_abba_plan=True,
                      native_bwrap_node=True, protected_paths=list(protected))
        # Scan this check's artifacts only. Never output matched secret bytes.
        needles = (proxy.key.encode(), proxy.token.encode())
        leaked = [str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and not p.is_symlink() and any(n in p.read_bytes() for n in needles)]
        if leaked:
            report.update(status="failed", credential_leak_paths=leaked)
            raise RuntimeError("Synthetic credential found in check artifacts")
        report["sentinel_scan"] = "passed_for_offline_probe_only"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        if campaign is not None:
            campaign.close_runtime()
        if agent is not None:
            agent.close()
        write_json(root / "result.json", report)
        print(json.dumps({"status": report["status"], "evidence": str(root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
