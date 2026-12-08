"""Scoped seams for the pinned baseline.light.build; all native control stays intact."""
from __future__ import annotations

import ast
from dataclasses import replace
import difflib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import (ROOT, NODE, PI, MODEL, PROVIDER, PINS, agent_environment,
                     digest, read_json, write_json, episode_count)
from .budget_proxy import unresolved_exhausted
from .evaluation import Evaluation
from .executor import executor_class
from . import resources

CONTRACT_TEXT = (
    "Fixed yjx harness: full evaluation only, FP32 atol=rtol=1e-4, finite outputs, "
    "5 random original-shape inputs plus 4 legal boundary shapes in EACH of 2 fresh candidate processes; "
    "10 warmups and 100 CUDA-event samples using the median, identical original timing input for "
    "eager/torch.compile/candidate, primary candidate timing from the independent second process. "
    "Report eager and compile speedups separately. V0 is a reference anchor and never a custom success. "
    "CRITICAL: Submit ONLY ModelNew and native Triton code in kernel.py. DO NOT retain the reference Model, get_inputs(), "
    "or PyTorch computational helpers in kernel.py (the static scanner checks the ENTIRE file, and any torch.sum/mean/max "
    "or reference definitions will trigger an immediate hard rejection before GPU execution). Allocation via torch.empty, "
    "empty_like, new_empty, view, and reshape is permitted. "
    "No shape/seed/precision/evaluator overrides, output caching, test detection, skipped computation, "
    "or extra-stream timing evasion. OS-isolated harness workers own GPU execution. "
    "Use python3 -B tools/sandbox.py --kind run --mode full --no-sync for full evaluation. "
    "For measured hardware evidence use python3 -B tools/sandbox.py --kind profile --sync profiles/NAME "
    "[--profile-source]. NCU profiles all kernels of one complete forward after 10 warmups. "
    "Profile metrics never replace correctness, independent latency timing, or ABBA; custom Dev is unavailable. "
    "At most 3 formal episodes. No promotion is a legitimate negative result."
)


def render_contract(episodes=3, task_contract=None):
    episodes = episode_count(episodes)
    limit = f"At most {episodes} formal episode" + ("s." if episodes != 1 else ".")
    base = CONTRACT_TEXT.replace("At most 3 formal episodes.", limit)
    if task_contract is not None:
        rule = task_contract.get("input_rule", {})
        shape = rule.get("original_shape")
        dist = rule.get("distribution")
        timed_shape = task_contract.get("timed_shape", "original")
        base += (
            f"\nWorkload contract: timed_shape={timed_shape} {shape}, "
            f"distribution={dist}, init_inputs={rule.get('init_inputs')}. "
            "Profile runs may measure original reference dimensions; profile metrics never replace or define adapted benchmark shape timing."
        )
    return base


def persist_episode_limit(task_root, episodes):
    episodes = episode_count(episodes)
    path = Path(task_root) / "episode-limit.json"
    value = {"initial_version": 0, "max_version": episodes, "formal_episode_slots": episodes}
    if path.exists() and read_json(path) != value:
        raise RuntimeError("Persisted episode limit differs; resume cannot change slots")
    write_json(path, value)
    return value


def pi_command(arguments, *, wiki=False):
    arguments = list(arguments)
    arguments = ["--no-approve" if item == "--approve" else item for item in arguments]
    if "--thinking" in arguments:
        arguments[arguments.index("--thinking") + 1] = "high"
    fixed = [str(NODE), str(PI / "dist/cli.js"), "--no-extensions", "-e",
             str(ROOT / "integration/pi_extension.ts"), "--no-context-files",
             "--no-prompt-templates", "--no-themes", "--no-skills",
             "--provider", PROVIDER, "--model", MODEL]
    if wiki:
        fixed += ["--mode", "json", "--no-approve", "--no-tools", "--thinking", "high", "--no-session"]
    return fixed + arguments


def pi_configuration(url):
    # Literal env variable NAME only. The bridge key is never visible to Pi.
    models = {"providers": {PROVIDER: {"baseUrl": url, "api": "openai-completions",
        "apiKey": "$YJX_PROXY_TOKEN", "compat": {"supportsStore": False,
        "supportsDeveloperRole": False, "supportsReasoningEffort": True,
        "maxTokensField": "max_completion_tokens", "supportsUsageInStreaming": True},
        "models": [{"id": MODEL, "name": MODEL, "reasoning": True, "input": ["text"],
                    "contextWindow": 131072, "maxTokens": 16384}]}}}
    settings = {"defaultProvider": PROVIDER, "defaultModel": MODEL, "defaultThinkingLevel": "high",
        "retry": {"enabled": False, "maxRetries": 0, "provider": {"maxRetries": 0, "timeoutMs": 1100000}},
        "packages": [], "extensions": [], "skills": [], "prompts": [], "themes": []}
    return models, settings


def install(light, config, task_root, proxy):
    """One interpreter owns one task. Do not call baseline.run or config.load."""
    from aka.light.agent.provider import LightAgent, AgentOptions
    from aka.light.agent.runtime.process import run_bounded
    from aka.light.acceptance.recorded_verifier import RecordedABBAValidator
    from aka.light.acceptance.provider import RecordedAcceptance
    from aka.light.workflow import episode, session_io

    task_root = Path(task_root)
    episodes = episode_count(config["episodes"])
    from harness.contract import load_contract
    active_contract = load_contract(config["harness_config"])
    contract_text = render_contract(episodes, task_contract=active_contract)
    original_prepare = light.prepare_prompts
    static = ROOT / "integration/resources"
    grants = (str(NODE), str(PI.parents[1]), str(ROOT / "integration/pi_extension.ts"),
              str(static / "triton-reference"), str(task_root / "environment.md"))

    class Session:
        def __init__(self, native):
            self.native = native

        def __getattr__(self, name):
            return getattr(self.native, name)

        def invoke(self, *args, **kwargs):
            before = proxy.ledger.check()["total"]
            kwargs["reasoning_effort"] = "high"
            result = self.native.invoke(*args, **kwargs)
            after = proxy.ledger.read()
            if after["unknown"] or after["inflight"] or after["overshoot"] or unresolved_exhausted(after):
                raise RuntimeError("Model usage unresolved/exceeded boundary; inspect budget.json")
            usage = replace(result.terminal_usage, total_tokens=after["total"] - before)
            return replace(result, terminal_usage=usage)

    class Agent(LightAgent):
        def __init__(self, configuration, root, environment_file, experience_input=None):
            if experience_input is not None:
                raise RuntimeError("Experience binding is not integrated; C1/C2/C3 must not run as C0")
            self.config, self.task_root = configuration, Path(root)
            self.budget_file = self.task_root / "budget.json"
            state = self.task_root / "pi-state"
            state.mkdir(parents=True, exist_ok=True)
            models, settings = pi_configuration(proxy.url)
            write_json(state / "models.json", models)
            write_json(state / "settings.json", settings)
            write_json(state / "auth.json", {})
            self.values = {"PI_CODING_AGENT_DIR": str(state), "PI_OFFLINE": "1",
                "JITI_FS_CACHE": "false", "NODE_DISABLE_COMPILE_CACHE": "1",
                "YJX_PROXY_TOKEN": proxy.token, "YJX_PROXY_URL": proxy.url,
                "YJX_ENVIRONMENT_FILE": str(environment_file),
                "YJX_PI_AI_ROOT": str(PI / "node_modules/@earendil-works/pi-ai/dist"),
                "YJX_SHELL_TIMEOUT": "120", "PYTHONDONTWRITEBYTECODE": "1",
                "YJX_EPISODES": str(episodes),
                "ATREX_AGENT_READ_ONLY_PATHS": json.dumps(grants), "ATREX_AGENT_SANDBOX": "bwrap",
                "ATREX_AGENT_PROC_MODE": "private", "ATREX_SESSION_CAPTURE": "1"}
            super().__init__(AgentOptions(sandbox="bwrap", capture=True, read_only_paths=grants),
                             process_runner=self.process)

        def process(self, command, cwd, timeout, env=None):
            environment = dict(env or {})
            prepared = environment.get("ATREX_AGENT_PREPARED_HOME")
            # Atrex already projected Pi state into the private session home.
            # Do not accidentally replace that path with the host seed directory.
            for name, value in self.values.items():
                if name == "PI_CODING_AGENT_DIR" and prepared:
                    continue
                environment[name] = value
            environment = agent_environment(environment)
            if Path(command[0]).name != "pi":
                raise RuntimeError("Only the pinned Pi adapter is permitted")
            command = pi_command(command[1:])
            if proxy.key in json.dumps(command):
                raise RuntimeError("Bridge credential appeared in command; capture forbidden")
            return run_bounded(command, cwd=cwd, timeout=timeout, env=environment)

        def open_session(self, *args, **kwargs):
            kwargs["environment"] = agent_environment(dict(kwargs.get("environment") or {}) | self.values)
            return Session(super().open_session(*args, **kwargs))

    class ABBA(RecordedABBAValidator):
        def agent_instructions(self, **kwargs):
            text = super().agent_instructions(**kwargs)
            old = ("Retention ABBA uses one correctness case, matching Runtime;\n"
                   "the separate candidate correctness gate covers six cases.")
            if text.count(old) != 1:
                raise RuntimeError("Pinned ABBA instructions changed")
            return text.replace(old, "ABBA requires hash-bound completed strict harness gates for both sides. "
                "It then measures A/B/B/A in one isolated process on one shared input allocation, "
                "with 10 warmups and 100 median timing samples per row. "
                "The primary score remains the strict harness independent retest. V0 is a reference anchor only. "
                + contract_text)

    class Acceptance(RecordedAcceptance):
        def __init__(self, evaluation):
            self.evaluation = evaluation

        def verifier(self, **kwargs):
            return ABBA(**kwargs)

        def validate_candidate(self, context, source):
            from aka.light.runtime.request_errors import AgentRequestError, RuntimeStateError
            from aka.light.evaluation.provider import result_from_response
            from harness.contract import canonical_hash, load_contract
            response = context.measure(["--kind", "run", "--mode", "full", "--no-sync"], source, False)
            context.ensure_live()
            result = result_from_response(response, "evaluate")
            if not result or not result.get("gateway_record_id"):
                raise RuntimeStateError("No authoritative strict-harness candidate record")
            record = context.read_record(result["gateway_record_id"])
            request = record["request"]
            policy = request["options"]["evaluation_policy"]
            expected = canonical_hash(load_contract(config["harness_config"]))
            if (record.get("cacheable") is not True or request["operation"] != "evaluate"
                    or request["inputs"]["kernel.py"] != digest(source)
                    or request["inputs"]["reference.py"] != self.evaluation.problem["reference_sha256"]
                    or request["inputs"]["evaluator.py"] != digest((ROOT / "integration/evaluation.py").read_bytes())
                    or policy.get("evaluator") != "yjx_harness" or policy.get("contract_sha256") != expected):
                raise RuntimeStateError("Candidate evidence differs from frozen evaluator/source contract")
            if (response["exit_code"] or result.get("all_pass") is not True
                    or result.get("eligible_for_success") is not True or result.get("kind") != "candidate"):
                raise AgentRequestError("Candidate failed strict harness gate; no eager fallback",
                    code="candidate_correctness_failed", gateway_record_id=result["gateway_record_id"])
            return {"gateway_record_id": result["gateway_record_id"], "evaluator": "yjx_harness",
                    "contract_sha256": expected, "reused": response.get("reused") is True}

    class Campaign(light.Campaign):
        @classmethod
        def create(cls, request, loaded, workflow, selected):
            # Experiment identifiers stay in trusted manifests, not model prompts.
            request = replace(request, name="assigned-kernel",
                settings=replace(request.settings, max_iters=episodes, notes="Optimize the assigned reference implementation.\n"
                    + (task_root / "environment.md").read_text(encoding="utf-8")
                    + "\nUse the fixed Wiki and Triton resources; no other runs or solutions."),
                runtime=replace(request.runtime, timeout=None, verify_run_timeout=7800))
            loaded = replace(loaded, name="assigned-kernel")
            selected.verify_run_timeout = 7800
            selected.timeout = request.runtime.timeout
            campaign = super().create(request, loaded, workflow, selected)
            campaign.ensure_framework_baseline()
            return campaign

        def _sandbox_directive(self):
            return contract_text + "\n\n" + session_io._render(session_io.SANDBOX_FULL_WORKFLOW_PROMPT)

        def _evaluator_directive(self):
            return contract_text

        def ensure_framework_baseline(self):
            if self.request.settings.max_iters != episodes:
                raise RuntimeError("CampaignRequest episode limit differs from task configuration")
            persist_episode_limit(self.request.workspace.parent, episodes)
            self.max_iters = episodes

        def setup_baseline(self):
            from aka.contracts.content import SourceContent, WorkspaceFile
            from aka.light.evaluation.provider import result_from_response
            from aka.light.workspace.versions import save_version_record
            self.candidate_workspace.initialize_at(self.workspace, SourceContent(files=(
                WorkspaceFile("kernel.py", text=light.initial_source(self.kb_problem)),)))
            self.candidate_workspace.install_files(self.workspace, self.problem.agent.files)
            (self.workspace / "README.md").write_text(self.notes + "\n" + contract_text, encoding="utf-8")
            self._link_runtime()
            subprocess.run(["git", "add", "."], cwd=self.workspace, check=True)
            subprocess.run(["git", "commit", "-qm", "V0: immutable eager reference anchor"], cwd=self.workspace, check=True)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.workspace, text=True).strip()
            response = self.measure_for_acceptance(self.workspace, ["--kind", "run", "--mode", "full", "--no-sync"])
            result = result_from_response(response, "evaluate")
            if (not result or response["exit_code"] or result.get("kind") != "reference-anchor"
                    or not result.get("reference_valid") or not result.get("correct") or result.get("all_pass")):
                raise RuntimeError("V0 anchor incomplete; raw native and harness evidence retained")
            # Native helper equates all_pass with custom acceptance. Write the distinct V0
            # version facts through its public version-store API instead of forging all_pass.
            save_version_record(self.workspace, 0, {"version": "v0", "masked": False,
                "performance": {"latency_us": result["latency_us_geomean"],
                    "latency_us_geomean": result["latency_us_geomean"],
                    "latency_us_arith_mean": result["latency_us_arith_mean"],
                    "latency_us_by_shape": result["latency_us_by_shape"], "measurement_status": "complete",
                    "measurement_scope": "reference_anchor", "measured_shape_count": 1,
                    "timing_statistic": "median", "speedup_vs_ref_geomean": 1.0},
                "correctness": {"status": "PASS", "scope": "reference_only"},
                # Native FACT_FIELDS drops unknown top-level keys. Keep anchor
                # identity/evidence inside a retained fact, never pretend custom PASS.
                "quality_gate": {"result": "PASS", "scope": "reference_only", "failure_reason": None,
                    "kind": "reference-anchor", "eligible_for_success": False, "all_pass": False,
                    "harness_evidence": result["harness_evidence"],
                    "gateway_record_id": result.get("gateway_record_id")}}, generate_memory=False)
            self._finalize_v0_measurement(result, commit)

    def prepare_prompts():
        # Extract the pinned baseline's exact replacement anchors without executing
        # its old 5/3/mean contract or requiring a synthetic Git checkout.
        tree = ast.parse(inspect.getsource(original_prepare))
        replacements = next(ast.literal_eval(node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "replacements" for t in node.targets))
        target = task_root / "trusted/prompts"
        target.mkdir(parents=True, exist_ok=True)
        patches = []
        for name, module, attribute in (("episode.md", episode, "PROMPT_PATH"),
                ("sandbox_full_workflow.md", session_io, "SANDBOX_FULL_WORKFLOW_PROMPT")):
            source = ROOT / "vendor/atrex-kernel-agent/src/aka/light/workflow/prompts" / name
            original = source.read_text(encoding="utf-8")
            if Path(getattr(module, attribute)).read_text(encoding="utf-8") != original:
                raise RuntimeError("Installed prompt differs from pinned source: " + name)
            old, _ = replacements[name]
            if original.count(old) != 1:
                raise RuntimeError("Prompt patch anchor changed: " + name)
            patched = original.replace(old, "   " + contract_text + "\n")
            patched = patched.replace("{{AGENT_RUNTIME}}", "Read skills/gpu-measurement and native runtime-record tools.")
            patched = patched.replace("- Use Profile or custom Dev probes only when they answer an unresolved optimization question.",
                                      "- Use the fixed full-forward NCU Profile to measure hardware behavior; custom Dev is unavailable.")
            (target / name).write_text(patched, encoding="utf-8")
            setattr(module, attribute, target / name)
            patches += list(difflib.unified_diff(original.splitlines(True), patched.splitlines(True),
                                               fromfile=str(source), tofile=str(target / name)))
        (target / "contract.patch").write_text("".join(patches), encoding="utf-8")

    def install_client(workspace):
        from aka.light.workspace.files import publish
        from aka.light.workspace.resource_catalog import resource
        from aka.light.agent.runtime.process import register_sandbox_entrypoints
        # The baseline wrapper adds tools/sandbox_native.py to protected paths,
        # which pinned bwrap rejects. Use the real native transport directly;
        # Evaluation.prepare still enforces our fixed full-run contract.
        publish(workspace, "tools/sandbox.py", resource("tools/sandbox.py").read_bytes())
        register_sandbox_entrypoints((workspace / "tools/sandbox.py").absolute())
        publish(workspace, "skills/gpu-measurement/SKILL.md", (
            "---\nname: gpu-measurement\ndescription: Fixed strict harness and native records\n---\n\n"
            + contract_text + "\nUse native tools/plugin.py and tools/sandbox.py --help for records.\n").encode())

    def install_draft_guidance(workspace):
        from aka.light.workspace.files import publish
        publish(workspace, "CLAUDE.md", (contract_text + "\n\nIMPORTANT: In kernel.py, define ONLY ModelNew using native Triton kernels. "
            "Remove original Model and get_inputs completely; any unused PyTorch functions will be rejected by static check.\n"
            "Keep native Journal/episode report evidence; "
            "do not touch evaluator files, dependencies, other tasks or credentials.\n").encode())

    class Draft(light.Draft):
        def prepare_session(self):
            from aka.light.workspace.episode import EpisodeWorkspace
            protected = EpisodeWorkspace.prepare_session(self)
            install_client(self.root)
            install_draft_guidance(self.root)
            light.install_native_resources(self.root, self.plugin_registry)
            return tuple(dict.fromkeys((*protected, "skills/gpu-measurement")))

    def make_catalog(root, environment_file):
        resources.verify()
        target = Path(root) / "resources"
        target.mkdir(parents=True, exist_ok=True)
        (target / "instructions.md").write_text(
            "Use python3 -B tools/plugin.py call baseline-wiki.query --input scratch/wiki.json, "
            "with {\"request\":\"scoped question\"}. Fixed upstream Wiki retrieval is unchanged. "
            "Its no-tools Pi intent call uses the same model and trusted task ledger. "
            "Triton reference is design documentation only, never an importable candidate dependency. "
            "No network search, task histories, other runs or cross-task solutions.\n", encoding="utf-8")
        write_json(target / "input.json", {"type": "object", "required": ["request"], "additionalProperties": False,
            "properties": {"request": {"type": "string", "minLength": 1}}})
        write_json(target / "output.json", {"type": "object", "additionalProperties": True})
        write_json(target / "plugin.json", {"id": "baseline-wiki", "api_version": 1, "version": "1.0.0",
            "instructions": {"common": "instructions.md", "wiki_episode": "instructions.md"},
            "tools": {"query": {"description": "Query pinned complete static GPU Wiki", "runtime_tool": "wiki",
                                "input_schema": "input.json", "output_schema": "output.json", "timeout_seconds": 600}},
            "resources": {"triton-reference": {"path": str(static / "triton-reference")},
                          "environment-info": {"path": str(environment_file)}}})
        return target

    class Wiki(light.Wiki):
        def revision(self):
            return resources.verify()["resources"]["gpu-wiki"]["git_tree"]

        def invoke(self, call):
            from aka.contracts.wiki import WikiProviderError
            if len(call.payload["request"]) > 16000 or call.revision != self.revision():
                raise WikiProviderError("wiki_policy_mismatch", "Question/revision violates pinned Wiki policy")
            request = call.scratch / "request.json"
            write_json(request, call.payload)
            environment = dict(call.environment)
            environment.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
                               ATREX_WIKI_TASK_ID=config["task_id"],
                               ATREX_WIKI_PROFILE_ROOT=str(task_root / "wiki-trace"))
            process = call.run([sys.executable, "-B", "-m", "integration.wiki_runner", str(request)],
                               call.scratch, environment)
            if process.returncode:
                raise WikiProviderError("wiki_bridge_failed", "Wiki bridge failed; saved execution logs retained")
            return json.loads(process.stdout)

    light.prepare_prompts, light.install_client = prepare_prompts, install_client
    light.Draft = Draft
    light.install_draft_guidance = install_draft_guidance
    from .static_review import bind_reviewer
    light.Agent, light.Evaluation, light.Executor = Agent, Evaluation, executor_class(
        light, review_source=bind_reviewer(proxy, task_root, config))
    light.Acceptance, light.Campaign = Acceptance, Campaign
    light.Wiki, light.make_catalog = Wiki, make_catalog
    return light
