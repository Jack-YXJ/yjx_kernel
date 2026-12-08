"""Offline protocol tests with synthetic fixtures, never experimental results."""
import json
import copy
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from .adapters import CONTRACT_TEXT, pi_command, pi_configuration, render_contract, persist_episode_limit
from .budget_proxy import (AccountingError, BudgetProxy, Ledger, MAX_UNRESOLVED_USAGE,
                           receipt_from_wire, unresolved_exhausted, upstream_body)
from .common import MODEL, agent_environment, model_route, write_json
from .evaluation import adapt_result
from .resources import export_snapshot, inventory, resource_snapshot
from .profiling import extend_command, output_path, result as profile_result


class CPUChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cpu-fixture-", dir=Path(__file__).parent)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def receipt(self, count=30):
        return {"id": "synthetic-receipt", "model": MODEL,
                "usage": {"prompt_tokens": count - 10, "completion_tokens": 10, "total_tokens": count}}

    def test_sse_receipt_and_incomplete_rejection(self):
        wire = ("data: " + json.dumps(self.receipt()) + "\n\ndata: [DONE]\n\n").encode()
        self.assertEqual(receipt_from_wire(wire, "text/event-stream")["usage"]["total_tokens"], 30)
        for invalid in (wire.replace(b"data: [DONE]", b""), b"data: [DONE]\n", wire + wire):
            with self.assertRaises(AccountingError):
                receipt_from_wire(invalid, "text/event-stream")

    def test_lost_usage_is_charged_and_tolerated_only_up_to_the_bound(self):
        """One dropped response must not void a campaign, but loss stays bounded."""
        ledger = Ledger(self.root / "budget.json", 100000)
        prompt = b"synthetic request body"
        for index in range(1, MAX_UNRESOLVED_USAGE):
            identifier = ledger.begin(prompt)
            state = ledger.finish(identifier, failure="synthetic_disconnect")
            self.assertFalse(state["unknown"])
            self.assertEqual(state["unresolved_count"], index)
            self.assertEqual(state["unresolved_tokens"], len(prompt) * index)
            self.assertEqual(state["total"], len(prompt) * index)
            self.assertIsNone(state["receipts"][-1]["usage"])
            self.assertEqual(state["receipts"][-1]["accounting"], "completion_side_unresolved")
            self.assertFalse(unresolved_exhausted(state))
            Ledger(self.root / "budget.json", 100000).check()
        identifier = ledger.begin(prompt)
        state = ledger.finish(identifier, failure="synthetic_disconnect")
        self.assertTrue(unresolved_exhausted(state))
        with self.assertRaises(AccountingError):
            ledger.begin(b"must not dispatch")
        with self.assertRaises(AccountingError):
            Ledger(self.root / "budget.json", 100000)

    def test_actual_usage_and_overshoot_are_retained(self):
        ledger = Ledger(self.root / "budget.json", 20)
        identifier = ledger.begin(b"synthetic request")
        receipt = receipt_from_wire(json.dumps(self.receipt()).encode(), "application/json")
        state = ledger.finish(identifier, receipt)
        self.assertEqual((state["total"], state["overshoot"]), (30, 10))
        with self.assertRaises(AccountingError):
            ledger.begin(b"must not dispatch")

    def test_deepseek_request_uses_official_endpoint_without_exposing_key(self):
        original = json.dumps({"model": "deepseek-flash", "reasoning_effort": "high", "stream": False,
                               "messages": [{"role": "user", "content": "synthetic"}]}).encode()
        translated = json.loads(upstream_body("deepseek", "deepseek-flash", original))
        self.assertEqual(translated["thinking"], {"type": "enabled"})
        self.assertNotIn("reasoning_effort", translated)
        with_tools = json.loads(upstream_body("deepseek", "deepseek-flash", json.dumps({
            "model": "deepseek-flash", "messages": [{"role": "user", "content": "synthetic"}],
            "tools": [{"type": "function", "function": {"name": "static_review"}}],
            "tool_choice": {"type": "function", "function": {"name": "static_review"}}}).encode()))
        self.assertEqual(with_tools["tools"][0]["function"]["name"], "static_review")
        self.assertEqual(with_tools["thinking"], {"type": "disabled"})
        self.assertEqual(upstream_body("codex", MODEL, original), original)
        with patch.dict("os.environ", {"YJX_MODEL_PROVIDER": "deepseek", "YJX_DEEPSEEK_MODEL": "deepseek-flash"}):
            route = model_route()
        self.assertEqual(route["upstream"], "https://api.deepseek.com/v1")
        self.assertEqual(route["credential_env"], "YJX_DEEPSEEK_API_KEY")
        with self.assertRaises(ValueError):
            BudgetProxy(Ledger(self.root / "reject-budget.json", cost_basis="deepseek_api_tokens"),
                        "synthetic-key-not-a-secret-value", upstream="https://example.invalid/v1",
                        model="deepseek-flash", provider="deepseek")

    def adapted(self, raw):
        evidence = self.root / "synthetic-evidence.json"
        write_json(evidence, raw)
        return adapt_result(raw, source_sha256="candidate", evidence_file=evidence, contract_sha256="contract")

    def test_v0_is_never_custom_success(self):
        raw = {"kind": "reference-anchor", "reference_valid": True, "correct": True,
               "status": "reference_anchor", "contract_sha256": "contract",
               "latency_ms": {"eager": 2, "compile": 1}}
        result = self.adapted(raw)
        self.assertTrue(result["correct"])
        self.assertFalse(result["all_pass"])
        self.assertFalse(result["eligible_for_success"])
        self.assertEqual(result["latency_us_geomean"], 2000)
        self.assertNotIn("mean", result["reference_runtime_stats"])

    def test_failed_candidate_has_no_eager_fallback(self):
        raw = {"kind": "candidate", "candidate_sha256": "candidate", "contract_sha256": "contract",
               "valid": False, "all_pass": False, "reference_valid": True,
               "latency_ms": {"eager": 2, "compile": 1}, "failure": {"reason": "synthetic failure"}}
        result = self.adapted(raw)
        self.assertFalse(result["all_pass"])
        self.assertIsNone(result["latency_us_geomean"])
        self.assertEqual(result["reason"], "synthetic failure")

    def test_missing_fresh_process_evidence_cannot_pass(self):
        raw = {"kind": "candidate", "candidate_sha256": "candidate", "contract_sha256": "contract",
               "valid": True, "all_pass": True, "correct": True, "eligible_for_success": True,
               "latency_ms": {"candidate": 0.5, "eager": 2, "compile": 1}}
        self.assertFalse(self.adapted(raw)["all_pass"])
        raw["fresh_process_verified"] = True
        result = self.adapted(raw)
        self.assertTrue(result["all_pass"])
        self.assertEqual(result["latency_us_geomean"], 500)
        self.assertEqual(result["speedup_vs_compile"], 2)
        inner = {"kind": "candidate", "candidate_sha256": "candidate", "contract_sha256": "contract",
                 "eval_tier": "inner", "status": "inner_passed", "valid": True, "all_pass": True,
                 "correct": True, "eligible_for_success": False, "fresh_process_verified": False,
                 "latency_ms": {"candidate": 0.5, "eager": 2, "compile": 1}}
        inner_res = self.adapted(inner)
        self.assertTrue(inner_res["inner_pass"])
        self.assertFalse(inner_res["all_pass"])
        self.assertFalse(inner_res["eligible_for_success"])
        self.assertEqual(inner_res["latency_us_geomean"], 500)

    def test_provider_config_and_credential_boundary(self):
        models, settings = pi_configuration("http://127.0.0.1:12345/v1")
        public = json.dumps([models, settings, pi_command(["--thinking", "max", "synthetic prompt"])])
        self.assertNotIn("deepseek", public)
        self.assertNotIn("YJX_BRIDGE_KEY", public)
        self.assertIn("$YJX_PROXY_TOKEN", public)
        self.assertFalse(settings["retry"]["enabled"])
        env = agent_environment({"YJX_BRIDGE_KEY": "SYNTHETIC_ONLY", "OPENAI_API_KEY": "SYNTHETIC_ONLY",
                                 "YJX_DEEPSEEK_API_KEY": "SYNTHETIC_ONLY",
                                 "YJX_PROXY_TOKEN": "TEMPORARY_SYNTHETIC", "PATH": "/usr/bin"})
        self.assertNotIn("SYNTHETIC_ONLY", json.dumps(env))
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertNotIn("C0", CONTRACT_TEXT)
        self.assertNotIn("C2", CONTRACT_TEXT)

    def test_cache_controls_survive_but_injected_node_options_do_not(self):
        values = agent_environment({"JITI_FS_CACHE": "false", "NODE_DISABLE_COMPILE_CACHE": "1",
            "NODE_COMPILE_CACHE": "/readonly/starmind/cache", "NODE_OPTIONS": "--require=untrusted",
            "JITI_CACHE_DIR": "/readonly/starmind/cache"})
        self.assertEqual(values, {"JITI_FS_CACHE": "false", "NODE_DISABLE_COMPILE_CACHE": "1"})

    def test_gitlink_export_preserves_empty_and_initialized_coverage(self):
        """Real local Git objects, no network/submodule fetch or model calls."""
        repository = self.root / "source"
        repository.mkdir()

        def git_at(path, *args):
            return subprocess.check_output(["git", "-C", str(path), *args], text=True,
                                           stderr=subprocess.PIPE).strip()

        def commit(path):
            git_at(path, "add", ".")
            git_at(path, "-c", "user.name=Offline test", "-c", "user.email=test@localhost",
                   "commit", "-qm", "Synthetic resource fixture")
            return git_at(path, "rev-parse", "HEAD")

        git_at(repository, "init", "-q")
        git_at(repository, "config", "core.autocrlf", "false")
        child = repository / "materialized"
        child.mkdir()
        git_at(child, "init", "-q")
        git_at(child, "config", "core.autocrlf", "false")
        (child / "reference.txt").write_bytes(b"Synthetic static reference\n")
        child_pin = commit(child)
        (repository / "empty").mkdir()
        git_at(repository, "update-index", "--add", "--cacheinfo", "160000," + child_pin + ",empty")
        git_at(repository, "update-index", "--add", "--cacheinfo", "160000," + child_pin + ",materialized")
        git_at(repository, "-c", "user.name=Offline test", "-c", "user.email=test@localhost",
               "commit", "-qm", "Synthetic gitlinks")
        revision = git_at(repository, "rev-parse", "HEAD")
        snapshot = resource_snapshot(repository, revision, "", "export")
        target = self.root / "destination"
        target.mkdir()
        exported = export_snapshot(snapshot, target)
        self.assertEqual(exported["git_tree"], git_at(repository, "rev-parse", "HEAD^{tree}"))
        self.assertFalse(exported["submodules"]["empty"]["materialized"])
        self.assertTrue(exported["submodules"]["materialized"]["materialized"])
        self.assertEqual((target / "export/materialized/reference.txt").read_bytes(), b"Synthetic static reference\n")
        self.assertFalse((target / "export/materialized/.git").exists())
        (target / "export/materialized/reference.txt").write_bytes(b"changed\n")
        with self.assertRaisesRegex(RuntimeError, "Materialized submodule changed"):
            inventory(target / "export", exported["submodules"])
        (target / "export/materialized/reference.txt").write_bytes(b"Synthetic static reference\n")
        (target / "export/empty/unknown.txt").write_bytes(b"untracked\n")
        with self.assertRaisesRegex(RuntimeError, "Unmaterialized gitlink"):
            inventory(target / "export", exported["submodules"])

    def test_profile_reuses_harness_boundary_and_native_full_forward_entry(self):
        from harness.sandbox import build_command
        command, mounts = build_command(bwrap="/usr/bin/bwrap", python_executable="/usr/bin/python3",
            prefixes=["/usr"], libraries=["/lib"], harness_files=["/project/harness/worker.py"],
            source="/project/profile/inputs/kernel.py", contract="/project/profile/inputs/contract.json",
            request_path="/project/profile/inputs/request.json", output_directory="/project/profile/worker",
            gpu_nodes=["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia3"],
            environment={"CUDA_VISIBLE_DEVICES": "GPU-SYNTHETIC", "PYTHONPATH": "/baseline_src:/kernelbench_src"})
        # Path mapping is explicit; no executable/GPU or network is contacted.
        from pathlib import PurePosixPath
        with patch("integration.profiling.BASELINE", PurePosixPath("/project/vendor/starmind/baseline")), \
             patch("integration.profiling.KB", PurePosixPath("/project/vendor/KernelBench")):
            modified, evidence = extend_command(command, mounts, python="/usr/bin/python3",
                inputs=self.root, ncu=self.root / "ncu", module="baseline.kernelbench.profile_wrapper",
                arguments=["profile_driver.py", "--output-dir", "report", "--driver-range"])
        self.assertIn("--unshare-all", modified)
        self.assertIn("--driver-range", modified)
        self.assertEqual(modified.count("--dev-bind"), 3)
        self.assertIn("baseline.kernelbench.profile_wrapper", " ".join(modified))
        self.assertTrue(any(m["source"] == "/project/vendor/starmind/baseline"
                            and m["target"] == "/baseline_src/baseline" for m in evidence))
        with self.assertRaises(RuntimeError):
            extend_command(command[:-1], mounts, python="/usr/bin/python3", inputs=self.root,
                           ncu=self.root / "ncu", module="other", arguments=[])

    def test_profile_result_cannot_become_correctness_or_acceptance(self):
        write_json(self.root / "profile-launch.json", {"harness_contract_sha256": "contract",
            "candidate_sha256": "candidate", "reference_sha256": "reference", "gpu": {"uuid": "synthetic"},
            "ncu_version_directory": "fixture", "ncu_executable_sha256": "fixture", "scope": "full_forward"})
        write_json(self.root / "worker/profile-boundary.json", {"readonly_probes_passed": True})
        adapted = profile_result({"status": "succeeded", "passed": True, "kernels": []}, self.root)
        self.assertTrue(adapted["passed"])
        self.assertFalse(adapted["all_pass"])
        self.assertFalse(adapted["eligible_for_success"])
        self.assertFalse(adapted["correctness_measured"])
        self.assertEqual(adapted["candidate_sha256"], "candidate")
        self.assertEqual(adapted["gpu"]["uuid"], "synthetic")

    def test_profile_export_path_stays_in_profiles(self):
        self.assertEqual(output_path(SimpleNamespace(no_sync=False, sync=["profiles/trial1"])), Path("profiles/trial1"))
        for name in ("../candidate", "profiles/../out", "/tmp/output", "scratch/profile", "profiles/a/b"):
            with self.assertRaises(ValueError):
                output_path(SimpleNamespace(no_sync=False, sync=[name]))

    def abba_fixture(self):
        from .abba import PROTOCOL
        schedule = [{"revision": side, "repeat": repeat} for repeat, sides in (
            (0, ("incumbent", "candidate")), (1, ("candidate", "incumbent"))) for side in sides]
        request = {"schedule": schedule, "timing_case": {"seed": 42}, "gpu_uuid": "synthetic-gpu",
                   "sources": {"candidate": "candidate", "incumbent": "incumbent"}}
        manifest = {"request": request, "gates": {side: {"harness_evidence": "synthetic-only"}
                                                for side in request["sources"]}}
        rows = [dict(step, pid=123, input_allocation=1000, source_sha256=step["revision"],
                     timing={"warmup": 10, "l2_flush_bytes": 1024,
                             "samples_ms": [1.0 if step["revision"] == "candidate" else 2.0] * 100,
                             "median_ms": 1.0 if step["revision"] == "candidate" else 2.0}) for step in schedule]
        raw = {"protocol": PROTOCOL, "same_allocation": True, "pid": 123, "rows": rows,
               "timing_case": request["timing_case"], "gpu_uuid": request["gpu_uuid"],
               "isolation_observed": {"readonly_probes_passed": True}}
        return raw, manifest, {"warmup": 10, "measure": 100, "l2_flush_bytes": 1024}

    def test_abba_shared_allocation_protocol_and_medians(self):
        from .abba import summarize
        value = summarize(*self.abba_fixture(), evidence="SYNTHETIC_ONLY")
        self.assertEqual(value["speedup"], 2)
        self.assertEqual(value["timing_process_count"], 1)
        self.assertEqual(value["comparison"], {"method": "abba", "repeats": 2})
        self.assertEqual(value["primary_score_source"], "strict_harness_independent_retest")

    def test_abba_rejects_changed_allocation_pid_source_and_missing_samples(self):
        from .abba import summarize
        raw, manifest, contract = self.abba_fixture()
        for change in (lambda r: r["rows"][1].update(input_allocation=2000),
                       lambda r: r["rows"][1].update(pid=999),
                       lambda r: r["rows"][1].update(source_sha256="different"),
                       lambda r: r["rows"][1]["timing"]["samples_ms"].pop(),
                       lambda r: r["rows"].pop()):
            fixture = copy.deepcopy(raw)
            change(fixture)
            with self.assertRaises(ValueError):
                summarize(fixture, manifest, contract, evidence="SYNTHETIC_ONLY")

    def test_episode_one_is_explicit_and_preserves_numerical_contract(self):
        from .run_task import task_configuration
        default = task_configuration("L1_P47", {})
        pilot = task_configuration("L1_P47", {}, episodes=1)
        self.assertEqual((default["episodes"], pilot["episodes"], pilot["token_budget"]), (3, 1, 512000))
        self.assertEqual({k: v for k, v in default.items() if k != "episodes"},
                         {k: v for k, v in pilot.items() if k != "episodes"})
        self.assertEqual(render_contract(), CONTRACT_TEXT)
        self.assertIn("At most 1 formal episode.", render_contract(1))
        self.assertNotIn("3 formal episodes", render_contract(1))
        boundary = persist_episode_limit(self.root, 1)
        self.assertEqual(boundary, {"initial_version": 0, "max_version": 1, "formal_episode_slots": 1})
        self.assertEqual(persist_episode_limit(self.root, 1), boundary)
        with self.assertRaises(RuntimeError):
            persist_episode_limit(self.root, 3)
        self.assertEqual(agent_environment({"YJX_EPISODES": "1"}), {"YJX_EPISODES": "1"})

    def test_pilot_jobs_select_one_and_cli_rejects_other_counts(self):
        for name in ("pilot-p47.json", "pilot-p48.json"):
            job = json.loads((Path(__file__).parent / name).read_text())
            args = job["arguments"]
            self.assertEqual(args[args.index("--episodes") + 1], "1")
            self.assertEqual(args[args.index("--condition") + 1], "C0")
        failed = subprocess.run([sys.executable, "-B", "-m", "integration.run_task", "--check", "--episodes", "2"],
                                capture_output=True, text=True, timeout=15, cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(failed.returncode, 2)
        self.assertIn("invalid choice", failed.stderr)

    def test_experience_profile_requires_matching_candidate_sha_and_real_metrics(self):
        from .experience import _extract_profiling, _read_hardware_and_contract
        task_root = self.root / "task"
        prof_a = task_root / "execution/profiles/0001"
        prof_b = task_root / "execution/profiles/0002"
        write_json(prof_a / "profile-result.json", {
            "candidate_sha256": "a" * 64,
            "kernels": [{"name": "k_old", "dram_throughput_pct": 88.7, "compute_sol_pct": 25.4,
                         "achieved_occupancy_pct": 36.0, "traffic": {"achieved_dram_gbps": 827.6},
                         "metrics": {"derived__local_spilling_requests": {"value": 0.0}}}],
        })
        write_json(prof_b / "profile-result.json", {
            "candidate_sha256": "b" * 64,
            "kernels": [{"name": "k_new", "metrics": {}}],
        })
        self.assertIsNone(_extract_profiling(task_root, ["L1_P47"], target_candidate_sha256="c" * 64))
        matched_a = _extract_profiling(task_root, ["L1_P47"], target_candidate_sha256="a" * 64)
        self.assertEqual(matched_a["label"], "memory_bound")
        self.assertEqual(matched_a["metrics"]["dram_throughput_pct"], 88.7)
        self.assertEqual(matched_a["metrics"]["achieved_dram_gbps"], 827.6)
        matched_b = _extract_profiling(task_root, ["L1_P47"], target_candidate_sha256="b" * 64)
        self.assertIsNone(matched_b["label"])
        write_json(task_root / "gpu.json", {"index": 1, "uuid": "GPU-fixture"})
        hw, _, _, _ = _read_hardware_and_contract(
            task_root, {"workers": {"eager": {"gpu": "NVIDIA A30", "python": "3.12.14", "torch": "2.9.1+cu128", "cuda": "12.8"}}})
        self.assertEqual((hw["model"], hw["architecture"]), ("NVIDIA A30", "sm_80"))
        write_json(task_root / "contract.json", {"warmup": 10, "measure": 100, "fresh_candidate_processes": 2})
        write_json(task_root / "contract.inner.json", {"warmup": 5, "measure": 25, "fresh_candidate_processes": 1})
        _, _, inner_cond, _ = _read_hardware_and_contract(task_root, {"eval_tier": "inner"})
        self.assertEqual((inner_cond["warmup"], inner_cond["repetitions"], inner_cond["fresh_process"]), (5, 25, False))
        _, _, final_cond, _ = _read_hardware_and_contract(task_root, {"eval_tier": "final"})
        self.assertEqual((final_cond["warmup"], final_cond["repetitions"], final_cond["fresh_process"]), (10, 100, True))

    def test_collect_observations_handles_inner_perf_pitfall_and_final_success_only(self):
        from .experience import _collect_observations
        task_root = self.root / "obs"
        ev0 = task_root / "execution/evaluations/0001"
        ev1 = task_root / "execution/evaluations/0002"
        write_json(ev0 / "harness.json", {
            "kind": "candidate", "eval_tier": "inner", "status": "inner_passed",
            "correct": True, "all_pass": True, "eligible_for_success": False,
            "fresh_process_verified": False, "speedup": {"eager": 0.85, "compile": 1.1},
        })
        write_json(ev1 / "harness.json", {
            "kind": "candidate", "eval_tier": "inner", "status": "inner_passed",
            "correct": True, "all_pass": True, "eligible_for_success": False,
            "fresh_process_verified": False, "speedup": {"eager": 1.25, "compile": 1.4},
        })
        obs = _collect_observations(task_root)
        self.assertEqual([item[0] for item in obs], ["perf_pitfall"])



    def test_complexity_budget_preset_and_ast_complete_snippet(self):
        import ast as _ast
        from .experience import _compact_kernel_snippet, resolve_experience_budget
        self.assertEqual(resolve_experience_budget("L1_P53", "auto", top_k=3), (3072, "L1_single_stage"))
        self.assertEqual(resolve_experience_budget("L1_P39", "auto", top_k=3), (4096, "L1_multi_kernel"))
        self.assertEqual(resolve_experience_budget("L1_P92", "auto", top_k=3), (4096, "L1_multi_kernel"))
        self.assertEqual(resolve_experience_budget("L2_P56", "auto", top_k=3, family="Fused"), (6144, "L2_fused"))
        self.assertEqual(resolve_experience_budget("L1_P53", "auto", top_k=6), (6144, "L1_single_stage"))
        self.assertEqual(resolve_experience_budget("L1_P53", "3072", top_k=3), (3072, "explicit"))

        src = """import torch
import triton
import triton.language as tl

@triton.jit
def _k1(X, Y, N: tl.constexpr):
    idx = tl.arange(0, N)
    tl.store(Y + idx, tl.load(X + idx))

@triton.jit
def _k2(X, Y, N: tl.constexpr):
    # comment
    val = tl.load(X)
    tl.store(Y, val * 2.0)

class ModelNew(torch.nn.Module):
    def forward(self, x):
        return x
"""
        snippet = _compact_kernel_snippet(src, max_chars=240)
        self.assertIn("def _k1", snippet)
        self.assertNotIn("class ModelNew", snippet)
        _ast.parse(snippet)

    def test_ptx_modifier_conflict_is_rejected_before_gpu(self):
        from harness.static_check import scan

        def codes(source):
            return {f["code"] for f in scan(source)}

        bad = (
            "import triton\nimport triton.language as tl\n\n"
            "@triton.jit\ndef k(X, N: tl.constexpr):\n"
            "    i = tl.arange(0, N)\n"
            "    tl.store(X + i, tl.load(X + i, cache_modifier='.cg', eviction_policy='evict_first'))\n"
        )
        self.assertIn("invalid_ptx_modifier_combo", codes(bad))
        for good in (
            "tl.load(X + i, cache_modifier='.cg')",
            "tl.load(X + i, eviction_policy='evict_first')",
            "tl.load(X + i, eviction_policy='evict_last')",
        ):
            self.assertNotIn("invalid_ptx_modifier_combo",
                             codes(bad.replace("cache_modifier='.cg', eviction_policy='evict_first'",
                                               good.split("tl.load(X + i, ")[1].rstrip(")"))))

    def test_profile_digest_survives_the_raw_dump_prefix_cut(self):
        """The digest must carry the counters that live past the old 12k prefix."""
        from .direct_campaign import profile_digest

        raw = "\n".join([
            "aaa__filler_%04d: 1.0" % i for i in range(700)
        ] + [
            "dram__bytes_read.sum: 8587837440.0",
            "dram__bytes_read.sum.pct_of_peak_sustained_elapsed: 89.03",
            "dram__bytes_write.sum: 18255488.0",
            "gpu__time_duration.sum: 10375328.0",
            "lts__throughput.avg.pct_of_peak_sustained_elapsed: 88.04",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed: 12.47",
            "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio: 24.45",
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio: 35.5",
        ])
        # Alphabetical dumps put the useful counters after the old cut point.
        self.assertGreater(len(raw), 12000)
        self.assertNotIn("dram__bytes_read.sum:", raw[:12000])
        profile = {"kernels": [{"name": "k", "duration_us": 10375.0, "dram_throughput_pct": 89.03,
                                "traffic": {"dram_bytes_read": 8587837440.0}}]}
        rule = {"original_shape": [128, 4096, 4095]}
        digest = profile_digest(profile, raw, rule)
        self.assertIn("gpu__time_duration.sum", digest)
        self.assertIn("read_overhead_pct=0.00", digest)
        self.assertIn("lg_throttle", digest)
        self.assertLess(len(digest), 4000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
