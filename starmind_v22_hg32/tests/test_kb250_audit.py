"""Exercise the final evaluator on CPU, without GPU reservations or LLM calls."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

BUNDLE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BUNDLE / "hardgate"), str(BUNDLE / "experience")]
import hard_gate_v33 as gate
import strict_universal_final_eval as evaluator
if sys.platform == "win32":
    # The older experience module imports POSIX locking, unused by these fixtures.
    sys.modules.setdefault("fcntl", types.SimpleNamespace(LOCK_EX=2, LOCK_SH=1, LOCK_UN=8, flock=mock.Mock()))
import experience_v2_v23 as experience


class Hook:
    def __init__(self):
        self.listeners = []

    def add(self, callback):
        self.listeners.append(callback)

    def remove(self, callback):
        self.listeners.remove(callback)

    def __call__(self):
        for callback in self.listeners:
            callback(types.SimpleNamespace(data={"name": "compiled_grid_runner"}))


def cpu_final(behavior="good", tid="L2_P41", dry=False):
    """Real tensor math and gate logic, synthetic timings and Triton launcher."""
    hook = Hook()
    triton = types.SimpleNamespace(knobs=types.SimpleNamespace(
        runtime=types.SimpleNamespace(launch_exit_hook=hook)))

    class Ref(torch.nn.Module):
        def forward(self, x):
            if behavior == "nonfinite" and x[0].item() == -999:
                return x * float("nan")
            return x.clone()

    class Candidate(torch.nn.Module):
        calls = 0
        cached = None

        def forward(self, x):
            self.calls += 1
            if behavior == "exception" and self.calls == 6:
                raise RuntimeError("candidate-only")
            if behavior == "stale" and self.calls >= 11:
                if self.cached is None:
                    self.cached = x.clone()
                hook()
                return self.cached
            if behavior != "zero" and not (behavior == "warm_only" and self.calls > 11):
                hook()
            return x.clone()

    ref = types.SimpleNamespace(Model=Ref, get_inputs=lambda: [torch.randn(4)])
    cand = types.SimpleNamespace(ModelNew=Candidate)
    event = mock.Mock()
    event.elapsed_time.return_value = 1.0
    cpu = torch.device("cpu")
    def generate(shape, dtype, dist, **kwargs):
        return torch.full(shape, -999.0 if dist == "randn" else 1.0, dtype=dtype)

    with ExitStack() as stack:
        patch = lambda *a, **kw: stack.enter_context(mock.patch.object(*a, **kw))
        stack.enter_context(mock.patch.dict(sys.modules, {"triton": triton}))
        patch(evaluator, "load_module", side_effect=[ref, ref if dry else cand])
        patch(evaluator, "build_ood_cases", return_value=[])
        patch(gate, "hard_gate_v33_pre_eval_lint", return_value=[])
        patch(gate, "query_gpu_clock_fingerprint", return_value={"available": True})
        patch(gate, "make_adversarial_tensor", side_effect=generate)
        patch(torch, "device", return_value=cpu)
        for attr in ("set_device", "synchronize", "empty_cache", "manual_seed_all"):
            patch(torch.cuda, attr)
        patch(torch.cuda, "Event", return_value=event)
        patch(torch.cuda, "get_device_name", return_value="test")
        p = Path(__file__)
        return evaluator.run_eval_in_process(p, p, "final", tid, timing_trials=2, warmup=2,
                                             ref_dry_run=dry)


class TestFinalAudit(unittest.TestCase):
    def test_compiled_plan_and_replay(self):
        result = cpu_final()
        self.assertTrue(result["strict_correct"], result)
        self.assertEqual(result["canonical_launch_backend"], "triton_launch_exit_hook")
        self.assertEqual(result["canonical_kernel_names"], ["compiled_grid_runner"])
        self.assertEqual(result["canonical_triton_launches"], 1)
        self.assertEqual(result["replay"]["reused_input_buffers"], 1)
        self.assertEqual(result["adv_cases_passed"], 5)

    def test_candidate_exception_is_not_a_reference_skip(self):
        res = cpu_final("exception")
        self.assertFalse(res["strict_correct"])
        self.assertFalse(res["adv_6dist_passed"])
        self.assertEqual(res["adv_cases_skipped"], 0)
        self.assertIn("candidate-only", res["failure"]["reason"])

    def test_skip_is_neither_success_nor_candidate_failure(self):
        res = cpu_final("nonfinite")
        self.assertEqual(res["adv_cases_skipped"], 1)
        self.assertIsNone(res["adv_cases"][0]["passed"])
        self.assertEqual(res["adv_cases_passed"], 4)
        self.assertTrue(res["strict_correct"])
        skipped = [res["adv_cases"][0]] * 5
        self.assertFalse(evaluator._adversarial_summary(skipped, required=True)["adv_6dist_passed"])

    def test_zero_and_first_call_only_never_qualify(self):
        for behavior in ("zero", "warm_only"):
            res = cpu_final(behavior)
            self.assertTrue(res["correct"])
            self.assertFalse(res["all_pass"])
            self.assertFalse(res["strict_correct"])
            self.assertEqual(res["failure"]["type"], "MissingTritonLaunch")

    def test_output_cache_is_detected_even_with_launch(self):
        res = cpu_final("stale")
        self.assertFalse(res["strict_correct"])
        self.assertEqual(res["failure"]["type"], "ReplayFailed")
        self.assertGreater(res["replay"]["triton_launches"], 0)

    def test_ref_dry_run_and_degenerate_exclusions(self):
        for tid in ["L2_P80", "L2_P23", "L2_P83"]:
            self.assertTrue(cpu_final(tid=tid)["benchmark_excluded"])
        dry = cpu_final(tid="L2_P80", dry=True)
        self.assertTrue(dry["all_pass"])
        self.assertFalse(dry["execution_verified"])

    def test_runtime_hook_cleanup_on_failure(self):
        hook = Hook()
        other = mock.Mock()
        hook.add(other)
        triton = types.SimpleNamespace(knobs=types.SimpleNamespace(
            runtime=types.SimpleNamespace(launch_exit_hook=hook)))
        with mock.patch.dict(sys.modules, {"triton": triton}):
            with self.assertRaises(ValueError):
                with gate.TritonLaunchCounter() as c:
                    hook()
                    raise ValueError()
        self.assertEqual(c.count, 1)
        self.assertEqual(hook.listeners, [other])

class TestWaveAdmission(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.bank = self.root / "bank.json"
        self.bank.write_text('{"cards": {}}', encoding="utf8")
        self.pending = self.root / "pending" / "L2_P41.json"
        self.info = {"task_id": "L2_P41", "level": "L2", "op_families": ["matmul_fusion"]}
        self.audit = cpu_final()
        self.audit["speedup_eager"] = 1.02001

    def distill(self, audit):
        return experience.distill_v24_verified_cards(
            self.root, self.info, audit, self.bank, self.bank, pending_out_path=self.pending)

    def commit(self):
        return experience.commit_v24_wave_bank(
            self.bank, self.bank, self.pending.parent, self.root / "next.json")

    def test_reject_before_paid_call(self):
        with mock.patch.object(experience, "_call_deepseek_v24_distiller") as llm:
            for field, value in (("task_id", "L1_P4"), ("canonical_triton_launches", 0),
                                 ("canonical_triton_launches", None), ("execution_verified", False),
                                 ("contract_id", "legacy"), ("adv_cases_executed", 0),
                                 ("replay", None), ("speedup_eager", float("nan")),
                                 ("speedup_eager", 1.02), ("strict_correct", False)):
                with self.subTest(field=field):
                    self.assertTrue(self.distill({**self.audit, field: value})["rejected"])
            for tid in gate.KB250_EXCLUDED_TASKS:
                self.info["task_id"] = tid
                self.assertTrue(self.distill({**self.audit, "task_id": tid})["rejected"])
            llm.assert_not_called()
            self.assertFalse(self.pending.exists())

    def test_roundtrip_and_tampered_pending(self):
        card = {"id": "register-fusion", "title": "Fuse activation into register epilogue",
                "summary": "Avoid intermediate tensor traffic with fused matmul epilogue.",
                "body": "Apply the final activation to tile accumulators in registers before a single coalesced write.",
                "op_families": ["matmul_fusion"]}
        with mock.patch.object(experience, "_call_deepseek_v24_distiller", return_value=[card]), \
             mock.patch.object(experience, "build_trace_grounded_v25_digest", return_value={}):
            self.assertEqual(self.distill(self.audit)["admitted"], ["register-fusion"])
        pending = json.loads(self.pending.read_text(encoding="utf8"))
        self.assertEqual(pending["strict_audit_summary"]["speedup_eager"], 1.02001)
        self.assertEqual(len(self.commit()["admitted"]), 1)
        pending["strict_audit_summary"]["canonical_triton_launches"] = 0
        self.pending.write_text(json.dumps(pending), encoding="utf8")
        rejected = self.commit()
        self.assertFalse(rejected["admitted"])
        self.assertTrue(rejected["rejected"])
        self.pending.write_text("{}", encoding="utf8")
        self.assertTrue(self.commit()["rejected"])


if __name__ == "__main__":
    unittest.main()
