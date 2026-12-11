#!/usr/bin/env python3
"""Comprehensive 0-GPU Unit Tests for HardGate v3.3, Experience v2.3, GPU-Wiki Curation,
and KB250 Unattended Campaign Scheduler."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

if os.name == "nt" and "fcntl" not in sys.modules:
    _fcntl_stub = types.ModuleType("fcntl")
    _fcntl_stub.LOCK_EX = 2
    _fcntl_stub.LOCK_UN = 8
    _fcntl_stub.flock = lambda *args, **kwargs: None
    sys.modules["fcntl"] = _fcntl_stub

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BUNDLE_ROOT.parent
sys.path.insert(0, str(BUNDLE_ROOT / "hardgate"))
sys.path.insert(0, str(BUNDLE_ROOT / "experience"))
sys.path.insert(0, str(REPO_ROOT / "scripts/starmind_v22_20261208"))

import hard_gate_v33 as hg33
import pre_eval_smoke_guard as pre_guard
import experience_v2_v23 as ev23
import curate_gpu_wiki_a30 as curator
import run_kb250_unattended_campaign as kb250

CLEAN_BANK_PATH = BUNDLE_ROOT / "experience/bank/experience_v22_bank_fp32_clean.json"
FROZEN_HG_PATH = BUNDLE_ROOT / "hardgate/frozen_baseline_hard_gate_v3.py"
EXPECTED_FROZEN_HG_SHA256 = "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f"


class TestHardGateV33AndExperienceV23(unittest.TestCase):
    def test_hg33_pre_eval_lint_catches_int_dot_to_and_sm80_conflict(self) -> None:
        bad_int_to = (
            "import torch\n"
            "def forward(x, dim: int):\n"
            "    s = x.stride(0)\n"
            "    bad = s.to(x.device)\n"
            "    return x\n"
        )
        rej = hg33.hard_gate_v33_pre_eval_lint(bad_int_to)
        codes = {f["code"] for f in rej}
        self.assertIn("python_int_dot_to", codes)

        bad_cache_evict = (
            "import triton.language as tl\n"
            "@triton.jit\n"
            "def k(ptr, offs):\n"
            "    return tl.load(ptr + offs, cache_modifier='.cg', eviction_policy='evict_first')\n"
        )
        rej2 = hg33.hard_gate_v33_pre_eval_lint(bad_cache_evict)
        self.assertIn("sm80_cache_evict_conflict", {f["code"] for f in rej2})

        # Valid Triton @jit .to(tl.int64) and normal tensor .to(device) MUST NOT false-positive
        good_code = (
            "import torch, triton, triton.language as tl\n"
            "@triton.jit\n"
            "def k(ptr, stride_m):\n"
            "    pid = tl.program_id(0).to(tl.int64)\n"
            "    off = pid * stride_m\n"
            "    return tl.load(ptr + off, eviction_policy='evict_first')\n"
            "def forward(x):\n"
            "    y = x.to(torch.float32)\n"
            "    return y\n"
        )
        self.assertEqual(hg33.hard_gate_v33_pre_eval_lint(good_code), [])

    def test_hg33_adversarial_distributions_catch_cancellation_and_impulse(self) -> None:
        import torch

        # 1) high_offset_low_var catches naive one-pass E[x^2] - E[x]^2 variance cancellation
        x_hi = hg33.make_adversarial_tensor((4, 1024), torch.float32, "high_offset_low_var", seed=7)
        ref_var = x_hi.var(dim=-1, unbiased=False)
        naive_var = (x_hi * x_hi).mean(dim=-1) - (x_hi.mean(dim=-1) ** 2)
        welford_like_var = ((x_hi - x_hi.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1)

        res_naive = hg33.evaluate_tensor_pair_v33(ref_var, naive_var, atol=1e-4, rtol=1e-4)
        res_good = hg33.evaluate_tensor_pair_v33(ref_var, welford_like_var, atol=1e-4, rtol=1e-4)
        self.assertFalse(res_naive["passed"], f"Naive E[x^2]-E[x]^2 should FAIL high_offset_low_var: {res_naive}")
        self.assertTrue(res_good["passed"], f"Centered variance should PASS high_offset_low_var: {res_good}")

        # 2) impulse_2p30 catches sliding-window cumsum catastrophic cancellation
        x_imp = hg33.make_adversarial_tensor((2, 64), torch.float32, "impulse_2p30", seed=9)
        k = 4
        # True sliding sum via unfold
        ref_pool = x_imp.unfold(dimension=-1, size=k, step=1).sum(dim=-1)
        # Naive prefix-sum difference
        cs = torch.cat([torch.zeros((2, 1), dtype=torch.float32), torch.cumsum(x_imp, dim=-1)], dim=-1)
        naive_pool = cs[:, k:] - cs[:, :-k]
        res_cs = hg33.evaluate_tensor_pair_v33(ref_pool, naive_pool, atol=1e-4, rtol=1e-4)
        self.assertFalse(res_cs["passed"], f"Cumsum diff should FAIL impulse_2p30: {res_cs}")

    def test_l3_triton_launch_counter_and_fusion_gate(self) -> None:
        class FakeJIT:
            __name__ = "fake_fused_conv_bn_relu"
            def run(self, x):
                return x * 2

        jit_fn = FakeJIT()
        with hg33.TritonLaunchCounter(target_cls=FakeJIT) as c0:
            pass
        self.assertEqual(c0.count, 0)
        v_fail = hg33.check_l3_fusion_gate(ast_rejects=[], all_dist_passed=True, custom_triton_launches=c0.count, speedup_eager=1.15)
        self.assertFalse(v_fail["passed"])
        self.assertIn("zero_custom_triton_launches", v_fail["reasons"])

        with hg33.TritonLaunchCounter(target_cls=FakeJIT) as c1:
            _ = jit_fn.run(3)
            _ = jit_fn.run(4)
        self.assertEqual(c1.count, 2)
        v_ok = hg33.check_l3_fusion_gate(ast_rejects=[], all_dist_passed=True, custom_triton_launches=c1.count, speedup_eager=1.15)
        self.assertTrue(v_ok["passed"])

    def test_v23_throttle_controller_enforces_hard_caps_and_dedup(self) -> None:
        playbook = {
            "schema": "v2.3_playbook",
            "limits": {"max_dynamic_injections": 2, "max_total_cards": 4},
            "buckets": {
                "b1": [{"id": "c_dyn_1"}, {"id": "c_dyn_2"}],
                "b2": [{"id": "c_dyn_2"}, {"id": "c_dyn_3"}],  # c_dyn_2 dup
                "b3": [{"id": "c_dyn_4"}],
                "b4": [{"id": "c_dyn_5"}],
            },
        }
        ctrl = ev23.V23ThrottleController(playbook, initial_card_ids=["c_init_1", "c_init_2"])
        # Trigger 1: remaining slots = 4 - 2 = 2 -> admits c_dyn_1, c_dyn_2 (total=4)
        em1 = ctrl.trigger_bucket("b1", "trig1")
        self.assertEqual(len(em1), 2)
        self.assertEqual(ctrl.dynamic_injection_count, 1)
        self.assertEqual(len(ctrl.injected_card_ids), 4)
        # Trigger 2..5: all must be throttled because total_cards == 4 (and dyn_count <= 2)
        for bn in ("b1", "b2", "b3", "b4"):
            self.assertEqual(ctrl.trigger_bucket(bn, f"trig_{bn}"), [])
        self.assertLessEqual(ctrl.dynamic_injection_count, 2)
        self.assertLessEqual(len(ctrl.injected_card_ids), 4)
        self.assertGreaterEqual(len(ctrl.throttled_events), 4)

    def test_v23_universal_ast_classifier_and_4_arms(self) -> None:
        src_l1_pool = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self): super().__init__(); self.p = nn.AvgPool1d(4)\n  def forward(self, x): return self.p(x)\n"
        src_l3_resnet = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self): super().__init__(); self.c = nn.Conv2d(3,64,3); self.b = nn.BatchNorm2d(64); self.fc = nn.Linear(64,10)\n  def forward(self, x): return self.fc(self.b(self.c(x)))\n"

        info_pool = ev23.classify_task_ast("L1_P44", src_l1_pool)
        self.assertEqual(info_pool["level"], "L1")
        self.assertIn("pooling", info_pool["op_families"])
        self.assertNotIn("reduction", info_pool["op_families"])

        info_res = ev23.classify_task_ast("L3_P10", src_l3_resnet)
        self.assertEqual(info_res["level"], "L3")
        self.assertIn("conv_fusion", info_res["op_families"])
        self.assertIn("normalization", info_res["op_families"])
        self.assertEqual(info_res["bound"], "COMPUTE")

        # Verify Volta V100S hw spec & portability layer tag
        v100 = ev23.hw_constants_summary_v23("nvidia/volta/v100s")
        self.assertEqual(v100["SM"], 80)
        self.assertFalse(v100["HAS_CP_ASYNC"])
        rendered = ev23.render_card_for_hw_v23({"id": "t1", "body": "use tl.dot and num_stages=3", "v2_meta": {"op_families": ["matmul_fusion"]}}, "nvidia/volta/v100s")
        self.assertIn("microarch_schedule", rendered["body"])
        self.assertIn("CP_ASYNC=False", rendered["body"])

        # Verify 4-arm preparation produces valid snapshots and limits
        with tempfile.TemporaryDirectory(prefix="v23_arms_") as td:
            tmp = Path(td)
            for arm in ev23.VALID_ARMS:
                r = ev23.prepare_v23_arm_run(
                    arm, "L2_P99", f"ut_{arm}",
                    ref_source="import torch, torch.nn as nn\nclass Model(nn.Module):\n  def forward(self, x): return torch.softmax(torch.nn.functional.gelu(torch.matmul(x, x)), dim=-1)\n",
                    human_bank_path=CLEAN_BANK_PATH,
                    self_evo_bank_path=CLEAN_BANK_PATH,
                    out_dir=tmp,
                )
                if arm == "EXP_OFF":
                    self.assertEqual(r["effective_exp_mode"], "off")
                elif arm == "HUMAN_WIKI":
                    self.assertFalse(r["receipt"]["dynamic_rescue_enabled"])
                    self.assertEqual(r["receipt"]["limits"]["max_dynamic_injections"], 0)
                else:
                    self.assertTrue(r["receipt"]["dynamic_rescue_enabled"])
                    self.assertEqual(r["receipt"]["limits"]["max_dynamic_injections"], 2)
                    self.assertEqual(r["receipt"]["limits"]["max_total_cards"], 4)

    def test_curator_prefilter_and_postcheck_anti_contamination(self) -> None:
        amd_rec = {"id": "amd.mi308x.flydsl.foo", "type": "technique-card", "retrieval": {"scope": {"vendor": "amd", "arch": "cdna3", "dsl": "flydsl"}}, "payload": {"lesson": "flydsl"}}
        ok1, r1 = curator.prefilter_wiki_record(amd_rec)
        self.assertFalse(ok1)
        self.assertIn("flydsl", r1)

        good_rec = {
            "id": "nvidia.b200.triton.split-k",
            "type": "anti-strategy",
            "retrieval": {"scope": {"vendor": "nvidia", "arch": "blackwell", "dsl": "triton"}},
            "payload": {"lesson": "When grid_CTAs < SM, use split-K in Triton to saturate SMs."},
        }
        ok2, _ = curator.prefilter_wiki_record(good_rec)
        self.assertTrue(ok2)

        bad_out = {"keep": True, "card_id": "human-wiki-x", "title": "Use FP8", "summary": "fast", "body": "Cast to tl.int8 for 10x speed on A30 " * 5, "op_families": ["matmul_fusion"], "level_scope": ["L2"]}
        ok3, r3 = curator.postcheck_curated_card(bad_out)
        self.assertFalse(ok3)
        self.assertIn("forbidden_low_precision_leak", r3)

    def test_kb250_scheduler_tiered_budgets_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb_root = Path(td)
            for lvl_num, count in ((1, 10), (2, 10), (3, 5)):
                d = kb_root / "KernelBench" / f"level{lvl_num}"
                d.mkdir(parents=True, exist_ok=True)
                for i in range(1, count + 1):
                    (d / f"{i}_dummy_op.py").write_text("import torch\n", encoding="utf-8")

            q = kb250.build_kb250_jobs(kb_root)
            # 25 tasks x 4 arms = 100 jobs (75 stage1 + 25 stage2)
            self.assertEqual(len(q), 100)
            self.assertEqual(sum(1 for j in q if j["stage"] == 1), 75)
            self.assertEqual(sum(1 for j in q if j["stage"] == 2), 25)
            # Wave 1 must interleave 2 L1 + 2 L2 + 1 L3 across all 3 Stage-1 arms (15 jobs)
            w1_s1 = [j for j in q if j["stage"] == 1 and j["wave"] == 1]
            self.assertEqual(len(w1_s1), 15)
            self.assertEqual({j["level"] for j in w1_s1}, {"L1", "L2", "L3"})

            by_lvl = {j["level"]: (j["episodes"], j["token_budget"], j["gate_profile"]) for j in q}
            self.assertEqual(by_lvl["L1"], (2, 4_500_000, "l12_pure_triton"))
            self.assertEqual(by_lvl["L2"], (3, 8_000_000, "l12_pure_triton"))
            self.assertEqual(by_lvl["L3"], (5, 12_000_000, "l3_fusion_verified"))
            self.assertEqual(kb250.LEVEL_CONFIG["L1"]["guided_episodes"], 1)
            self.assertEqual(kb250.LEVEL_CONFIG["L2"]["guided_episodes"], 1)
            self.assertEqual(kb250.LEVEL_CONFIG["L3"]["guided_episodes"], 2)

    def test_waveA_promoted_kernels_zero_false_positive_static_lint(self) -> None:
        kdir = REPO_ROOT / "results/waveA_3arm_ablation_20261208/promoted_kernels"
        if kdir.is_dir():
            files = sorted(kdir.glob("*.py"))
            self.assertGreaterEqual(len(files), 10)
            for p in files:
                res = pre_guard.run_pre_eval_guard(p, run_ood_smoke=False)
                self.assertTrue(res["passed"], f"Wave A promoted kernel {p.name} falsely rejected by pre-eval lint: {res}")

    def test_frozen_baseline_hard_gate_untouched(self) -> None:
        self.assertEqual(hashlib.sha256(FROZEN_HG_PATH.read_bytes()).hexdigest(), EXPECTED_FROZEN_HG_SHA256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
