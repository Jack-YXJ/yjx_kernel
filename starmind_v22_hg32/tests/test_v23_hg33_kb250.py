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
    _fcntl_stub.LOCK_SH = 1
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


def verified_audit(task_id, speedup, **extra):
    return {
        "task_id": task_id, "contract_id": hg33.FINAL_AUDIT_CONTRACT, "mode": "final",
        "valid": True, "strict_correct": True, "all_pass": True, "adv_6dist_passed": True,
        "adv_cases_executed": 5, "adv_cases_passed": 5, "canonical_triton_launches": 1,
        "execution_verified": True, "replay": {"passed": True, "triton_launches": 1},
        "speedup_eager": speedup, "l3_fusion_gate": {"l3_fusion_verified": True}, **extra,
    }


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
                elif arm in ("HUMAN_WIKI", "WIKI_STATIC", "WIKI_PLUS_EVO"):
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

    def test_v24_p0_fixes_ast_distillation_hardgate_and_clean_queue(self) -> None:
        # 1. ast.MatMult (`A @ B`) detected accurately
        mm_src = "import torch\nclass Model(torch.nn.Module):\n  def forward(self, a, b): return a @ b\n"
        info_mm = ev23.classify_task_ast("L1_P999", mm_src)
        self.assertIn("matmul_fusion", info_mm["op_families"])
        self.assertIn("gemm_epilogue", info_mm["op_families"])

        # 2. L3_P4 conv_fusion is NEVER overwritten to GEMM; HardGate boilerplate & low speedup rejected; joint dedup works
        conv_src = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self): super().__init__(); self.c = nn.Conv2d(3,16,3)\n  def forward(self, x): return self.c(x)\n"
        info_conv = ev23.classify_task_ast("L3_P4", conv_src)
        self.assertIn("conv_fusion", info_conv["op_families"])
        self.assertNotIn("matmul_fusion", info_conv["op_families"])

        static_bank = json.loads(CLEAN_BANK_PATH.read_text(encoding="utf-8"))
        empty_evo = {"schema": 1, "v2_schema": "2.4", "round": 0, "cards": {}}
        good_conv_card = {
            "id": "conv-im2col-epilogue-reg-fusion",
            "title": "Fuse implicit GEMM Conv2d epilogue in registers before HBM store",
            "summary": "Eliminate intermediate HBM write between implicit-GEMM conv accumulation and bias/ReLU activation by fusing epilogue in registers.",
            "role": "technique",
            "op_families": ["conv_fusion"],
            "parametric_rule": "Keep tile working set <= 0.5*L2_BYTES and fuse epilogue in registers.",
            "body": "When running Conv2d+Bias+Act on Ampere, keep accumulation in FP32 registers and apply bias and activation epilogue before a single coalesced store to HBM, eliminating intermediate tensor memory traffic.",
        }
        # Gate 1 rejects speedup <= 1.02
        _, rec_slow = ev23.validate_and_admit_v24_cards(
            [good_conv_card], static_bank, empty_evo, info_conv, verified_audit("L3_P4", 1.01),
        )
        self.assertEqual(rec_slow["admitted"], [])

        # Gate 2 rejects HardGate boilerplate restatement
        boilerplate_card = {
            "id": "hardgate-ieee-rule",
            "title": "Always enforce HardGate pure-FP32 contract and input_precision='ieee'",
            "summary": "Never disable IEEE FP32 precision and avoid PyTorch fallback under strict FP32 gate.",
            "role": "technique",
            "op_families": ["conv_fusion"],
            "body": "Always pass input_precision='ieee', set allow_tf32=False, and avoid any PyTorch fallback to satisfy HardGate strict FP32 checks.",
        }
        _, rec_bp = ev23.validate_and_admit_v24_cards(
            [boilerplate_card], static_bank, empty_evo, info_conv, verified_audit("L3_P4", 1.50),
        )
        self.assertEqual(rec_bp["admitted"], [])
        self.assertTrue(any("boilerplate" in r["reason"] for r in rec_bp["rejected"]))

        # Valid conv card admitted with exact `conv_fusion` family (NOT overwritten to GEMM!)
        evo1, rec_ok = ev23.validate_and_admit_v24_cards(
            [good_conv_card], static_bank, empty_evo, info_conv, verified_audit("L3_P4", 1.45),
        )
        self.assertEqual(len(rec_ok["admitted"]), 1)
        admitted_card = evo1["cards"][rec_ok["admitted"][0]]
        self.assertEqual(admitted_card["v2_meta"]["op_families"], ["conv_fusion"])

        # Same card on another conv task merges cleanly into existing evo card (no duplication)
        info_conv2 = ev23.classify_task_ast("L3_P9", conv_src)
        evo2, rec_mrg = ev23.validate_and_admit_v24_cards(
            [good_conv_card], static_bank, evo1, info_conv2, verified_audit("L3_P9", 1.38),
        )
        self.assertEqual(len(rec_mrg["admitted"]), 0)
        self.assertEqual(len(rec_mrg["merged"]), 1)
        self.assertEqual(len(evo2["cards"]), 1)

        # 3. L3 symptom playbook NEVER injects pure-Triton "eliminate all PyTorch" rule
        pb_l3 = ev23.build_v23_symptom_playbook(static_bank["cards"], info_conv, "nvidia/ampere/a30", loto=True)
        hg_body = pb_l3["buckets"]["hardgate_reject"][0]["body"].lower()
        self.assertNotIn("eliminate all pytorch", hg_body)

        # 4. HardGate v3.3 lint catches tl.dot without input_precision='ieee' & FP16; L3 gate catches NaN / canonical_launches=0
        bad_dot = "import triton.language as tl\ndef k(a, b): return tl.dot(a, b)\n"
        rej_dot = hg33.hard_gate_v33_pre_eval_lint(bad_dot)
        self.assertTrue(any(f["code"] == "triton_dot_not_ieee_fp32" for f in rej_dot))
        bad_fp16 = "import torch\ndef f(x): return x.half()\n"
        rej_fp16 = hg33.hard_gate_v33_pre_eval_lint(bad_fp16)
        self.assertTrue(any(f["code"] == "reduced_precision_fp16_bf16" for f in rej_fp16))

        v_nan = hg33.check_l3_fusion_gate(ast_rejects=[], all_dist_passed=True, custom_triton_launches=5, speedup_eager=float("nan"), canonical_triton_launches=1)
        self.assertFalse(v_nan["passed"])
        v_zero_canon = hg33.check_l3_fusion_gate(ast_rejects=[], all_dist_passed=True, custom_triton_launches=5, speedup_eager=1.50, canonical_triton_launches=0)
        self.assertFalse(v_zero_canon["passed"])
        self.assertFalse(v_zero_canon["l3_fusion_verified"])
        v_eq = hg33.check_l3_fusion_gate(ast_rejects=[], all_dist_passed=True, custom_triton_launches=5, speedup_eager=1.02, canonical_triton_launches=1)
        self.assertFalse(v_eq["passed"])

        # Multi-output tuple comparison checks ALL elements, not just output[0]
        import torch
        t_ok = torch.ones(4)
        t_bad = torch.zeros(4)
        pair_bad = hg33.evaluate_tensor_pair_v33((t_ok, t_ok), (t_ok, t_bad))
        self.assertFalse(pair_bad["passed"])

        # 5. Verify ev22.build_high_snr_digest symbol exists (prevents distill AttributeError regression)
        self.assertTrue(callable(getattr(ev23.ev22, "build_high_snr_digest", None)))

        # 6. Clean 600-run v2.4 stratified queue & wave-synchronized deterministic commit
        with tempfile.TemporaryDirectory() as td:
            kb_root = Path(td) / "kb"
            for lvl_num, count in ((1, 100), (2, 100), (3, 50)):
                d = kb_root / "KernelBench" / f"level{lvl_num}"
                d.mkdir(parents=True, exist_ok=True)
                for i in range(1, count + 1):
                    op = "torch.matmul(x, x)" if i % 3 == 0 else ("torch.nn.functional.conv2d(x, x)" if i % 3 == 1 else "torch.softmax(x, dim=-1)")
                    (d / f"{i}_op.py").write_text(f"import torch\nclass Model(torch.nn.Module):\n  def forward(self, x): return {op}\n", encoding="utf-8")
            q24 = kb250.build_v24_clean_jobs(kb_root, seed=20261213)
            self.assertEqual(len(q24), 600)
            self.assertEqual(sum(1 for j in q24 if j["stage"] == 1), 500)
            self.assertEqual(sum(1 for j in q24 if j["arm"] == "EXP_OFF"), 50)
            self.assertEqual(sum(1 for j in q24 if j["rep"] == 2), 50)
            # Check budgets match clean v2.4 budget-safe tiers
            b_by_lvl = {j["level"]: j["token_budget"] for j in q24}
            self.assertEqual(b_by_lvl, {"L1": 3_000_000, "L2": 5_500_000, "L3": 9_000_000})
            # Check unconfounded parity between WIKI_STATIC and WIKI_PLUS_EVO when evo bank is empty
            out_t = Path(td) / "out"
            store = kb250.CampaignStore(out_t, CLEAN_BANK_PATH, q24, cost_fuse_usd=255.0, protocol="v24_clean")
            rw = ev23.prepare_v23_arm_run("WIKI_STATIC", "L1_P1", "u_w", ref_source=mm_src, human_bank_path=CLEAN_BANK_PATH, out_dir=out_t)
            rwe = ev23.prepare_v23_arm_run("WIKI_PLUS_EVO", "L1_P1", "u_we", ref_source=mm_src, human_bank_path=CLEAN_BANK_PATH, self_evo_bank_path=store.wave_evo_bank_path(1), out_dir=out_t)
            self.assertEqual(rw["routing_mode"], rwe["routing_mode"])
            self.assertEqual(rw["inject_ids"], rwe["inject_ids"])
            self.assertEqual(rw["receipt"]["dynamic_rescue_enabled"], False)
            self.assertEqual(rwe["receipt"]["dynamic_rescue_enabled"], False)

            # Stage 2 hard barrier: at Wave 1 start, ONLY Wave-1 (20) + Wave-2 WIKI_STATIC lookahead (10) = 30 jobs are runnable (NOT 97!)
            runnable0, ip0, done0, tot0, _ = store.counts()
            self.assertEqual((runnable0, ip0, done0, tot0), (30, 0, 0, 600))

    def test_v25_trace_grounded_distillation_prereq_routing_and_cond_atol(self) -> None:
        # 1. AST trace pruning isolates model.eval() kernels and blacklists self.training dead branches
        sample_kernel = (
            "import torch, torch.nn as nn, triton, triton.language as tl\n"
            "@triton.jit\ndef _gemm_bn_train_raw_kernel(x_ptr): pass\n"
            "@triton.jit\ndef _gemm_eval_fused_affine_kernel(x_ptr): pass\n"
            "class ModelNew(nn.Module):\n"
            "    def forward(self, x):\n"
            "        if self.training:\n"
            "            _gemm_bn_train_raw_kernel[(1,)](x)\n"
            "            return x\n"
            "        _gemm_eval_fused_affine_kernel[(1,)](x)\n"
            "        return x\n"
        )
        tr = ev23._prune_training_only_branches_and_extract_eval_trace(sample_kernel)
        self.assertEqual(tr["eval_kernels"], ["_gemm_eval_fused_affine_kernel"])
        self.assertEqual(tr["dead_training_kernels"], ["_gemm_bn_train_raw_kernel"])

        static_bank = json.loads(CLEAN_BANK_PATH.read_text(encoding="utf-8"))
        empty_evo = {"schema": 1, "v2_schema": "2.4", "round": 0, "cards": {}}
        info_l2p41 = {
            "task_id": "L2_P41",
            "level": "L2",
            "op_families": ["elementwise", "gemm_epilogue", "matmul_fusion", "normalization"],
            "bound": "COMPUTE",
        }
        # 2a. Reject card attributing speedup to dead training kernel
        dead_branch_card = {
            "id": "bad-train-branch",
            "title": "Fuse GEMM with training batch stats via _gemm_bn_train_raw_kernel",
            "summary": "Accumulate batch statistics inside _gemm_bn_train_raw_kernel epilogue in registers.",
            "role": "technique",
            "op_families": ["matmul_fusion", "normalization"],
            "body": "Use _gemm_bn_train_raw_kernel to fuse batch stat accumulation into the GEMM tile epilogue before storing to HBM.",
        }
        _, rec_dead = ev23.validate_and_admit_v24_cards(
            [dead_branch_card], static_bank, empty_evo, info_l2p41,
            verified_audit("L2_P41", 1.1325, dead_training_kernels=["_gemm_bn_train_raw_kernel"]),
        )
        self.assertEqual(rec_dead["admitted"], [])
        self.assertTrue(any("dead_training_branch" in r["reason"] for r in rec_dead["rejected"]))

        # 2b. Reject single-pass E[x^2] - E[x]^2 variance anti-pattern
        unstable_var_card = {
            "id": "bad-single-pass-var",
            "title": "Single-pass BatchNorm variance epilogue fusion",
            "summary": "Accumulate sum and psq in registers and compute variance via E[y^2] - E[y]^2.",
            "role": "technique",
            "op_families": ["matmul_fusion", "normalization"],
            "body": "In each GEMM tile epilogue, accumulate psum and psq in registers, then compute variance = psq / N - mean**2 in a reduction kernel.",
        }
        _, rec_var = ev23.validate_and_admit_v24_cards(
            [unstable_var_card], static_bank, empty_evo, info_l2p41, verified_audit("L2_P41", 1.1325),
        )
        self.assertEqual(rec_var["admitted"], [])
        self.assertTrue(any("unstable_single_pass_variance" in r["reason"] for r in rec_var["rejected"]))

        # 2c. Admit clean eval-path GEMM+BN affine fusion card -> verify Prerequisite-Subset Routing blocks hijacking plain GEMM+Act!
        clean_bn_card = {
            "id": "gemm-eval-bn-affine-epilogue-fusion",
            "title": "Pre-fold running-stats BatchNorm1d affine scale/shift into GEMM register epilogue",
            "summary": "In eval mode, fold BatchNorm1d running mean/var/gamma/beta into per-channel scale and bias and fuse with GELU/ReLU in GEMM registers.",
            "role": "technique",
            "op_families": ["elementwise", "gemm_epilogue", "matmul_fusion", "normalization"],
            "body": "Precompute inv_std = rsqrt(running_var + eps), scale = weight * inv_std, shift = bias - running_mean * scale, and fuse scale*acc + shift + GELU + ReLU directly in GEMM accumulator registers before a single coalesced HBM store.",
        }
        evo_bn, rec_bn = ev23.validate_and_admit_v24_cards(
            [clean_bn_card], static_bank, empty_evo, info_l2p41, verified_audit("L2_P41", 1.1325),
        )
        self.assertEqual(rec_bn["admitted"], ["gemm-eval-bn-affine-epilogue-fusion"])
        adm_meta = evo_bn["cards"]["gemm-eval-bn-affine-epilogue-fusion"]["v2_meta"]
        self.assertIn("normalization", adm_meta["required_families"])

        merged_cards = {**static_bank["cards"], **evo_bn["cards"]}
        # Plain Linear + Mish (NO normalization!) MUST NOT select the BatchNorm card!
        plain_gemm_act = {
            "task_id": "L2_P29",
            "level": "L2",
            "op_families": ["elementwise", "gemm_epilogue", "matmul_fusion"],
            "bound": "COMPUTE",
        }
        sel_plain, _ = ev23.select_v23_cards(merged_cards, plain_gemm_act, "nvidia/ampere/a30", loto=True, top_k=2)
        self.assertNotIn("gemm-eval-bn-affine-epilogue-fusion", sel_plain)
        # Another Linear + BatchNorm + Act task (L2_P999) MUST be eligible to select it!
        other_gemm_bn = {
            "task_id": "L2_P999",
            "level": "L2",
            "op_families": ["elementwise", "gemm_epilogue", "matmul_fusion", "normalization"],
            "bound": "COMPUTE",
        }
        sel_bn, _ = ev23.select_v23_cards(merged_cards, other_gemm_bn, "nvidia/ampere/a30", loto=True, top_k=2)
        self.assertIn("gemm-eval-bn-affine-epilogue-fusion", sel_bn)

        # 3. Condition-number-aware FP32 tolerance rescues legal 27-ULP inner-product cancellation while still catching variance collapse
        import torch
        ref_conv_offset = torch.tensor([8000.0, -19.721985], dtype=torch.float32)
        cand_conv_offset = torch.tensor([8000.004, -19.735168], dtype=torch.float32)  # diff = 0.013183 (~27 ULP of 4096 partial sum)
        # Fails on canon_0 (strict 1e-4), PASSES on adv_high_offset_low_var (eff_atol = 5e-6 * 8000 = 0.04)
        self.assertFalse(hg33.evaluate_tensor_pair_v33(ref_conv_offset, cand_conv_offset, atol=1e-4, rtol=1e-4, case_name="canon_0")["passed"])
        self.assertTrue(hg33.evaluate_tensor_pair_v33(ref_conv_offset, cand_conv_offset, atol=1e-4, rtol=1e-4, case_name="adv_high_offset_low_var")["passed"])
        # Naive variance collapse (ref_var = 1e-4, cand_var = 0.0 -> diff = 1e-4, max|ref|=1e-4 -> eff_atol stays 1e-4; or cand_var=0.5 -> FAILS!)
        ref_var = torch.tensor([1e-4, 1e-4], dtype=torch.float32)
        cand_var_bad = torch.tensor([0.0, 0.25], dtype=torch.float32)
        self.assertFalse(hg33.evaluate_tensor_pair_v33(ref_var, cand_var_bad, atol=1e-4, rtol=1e-4, case_name="adv_high_offset_low_var")["passed"])

        # 4. Import-alias tl.dot & float8 / autocast static lint
        alias_dot = "import triton.language as T\ndef k(a, b): return T.dot(a, b)\n"
        self.assertTrue(any(f["code"] == "triton_dot_not_ieee_fp32" for f in hg33.hard_gate_v33_pre_eval_lint(alias_dot)))
        from_dot = "from triton.language import dot as mydot\ndef k(a, b): return mydot(a, b)\n"
        self.assertTrue(any(f["code"] == "triton_dot_not_ieee_fp32" for f in hg33.hard_gate_v33_pre_eval_lint(from_dot)))
        ac_src = "import torch\ndef f(x):\n  with torch.autocast('cuda'): return x\n"
        self.assertTrue(any(f["code"] == "reduced_precision_autocast" for f in hg33.hard_gate_v33_pre_eval_lint(ac_src)))

    def test_v25_hardened_stability_and_routing_fixes(self) -> None:
        # 1. Clock health gate: accepts A30 P0 930MHz base clock; rejects thermal/power throttle, P8, or low HBM/SM
        ok_a30, _ = kb250.is_audit_clock_healthy({
            "available": True, "sm_mhz": 930, "mem_mhz": 1215,
            "pstate": "P0", "throttle_mask_hex": "0x0000000000000000", "hw_throttled": False,
        })
        self.assertTrue(ok_a30)
        ok_idle_bit, _ = kb250.is_audit_clock_healthy({
            "available": True, "sm_mhz": 930, "mem_mhz": 1215,
            "pstate": "P0", "throttle_mask_hex": "0x0000000000000001", "hw_throttled": False,
        })
        self.assertTrue(ok_idle_bit)
        for bad_clk in (
            {"available": True, "sm_mhz": 930, "mem_mhz": 1215, "pstate": "P0", "throttle_mask_hex": "0x0000000000000004"},
            {"available": True, "sm_mhz": 1350, "mem_mhz": 1215, "pstate": "P0", "hw_throttled": True},
            {"available": True, "sm_mhz": 930, "mem_mhz": 1215, "pstate": "P8"},
            {"available": True, "sm_mhz": 930, "mem_mhz": 405, "pstate": "P0"},
            {"available": True, "sm_mhz": 210, "mem_mhz": 1215, "pstate": "P0"},
        ):
            ok_b, _ = kb250.is_audit_clock_healthy(bad_clk)
            self.assertFalse(ok_b, f"Expected unhealthy clock for {bad_clk}")

        # 2. Exact L2_P41 required_families bug fix + BatchNorm subtype isolation + list_notes snapshot leak seal
        l2_p41_src = (
            "import torch, torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "  def __init__(self):\n"
            "    super().__init__()\n"
            "    self.fc = nn.Linear(128, 128)\n"
            "    self.bn = nn.BatchNorm1d(128)\n"
            "  def forward(self, x): return torch.relu(self.bn(self.fc(x)))\n"
        )
        tinfo_p41 = ev23.classify_task_ast("L2_P41", l2_p41_src)
        self.assertIn("batchnorm", tinfo_p41["op_families"])
        self.assertIn("matmul_fusion", tinfo_p41["op_families"])

        static_bank = json.loads(CLEAN_BANK_PATH.read_text(encoding="utf-8"))
        empty_evo = {"schema": 1, "v2_schema": "2.4", "round": 0, "cards": {}}
        # Deliberately omit matmul_fusion from raw op_families (the exact DeepSeek distiller output from Wave 1!)
        p41_card_raw = {
            "id": "eval-bn-gemm-epilogue-fusion",
            "title": "Fuse eval-mode BatchNorm affine + GELU + ReLU into GEMM epilogue with pre-transposed weight",
            "summary": "For inference-only GEMM followed by BatchNorm1d, pre-transpose linear weight and fuse BN running_mean/running_var affine + activation into GEMM epilogue.",
            "role": "technique",
            "op_families": ["gemm_epilogue", "normalization"],
            "required_families": ["matmul_fusion", "normalization"],
            "body": "In eval mode, fold BatchNorm1d running_mean/running_var into scale/shift and fuse z = acc*scale + shift inside the GEMM register epilogue with pre-transposed (K,N) weight.",
        }
        evo_bank2, rec = ev23.validate_and_admit_v24_cards(
            [p41_card_raw], static_bank, empty_evo, tinfo_p41, verified_audit("L2_P41", 1.1325)
        )
        self.assertEqual(rec["admitted"], ["eval-bn-gemm-epilogue-fusion"])
        req_f = evo_bank2["cards"]["eval-bn-gemm-epilogue-fusion"]["v2_meta"]["required_families"]
        self.assertIn("matmul_fusion", req_f)
        self.assertIn("normalization", req_f)
        self.assertIn("batchnorm", req_f)

        with tempfile.TemporaryDirectory() as td:
            evo_p = Path(td) / "evo_wave2.json"
            evo_p.write_text(json.dumps(evo_bank2), encoding="utf-8")
            # Must NOT appear in inject_ids OR list_notes snapshot for Conv2d+BN2d, Linear+LayerNorm, or L1 AvgPool!
            conv_bn_src = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.c = nn.Conv2d(3,16,3)\n    self.bn = nn.BatchNorm2d(16)\n"
            lin_ln_src = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.fc = nn.Linear(64,64)\n    self.ln = nn.LayerNorm(64)\n"
            l1_pool_src = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.p = nn.AvgPool3d(2)\n"
            lin_bn_other_src = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.fc = nn.Linear(64,64)\n    self.bn = nn.BatchNorm1d(64)\n"

            for tid, src in (("L2_P72", conv_bn_src), ("L2_P998", lin_ln_src), ("L1_P46", l1_pool_src)):
                r = ev23.prepare_v23_arm_run(
                    "WIKI_PLUS_EVO", tid, f"t_{tid}", ref_source=src,
                    human_bank_path=CLEAN_BANK_PATH, self_evo_bank_path=evo_p, out_dir=Path(td),
                )
                snap_cards = json.loads(r["snapshot_path"].read_text(encoding="utf-8"))["cards"]
                self.assertNotIn("eval-bn-gemm-epilogue-fusion", r["inject_ids"], f"Leaked inject on {tid}")
                self.assertNotIn("eval-bn-gemm-epilogue-fusion", snap_cards, f"Leaked list_notes snapshot on {tid}")

            # MUST appear in snapshot AND be eligible on another L2 Linear + BatchNorm task!
            r_ok = ev23.prepare_v23_arm_run(
                "WIKI_PLUS_EVO", "L2_P999", "t_ok", ref_source=lin_bn_other_src,
                human_bank_path=CLEAN_BANK_PATH, self_evo_bank_path=evo_p, out_dir=Path(td),
            )
            snap_ok = json.loads(r_ok["snapshot_path"].read_text(encoding="utf-8"))["cards"]
            self.assertIn("eval-bn-gemm-epilogue-fusion", snap_ok)
            self.assertIn("eval-bn-gemm-epilogue-fusion", r_ok["inject_ids"])

        # 3. Eval-trace boolean alias propagation (`use_batch_stats = self.training`)
        alias_kernel = (
            "import torch.nn as nn, triton\n"
            "@triton.jit\ndef _dead_train_bn(x): pass\n"
            "@triton.jit\ndef _live_eval_bn(x): pass\n"
            "class ModelNew(nn.Module):\n"
            "  def forward(self, x):\n"
            "    use_batch_stats = self.training\n"
            "    if use_batch_stats:\n"
            "      _dead_train_bn[(1,)](x)\n"
            "    else:\n"
            "      _live_eval_bn[(1,)](x)\n"
            "    return x\n"
        )
        tr_alias = ev23._prune_training_only_branches_and_extract_eval_trace(alias_kernel)
        self.assertEqual(tr_alias["eval_kernels"], ["_live_eval_bn"])
        self.assertEqual(tr_alias["dead_training_kernels"], ["_dead_train_bn"])

        # 4. Symmetric OOM exclusion + Salvage selector + Plan SHA-256
        with tempfile.TemporaryDirectory() as td:
            kb_root = Path(td) / "kb"
            mm_src = "import torch\nclass Model(torch.nn.Module):\n  def forward(self, a, b): return torch.matmul(a, b)\n"
            for i in range(1, 5):
                p = kb_root / "KernelBench/level1" / f"{i}_Op.py"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(mm_src, encoding="utf-8")
            q24 = kb250.build_v24_clean_jobs(kb_root, seed=20261213)
            out_t = Path(td) / "out"
            store = kb250.CampaignStore(out_t, CLEAN_BANK_PATH, q24, cost_fuse_usd=255.0, protocol="v24_clean")
            self.assertEqual(len(store.plan_sha256), 64)
            store.record_oom_exclusion("L1_P1", "v0_eval_21.28GiB+need_4.00GiB>23.60GiB")
            m_after = json.loads(store.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(m_after["protocol_version"], "v2.5_hardened")
            self.assertIn("L1_P1__WIKI_STATIC", m_after["jobs"])
            self.assertIn("L1_P1__WIKI_PLUS_EVO", m_after["jobs"])
            self.assertTrue(m_after["jobs"]["L1_P1__WIKI_STATIC"]["infra_invalid"])
            self.assertIn("a30_24gb_hw_oom", m_after["jobs"]["L1_P1__WIKI_PLUS_EVO"]["error_note"])

            # Salvage selector picks fastest passing legal Triton kernel (ignoring V0 ref & slow/illegal ones)
            tdir = Path(td) / "run_salv" / "L1_P72"
            ev_v0 = tdir / "execution/evaluations/ev0"
            ev_fast = tdir / "execution/evaluations/ev1"
            ev_bad = tdir / "execution/evaluations/ev2"
            for d in (ev_v0, ev_fast, ev_bad):
                d.mkdir(parents=True, exist_ok=True)
            (ev_v0 / "status.json").write_text(json.dumps({
                "contract": {"allow_v0_reference": True},
                "result": {"all_pass": True, "latency_us_geomean": 15000.0},
            }), encoding="utf-8")
            good_k = "import triton, triton.language as tl\n@triton.jit\ndef k(x): pass\n"
            bad_k = "import triton\n@triton.autotune(configs=[], key=['N'])\n@triton.jit\ndef k(x): pass\n"
            (ev_fast / "kernel.py").write_text(good_k, encoding="utf-8")
            (ev_fast / "status.json").write_text(json.dumps({
                "contract": {"allow_v0_reference": False},
                "result": {"all_pass": True, "latency_us_geomean": 4900.0, "speedup_vs_ref_geomean": 3.06},
            }), encoding="utf-8")
            (ev_bad / "kernel.py").write_text(bad_k, encoding="utf-8")
            (ev_bad / "status.json").write_text(json.dumps({
                "contract": {"allow_v0_reference": False},
                "result": {"all_pass": True, "latency_us_geomean": 1000.0, "speedup_vs_ref_geomean": 15.0},
            }), encoding="utf-8")
            salv_out = Path(td) / "salvaged.py"
            import hard_gate_v32 as hg32_mod
            smeta = kb250.extract_best_salvage_kernel(tdir, salv_out, hg32_mod, hg33)
            self.assertIsNotNone(smeta)
            self.assertEqual(smeta["eval_id"], "ev1")
            self.assertEqual(salv_out.read_text(encoding="utf-8"), good_k)

    def test_frozen_baseline_hard_gate_untouched(self) -> None:
        self.assertEqual(hashlib.sha256(FROZEN_HG_PATH.read_bytes()).hexdigest(), EXPECTED_FROZEN_HG_SHA256)

    def test_scheme_c_unlock_exp_off_per_wave_keeps_plan_sha_and_prioritizes(self) -> None:
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td, patch.object(kb250, "estimate_spend_usd", return_value={"estimated_usd": 0.0}):
            root = Path(td)
            kb_root = root / "kb"
            mm_src = "import torch\nclass Model(torch.nn.Module):\n  def forward(self, a, b): return torch.matmul(a, b)\n"
            for i in range(1, 21):
                for lvl, lv_dir in ((1, "level1"), (2, "level2"), (3, "level3")):
                    if lvl == 3 and i > 10:
                        continue
                    p = kb_root / "KernelBench" / lv_dir / f"{i}_Op.py"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(mm_src, encoding="utf-8")

            q24 = kb250.build_v24_clean_jobs(kb_root, seed=20261213)
            out_legacy = root / "out_legacy"
            s_legacy = kb250.CampaignStore(out_legacy, CLEAN_BANK_PATH, q24, cost_fuse_usd=255.0, protocol="v24_clean")
            s_legacy.init_manifest()

            out_c = root / "out_c"
            s_c = kb250.CampaignStore(out_c, CLEAN_BANK_PATH, q24, cost_fuse_usd=255.0, protocol="v24_clean")
            s_c.init_manifest()
            self.assertEqual(s_legacy.plan_sha256, s_c.plan_sha256)
            kb250.write_json_atomic(s_c.policy_path, {
                "schema": 1, "unlock_exp_off_per_wave": True, "prioritize_unlocked_exp_off": True,
            })

            # Complete all Wave 1 Stage 1 jobs in both stores; leave Wave 2 incomplete
            w1_s1 = [j for j in q24 if j["stage"] == 1 and j["wave"] == 1]
            self.assertTrue(len(w1_s1) > 0)
            for st in (s_legacy, s_c):
                for j in w1_s1:
                    claimed = st.claim_next("w0", 0, "GPU-0")
                    self.assertIsNotNone(claimed)
                    if claimed["wave"] != 1 or claimed["stage"] != 1:
                        break
                    st.finish_job(claimed["id"], dict(claimed, worker_id="w0", status="completed"))
                # Explicitly finish any remaining w1_s1 in st if WIKI_STATIC wave 2 interleaved
                def _finish_w1(m):
                    for j in w1_s1:
                        if j["id"] not in m["jobs"]:
                            m.get("in_progress", {}).pop(j["id"], None)
                            m["jobs"][j["id"]] = dict(j, worker_id="w0", status="completed")
                st._op(_finish_w1)

            w1_off = [j for j in q24 if j["arm"] == "EXP_OFF" and j["wave"] == 1]
            w2_off = [j for j in q24 if j["arm"] == "EXP_OFF" and j["wave"] == 2]
            rep2 = [j for j in q24 if j["rep"] >= 2]
            self.assertTrue(w1_off and w2_off and rep2)

            m_leg = json.loads(s_legacy.manifest_path.read_text(encoding="utf-8"))
            self.assertFalse(s_legacy._job_wave_ready(w1_off[0], m_leg))

            # In Scheme C, Wave 1 EXP_OFF is unlocked AND prioritized ahead of Wave 2 Stage 1,
            # while Wave 2 EXP_OFF and Stage 2 rep2 stay gated.
            m_c = json.loads(s_c.manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(s_c._job_wave_ready(w1_off[0], m_c))
            self.assertFalse(s_c._job_wave_ready(w2_off[0], m_c))
            self.assertFalse(s_c._job_wave_ready(rep2[0], m_c))
            nxt = s_c.claim_next("w1", 2, "GPU-2")
            self.assertIsNotNone(nxt)
            self.assertEqual(nxt["arm"], "EXP_OFF")
            self.assertEqual(nxt["wave"], 1)

    def test_v26_kb100_1214_queue_lpt_wave_commit_and_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            kb_root = tdp / "KernelBench"
            for lvl, n in (("level1", 100), ("level2", 100), ("level3", 50)):
                ld = kb_root / "KernelBench" / lvl
                ld.mkdir(parents=True, exist_ok=True)
                for i in range(1, n + 1):
                    body = "self.c = nn.Conv2d(3, 8, 3)" if lvl == "level3" else "return x.sum(dim=-1)"
                    (ld / f"{i}_task.py").write_text(
                        f"import torch, torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self): super().__init__()\n  def forward(self, x): {body}\n",
                        encoding="utf-8",
                    )

            jobs = kb250.build_v26_kb100_jobs(kb_root, seed=20261213, max_waves=12, anchor_waves=5)
            by_arm: dict[str, int] = {}
            by_lvl_main: dict[str, int] = {}
            wave_by_task: dict[str, int] = {}
            for j in jobs:
                by_arm[j["arm"]] = by_arm.get(j["arm"], 0) + 1
                wave_by_task[j["task_id"]] = int(j["wave"])
                if j["arm"] == "WIKI_STATIC":
                    by_lvl_main[j["level"]] = by_lvl_main.get(j["level"], 0) + 1
            import kb250_integrity as _integ
            self.assertGreaterEqual(by_arm["WIKI_STATIC"], 80)
            self.assertEqual(by_arm["WIKI_STATIC"], by_arm["WIKI_PLUS_EVO"])
            self.assertEqual(by_arm["WIKI_PLUS_EVO_V25"], sum(1 for w in wave_by_task.values() if w <= 5))
            self.assertEqual(
                by_arm["EXP_OFF"],
                round(by_lvl_main["L1"] / 3) + round(by_lvl_main["L2"] / 3) + round(by_lvl_main["L3"] / 3),
            )
            self.assertTrue(set(wave_by_task).isdisjoint(set(kb250.CANONICAL_A30_24GB_V0_OOM_TASKS) | set(_integ.KB250_EXCLUDED_TASKS)))
            self.assertTrue(all(w <= 12 for w in wave_by_task.values()))
            # Anchor arm preserves V24 max_total=2 while Stage 1 main arms get v23_max_total=3 and audit_shield=1024
            j_main = next(j for j in jobs if j["arm"] == "WIKI_PLUS_EVO")
            j_anc = next(j for j in jobs if j["arm"] == "WIKI_PLUS_EVO_V25")
            self.assertEqual(j_main["v23_max_total"], 3)
            self.assertEqual(j_anc["v23_max_total"], 2)
            self.assertEqual(j_anc["audit_shield_mib"], 1024)

            out_dir = tdp / "out_v26"
            store = kb250.CampaignStore(
                out_dir, CLEAN_BANK_PATH, jobs, cost_fuse_usd=0.0,
                protocol="v26_kb100_1214", batch_prefix="kb100_test",
            )
            (store.policy_path).write_text(json.dumps({
                "schema": 1, "unlock_exp_off_per_wave": True, "prioritize_unlocked_exp_off": True,
            }), encoding="utf-8")
            m = store.init_manifest()
            self.assertEqual(m["protocol_version"], "v2.6_kb100_1214")

            # LPT ordering within Wave 1 MUST claim L3 first!
            c1 = store.claim_next("w1", 2, "GPU-2")
            self.assertIsNotNone(c1)
            self.assertEqual(c1["wave"], 1)
            self.assertEqual(c1["level"], "L3")
            m_ip = json.loads(store.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(m_ip["in_progress"][c1["id"]]["batch_name"], f"kb100_test_{c1['id']}")

            # Complete all Wave 1 Stage-1 jobs (including WIKI_STATIC, WIKI_PLUS_EVO, WIKI_PLUS_EVO_V25)
            w1_stage1 = [j for j in jobs if int(j["wave"]) == 1 and int(j["stage"]) == 1]
            # Write one valid pending card for a Wave 1 W+E job and one for Anchor
            w1_we = next(j for j in w1_stage1 if j["arm"] == "WIKI_PLUS_EVO")
            w1_anc = next(j for j in w1_stage1 if j["arm"] == "WIKI_PLUS_EVO_V25")
            hum_sha = store.human_sha256
            w1_evo_sha = hashlib.sha256(store.wave_evo_bank_path(1).read_bytes()).hexdigest()
            w1_anc_sha = hashlib.sha256(store.wave_anchor_bank_path(1).read_bytes()).hexdigest()
            test_card = {
                "id": "w1-vector-reduction-test",
                "title": "Vectorized reduction epilogue fusion for contiguous rows",
                "summary": "Process four contiguous elements per lane before warp shuffle reduction.",
                "role": "technique",
                "op_families": ["reduction"],
                "required_families": ["reduction"],
                "body": "Load float4 chunks per thread, accumulate registers in FP32, then reduce.",
                "v2_meta": {"hw_scope": "nvidia/ampere/a30", "source_tasks": [w1_we["task_id"]], "v26_compact": True},
            }
            for pdir, tid_src in ((store.wave_pending_dir(1), w1_we["task_id"]), (store.wave_anchor_pending_dir(1), w1_anc["task_id"])):
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"{tid_src}.json").write_text(json.dumps({"task_id": tid_src, "admitted": [test_card]}), encoding="utf-8")

            def _complete_w1(mm: dict) -> None:
                mm["in_progress"] = {}
                for j in w1_stage1:
                    extra_rec = {}
                    if j["id"] == w1_we["id"]:
                        extra_rec = {
                            "route_receipt": {"human_bank_sha256": hum_sha, "evo_bank_sha256": w1_evo_sha, "selected_from_evo": []},
                            "executed_evo_bank_sha256": w1_evo_sha,
                            "online_evolution": {"pending_out": str(store.wave_pending_dir(1) / f"{j['task_id']}.json")},
                        }
                    elif j["id"] == w1_anc["id"]:
                        extra_rec = {
                            "route_receipt": {"human_bank_sha256": hum_sha, "evo_bank_sha256": w1_anc_sha, "selected_from_evo": []},
                            "executed_evo_bank_sha256": w1_anc_sha,
                            "online_evolution": {"pending_out": str(store.wave_anchor_pending_dir(1) / f"{j['task_id']}.json")},
                        }
                    mm.setdefault("jobs", {})[j["id"]] = {
                        **j,
                        "status": "completed",
                        "infra_invalid": False,
                        "model_mismatch": False,
                        "protocol_version": "v2.6_kb100_1214",
                        "executed_wave": 1,
                        "fast_102": True,
                        "strict_correct": True,
                        "promotion_trajectory": {
                            "first_promotion_episode": 1,
                            "episode_breakdown": [{"episode": 1, "accepted": True, "episode_tokens": 500_000}],
                        },
                        "audit": {
                            "starmind_tokens": 500_000,
                            "unconfirmed_turns": 0,
                            "starmind_result": {"status": "completed", "promotions": 1, "usage_status": "confirmed"},
                            "universal_final_stripped": verified_audit(j["task_id"], 1.15),
                        },
                        **extra_rec,
                    }

            store._op(_complete_w1)
            # Claim next: must advance Wave 2 banks AND prioritize Wave 1 unlocked EXP_OFF (L3 first)!
            nxt = store.claim_next("w1", 2, "GPU-2")
            self.assertIsNotNone(nxt)
            self.assertEqual(nxt["arm"], "EXP_OFF")
            self.assertEqual(nxt["wave"], 1)
            w2_main = store.wave_evo_bank_path(2)
            w2_anc = store.wave_anchor_bank_path(2)
            self.assertTrue(w2_main.is_file() and w2_anc.is_file())
            self.assertEqual(json.loads(w2_main.read_text(encoding="utf-8"))["v2_schema"], "2.6")
            self.assertEqual(json.loads(w2_anc.read_text(encoding="utf-8"))["v2_schema"], "2.4")

    def test_v26_selected_only_compact_topology_and_quarantine(self) -> None:
        # 1. Topology separation regressions: L1_P98 (KLDivLoss -> softmax_reduction) vs min reduction,
        #    and 37_LSTMCn (recurrent_seq) vs pure gemm_dense without recurrent_seq!
        l1_p98_src = (
            "import torch, torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "  def forward(self, pred, target): return torch.nn.functional.kl_div(torch.log_softmax(pred, dim=-1), target, reduction='batchmean')\n"
        )
        tinfo_p98 = ev23.classify_task_ast("L1_P98", l1_p98_src)
        self.assertIn("softmax_reduction", tinfo_p98["compute_topologies"])
        self.assertNotIn("reduction", tinfo_p98["compute_topologies"])

        l3_p37_src = (
            "import torch, torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "  def __init__(self):\n"
            "    super().__init__()\n"
            "    self.lstm = nn.LSTM(64, 64, num_layers=2)\n"
            "  def forward(self, x): return self.lstm(x)\n"
        )
        tinfo_p37 = ev23.classify_task_ast("L3_P37", l3_p37_src)
        self.assertIn("recurrent_seq", tinfo_p37["compute_topologies"])

        conv2d_src = "import torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self): super().__init__(); self.c = nn.Conv2d(3, 16, 3)\n  def forward(self, x): return self.c(x)\n"
        tinfo_conv2d = ev23.classify_task_ast("L1_P59", conv2d_src)

        evo_cards = {
            "strided-min-reduction-vector-lanes": {
                "id": "strided-min-reduction-vector-lanes",
                "title": "Vectorize strided min-reduction across contiguous channels",
                "summary": "Coalesced vectorized min reduction along non-contiguous axis.",
                "role": "technique",
                "op_families": ["reduction"],
                "required_families": ["reduction"],
                "body": "Load strided slices across inner lanes and compute minimum accumulation cleanly.",
                "v2_meta": {
                    "arch_scope": "nvidia/ampere/a30", "hw_scope": "nvidia/ampere/a30", "verified_speedup": 1.18,
                    "source_tasks": ["L1_P52"], "op_families": ["reduction"], "required_families": ["reduction"], "v26_compact": True,
                },
            },
            "gemm-dense-only-card": {
                "id": "gemm-dense-only-card",
                "title": "Dense Linear epilogue bias fusion in SRAM",
                "summary": "Keep GEMM accumulator in registers and fuse bias add before store.",
                "role": "technique",
                "op_families": ["gemm_epilogue", "matmul_fusion"],
                "required_families": ["matmul_fusion"],
                "body": "Accumulate linear matmul output in FP32 and add bias once.",
                "v2_meta": {
                    "arch_scope": "nvidia/ampere/a30", "hw_scope": "nvidia/ampere/a30", "verified_speedup": 1.18,
                    "source_tasks": ["L2_P12"], "op_families": ["gemm_epilogue", "matmul_fusion"], "required_families": ["matmul_fusion"], "v26_compact": True,
                },
            },
            "conv3d-channel-tile": {
                "id": "conv3d-channel-tile",
                "title": "3D convolution volumetric spatial im2col tiling",
                "summary": "Tile Conv3d depth-height-width windows into implicit GEMM.",
                "role": "technique",
                "op_families": ["conv_fusion"],
                "required_families": ["conv_fusion"],
                "body": "Compute 3D kernel coordinates (kd, kh, kw) inside register blocking.",
                "v2_meta": {
                    "arch_scope": "nvidia/ampere/a30", "hw_scope": "nvidia/ampere/a30", "verified_speedup": 1.18,
                    "source_tasks": ["L1_P57"], "op_families": ["conv_fusion"], "required_families": ["conv_fusion"], "v26_compact": True,
                },
            },
            "good-conv2d-card": {
                "id": "good-conv2d-card",
                "title": "Implicit GEMM 2D convolution tiling in SRAM",
                "summary": "Fuse 2D spatial bounds with implicit GEMM accumulator tiling.",
                "role": "technique",
                "op_families": ["conv_fusion"],
                "required_families": ["conv_fusion"],
                "body": "Map 2D Conv2d spatial indices cleanly with vectorized input channel loads.",
                "v2_meta": {
                    "arch_scope": "nvidia/ampere/a30", "hw_scope": "nvidia/ampere/a30", "verified_speedup": 1.18,
                    "source_tasks": ["L1_P58"], "op_families": ["conv_fusion"], "required_families": ["conv_fusion"], "v26_compact": True,
                },
            },
        }
        static_bank = json.loads(CLEAN_BANK_PATH.read_text(encoding="utf-8"))
        sel_p98, meta_p98 = ev23.select_v26_additive_cards(static_bank["cards"], evo_cards, tinfo_p98, "nvidia/ampere/a30", loto=True)
        self.assertIsNone(meta_p98["evo_selected_id"])
        self.assertNotIn("strided-min-reduction-vector-lanes", sel_p98)
        sel_p37, meta_p37 = ev23.select_v26_additive_cards(static_bank["cards"], evo_cards, tinfo_p37, "nvidia/ampere/a30", loto=True)
        self.assertIsNone(meta_p37["evo_selected_id"])
        self.assertNotIn("gemm-dense-only-card", sel_p37)
        sel_c2d, meta_c2d = ev23.select_v26_additive_cards(static_bank["cards"], evo_cards, tinfo_conv2d, "nvidia/ampere/a30", loto=True)
        self.assertEqual(meta_c2d["evo_selected_id"], "good-conv2d-card")
        self.assertIn("good-conv2d-card", sel_c2d)
        self.assertNotIn("conv3d-channel-tile", sel_c2d)

        # 2. Selected-Only physical snapshot + <=650 char compact rendering + anchor v26_mode=False override
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            evo_path = tdp / "evo_bank.json"
            evo_path.write_text(json.dumps({
                "schema": 1, "v2_schema": "2.6", "round": 1, "cards": evo_cards,
            }), encoding="utf-8")
            routed_dir = tdp / "routed"
            r_v26 = ev23.prepare_v23_arm_run(
                arm="WIKI_PLUS_EVO",
                task_id="L1_P59",
                run_id="r_v26",
                ref_source=conv2d_src,
                hw_scope="nvidia/ampere/a30",
                human_bank_path=CLEAN_BANK_PATH,
                self_evo_bank_path=evo_path,
                loto=True,
                max_total_cards=3,
                out_dir=routed_dir,
                v26_mode=True,
            )
            snap = json.loads(Path(r_v26["snapshot_path"]).read_text(encoding="utf-8"))
            self.assertEqual(r_v26["receipt"]["selected_from_evo"], ["good-conv2d-card"])
            self.assertIn("good-conv2d-card", snap["cards"])
            self.assertNotIn("conv3d-channel-tile", snap["cards"])
            self.assertNotIn("gemm-dense-only-card", snap["cards"])
            self.assertEqual(snap["cards"]["good-conv2d-card"]["id"], "good-conv2d-card")
            rendered_len = len(snap["cards"]["good-conv2d-card"]["title"]) + len(snap["cards"]["good-conv2d-card"]["summary"]) + len(snap["cards"]["good-conv2d-card"]["body"])
            self.assertLessEqual(rendered_len, ev23.V26_MAX_RENDERED_TOTAL_CHARS)

            r_anc = ev23.prepare_v23_arm_run(
                arm="WIKI_PLUS_EVO_V25",
                task_id="L1_P59",
                run_id="r_anc",
                ref_source=conv2d_src,
                hw_scope="nvidia/ampere/a30",
                human_bank_path=CLEAN_BANK_PATH,
                self_evo_bank_path=evo_path,
                loto=True,
                max_total_cards=2,
                out_dir=routed_dir,
                v26_mode=True,
            )
            self.assertFalse(r_anc["receipt"]["v26"])

            # 3. Minimum 1.03x admission gate in v26_mode
            _, adm_low = ev23.validate_and_admit_v24_cards(
                [evo_cards["good-conv2d-card"]], static_bank, {"cards": {}}, tinfo_conv2d,
                verified_audit("L1_P59", 1.025), v26_mode=True,
            )
            self.assertEqual(adm_low["admitted"], [])

        # 4. Beta-LCB CB-1 / CB-2 quarantine freezes offending card out of subsequent selection
        q_cards = {"good-conv2d-card": dict(evo_cards["good-conv2d-card"], v2_meta=dict(evo_cards["good-conv2d-card"]["v2_meta"]))}
        bad_waves = [
            {"task_id": f"T{i}", "selected_from_evo": ["good-conv2d-card"], "evo_fast_102": False, "static_fast_102": True, "evo_ep1_zero_promo": True}
            for i in range(6)
        ]
        quarantined = ev23.update_v26_card_quarantine(q_cards, bad_waves)
        self.assertEqual([x["card_id"] for x in quarantined], ["good-conv2d-card"])
        self.assertTrue((q_cards["good-conv2d-card"].get("v2_meta") or {}).get("quarantined"))
        _, meta_after_q = ev23.select_v26_additive_cards(static_bank["cards"], q_cards, tinfo_conv2d, "nvidia/ampere/a30", loto=True)
        self.assertIsNone(meta_after_q["evo_selected_id"])

    def test_v26_head_fallback_drain_bridge_health_and_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tdir = tdp / "L1_P1"
            ws = tdir / "workspace"
            ws.mkdir(parents=True)
            (ws / "kernel.py").write_text("def k(): return 1\n", encoding="utf-8")
            (tdir / "result.json").write_text(json.dumps({"promotions": 0}), encoding="utf-8")
            out_py = tdp / "promoted.py"
            self.assertIsNotNone(kb250.extract_promoted_kernel(tdir, out_py, allow_head_fallback=True))
            self.assertIsNone(kb250.extract_promoted_kernel(tdir, out_py, allow_head_fallback=False))

            # Drain marker check does NOT unlink .drain / .drain_campaign
            out_dir = tdp / "camp"
            out_dir.mkdir(parents=True)
            drain_f = out_dir / ".drain_campaign"
            drain_f.write_text("stop\n", encoding="utf-8")
            dummy_jobs = [{
                "id": "L1_P1__WIKI_STATIC", "protocol": "v26_kb100_1214", "stage": 1, "wave": 1,
                "rep": 1, "arm": "WIKI_STATIC", "task_id": "L1_P1",
            }]
            st = kb250.CampaignStore(out_dir, CLEAN_BANK_PATH, dummy_jobs, 0.0, protocol="v26_kb100_1214")
            from http.server import BaseHTTPRequestHandler, HTTPServer
            import threading

            class HealthHandler(BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps({"status": "ready", "failover_tiers": [{"name": "opencode_go", "healthy": True}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def log_message(self, *args):
                    pass

            srv = HTTPServer(("127.0.0.1", 0), HealthHandler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                old_url = kb250.BRIDGE_URL
                kb250.BRIDGE_URL = f"http://127.0.0.1:{srv.server_address[1]}"
                ok_h, _ = kb250.check_bridge_healthy()
                self.assertTrue(ok_h)
                ok_w, msg_w = kb250.wait_until_bridge_healthy(st, "w1", max_hold_s=5.0, poll_s=0.1)
                self.assertTrue(ok_w, msg_w)
                self.assertTrue(drain_f.is_file())
            finally:
                kb250.BRIDGE_URL = old_url
                srv.shutdown()
                srv.server_close()

        # Clock health: 0x04 SwPowerCap at A30 boost clock (>=1000 MHz) is healthy; 0x08/0x20/0x40/0x80 still fail
        ok_boost, _ = kb250.is_audit_clock_healthy({
            "available": True, "sm_mhz": 1425, "mem_mhz": 1215,
            "pstate": "P0", "throttle_mask_hex": "0x0000000000000004", "hw_throttled": True,
        })
        self.assertTrue(ok_boost)
        ok_thermal, _ = kb250.is_audit_clock_healthy({
            "available": True, "sm_mhz": 1425, "mem_mhz": 1215,
            "pstate": "P0", "throttle_mask_hex": "0x0000000000000040", "hw_throttled": True,
        })
        self.assertFalse(ok_thermal)

        # integrity publication_ok v2.6 gates: OpenCode alias OK, 1017 model_mismatch blocked, >1 unconfirmed blocked
        import kb250_integrity as integrity
        base_job = {"id": "L1_P1__WIKI_PLUS_EVO", "task_id": "L1_P1", "stage": 1, "rep": 1, "arm": "WIKI_PLUS_EVO", "wave": 1}
        base_rec = {
            **base_job,
            "protocol_version": "v2.6_kb100_1214",
            "status": "completed",
            "infra_invalid": False,
            "fast_102": True,
            "executed_wave": 1,
            "executed_evo_bank_sha256": "abc",
            "model_mismatch": False,
            "route_receipt": {"evo_bank_sha256": "abc"},
            "audit": {
                "starmind_tokens": 1000,
                "unconfirmed_turns": 1,
                "starmind_result": {"usage_status": "confirmed"},
                "universal_final_stripped": verified_audit("L1_P1", 1.1),
            },
        }
        self.assertTrue(integrity.publication_ok(base_job, base_rec))
        self.assertFalse(integrity.publication_ok(base_job, {**base_rec, "model_mismatch": True}))
        bad_unconf = json.loads(json.dumps(base_rec))
        bad_unconf["audit"]["unconfirmed_turns"] = 2
        self.assertFalse(integrity.publication_ok(base_job, bad_unconf))
        self.assertIn("deepseek-v4.1-flash", kb250.ALLOWED_V26_REPORTED_MODELS)
        self.assertIn("deepseek-v4.1-flash-1214", kb250.ALLOWED_V26_REPORTED_MODELS)
        self.assertNotIn("deepseek-v4.1-flash-1017", kb250.ALLOWED_V26_REPORTED_MODELS)

    def test_opencode_go_bridge_1214_routing_cap_and_response_model(self) -> None:
        bridge_py = REPO_ROOT / "scripts/opencode_go_bridge.py"
        if not bridge_py.is_file():
            bridge_py = REPO_ROOT.parent / "scripts/opencode_go_bridge.py"
        if not bridge_py.is_file():
            self.skipTest("opencode_go_bridge.py not present in workspace")

        from http.server import BaseHTTPRequestHandler, HTTPServer
        import socket
        import subprocess
        import threading
        import urllib.request

        seen_oc: list[dict] = []
        seen_ok: list[dict] = []

        class FakeOpenCode(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_oc.append(body)
                resp = json.dumps({
                    "id": "oc1",
                    "object": "chat.completion",
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 10,
                        "total_tokens": 1010,
                        "opencode": {"cost": 0.05, "allowance": 0.03},
                    },
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            def log_message(self, *args):
                pass

        class FakeOpenKodo(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_ok.append(body)
                chunks = (
                    b'data: {"id":"ok1","object":"chat.completion.chunk","model":"deepseek-v4.1-flash-1214","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
                    b'data: {"id":"ok1","object":"chat.completion.chunk","model":"deepseek-v4.1-flash-1214","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}\n\n'
                    b'data: [DONE]\n\n'
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(chunks)))
                self.end_headers()
                self.wfile.write(chunks)
            def log_message(self, *args):
                pass

        srv_oc = HTTPServer(("127.0.0.1", 0), FakeOpenCode)
        srv_ok = HTTPServer(("127.0.0.1", 0), FakeOpenKodo)
        threading.Thread(target=srv_oc.serve_forever, daemon=True).start()
        threading.Thread(target=srv_ok.serve_forever, daemon=True).start()

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            bridge_port = s.getsockname()[1]

        proc = None
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                oc_key = tdp / "oc.key"
                ok_key = tdp / "ok.key"
                log_f = tdp / "bridge.jsonl"
                oc_key.write_text("oc-secret\n", encoding="utf-8")
                ok_key.write_text("ok-secret\n", encoding="utf-8")
                proc = subprocess.Popen(
                    [
                        sys.executable, str(bridge_py),
                        "--host", "127.0.0.1",
                        "--port", str(bridge_port),
                        "--disable-local-3425",
                        "--prefer-opencode-go",
                        "--opencode-go-cap-usd", "0.01",
                        "--openkodo-ds-model", "deepseek-v4.1-flash-1214",
                        "--opencode-upstream", f"http://127.0.0.1:{srv_oc.server_address[1]}",
                        "--openkodo-upstream", f"http://127.0.0.1:{srv_ok.server_address[1]}",
                        "--opencode-key-file", str(oc_key),
                        "--openkodo-key-file", str(ok_key),
                        "--log-file", str(log_f),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                )
                import time
                base = f"http://127.0.0.1:{bridge_port}"
                for _ in range(50):
                    try:
                        with urllib.request.urlopen(f"{base}/health", timeout=1.0) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.1)

                # Request 1 (JSON): hits opencode_go and crosses $0.01 cap
                req1 = urllib.request.Request(
                    f"{base}/chat/completions",
                    data=json.dumps({"model": "deepseek-v4.1-flash-1214", "messages": [{"role": "user", "content": "hi"}], "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req1, timeout=5.0) as r1:
                    self.assertEqual(r1.headers.get("X-Starmind-Tier"), "opencode_go")
                    self.assertEqual(json.loads(r1.read().decode("utf-8"))["model"], "deepseek-v4.1-flash")

                # Request 2 (SSE): opencode_go is capped, must fail over cleanly to openkodo w/ 1214 model!
                req2 = urllib.request.Request(
                    f"{base}/chat/completions",
                    data=json.dumps({"model": "deepseek-v4.1-flash-1214", "messages": [{"role": "user", "content": "hi2"}], "stream": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=5.0) as r2:
                    self.assertEqual(r2.headers.get("X-Starmind-Tier"), "openkodo")
                    _ = r2.read()

                with urllib.request.urlopen(f"{base}/health", timeout=2.0) as rh:
                    hobj = json.loads(rh.read().decode("utf-8"))
                self.assertEqual(hobj["opencode_go_cap_usd"], 0.01)
                self.assertGreaterEqual(hobj["opencode_go_spent_usd"], 0.03)
                self.assertEqual(len(seen_oc), 1)
                self.assertEqual(seen_oc[0]["model"], "deepseek-v4.1-flash")
                self.assertEqual(len(seen_ok), 1)
                self.assertEqual(seen_ok[0]["model"], "deepseek-v4.1-flash-1214")
                logs = [json.loads(ln) for ln in log_f.read_text(encoding="utf-8").splitlines() if '"request_finished"' in ln]
                self.assertEqual([row["response_model"] for row in logs], ["deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"])
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            srv_oc.shutdown()
            srv_oc.server_close()
            srv_ok.shutdown()
            srv_ok.server_close()


    def test_v26_cross_level_triu_guard_untruncated_cards_and_plan_extension(self) -> None:
        # 1. Realistic 467-char body + parametric rule survives admission & HW rendering intact (no mid-word slice)
        full_cand = {
            "id": "fused-conv-relu-maxpool-phase-tile",
            "title": "Fuse Conv2d+bias+ReLU+MaxPool via pooled-position phase tiling",
            "summary": "Tile pooled output positions and evaluate all 2x2 conv phases in registers, then max-reduce and store only pooled features, eliminating intermediate conv tensor traffic.",
            "role": "technique",
            "op_families": ["conv_fusion", "pooling"],
            "required_families": ["conv_fusion", "pooling"],
            "preconditions": ["Small C_out fits in registers.", "Conv output aligns to 2x2 max-pool window."],
            "stop_conditions": ["C_out too large for registers.", "Pool window misaligned."],
            "parametric_rule": "For pooled tile P, compute M=4P phase rows; choose P so 4P accumulators fit regs/SMEM; launch cdiv(B*Hp*Wp,P) CTAs; keep weights L2-resident and store only pooled outputs.",
            "body": "Flatten batch and pooled spatial positions; each lane evaluates one 2x2 pool phase (4 phases/position). Accumulate Conv2d over static KxK loops in registers, max-reduce phases, add bias, apply ReLU, store only pooled tensor. This collapses Conv2d+ReLU+MaxPool into one HBM pass.",
        }
        static_bank = json.loads(CLEAN_BANK_PATH.read_text(encoding="utf-8"))
        l3_p4_src = (
            "import torch, torch.nn as nn\nclass Model(nn.Module):\n"
            "  def __init__(self): super().__init__(); self.c = nn.Conv2d(3,8,3); self.p = nn.MaxPool2d(2)\n"
            "  def forward(self, x): return self.p(torch.relu(self.c(x)))\n"
        )
        tinfo_l3 = ev23.classify_task_ast("L3_P4", l3_p4_src)
        bank_next, adm = ev23.validate_and_admit_v24_cards(
            [full_cand], static_bank, {"cards": {}}, tinfo_l3, verified_audit("L3_P4", 7.202), v26_mode=True,
        )
        self.assertEqual(adm["admitted"], ["fused-conv-relu-maxpool-phase-tile"])
        card_saved = bank_next["cards"]["fused-conv-relu-maxpool-phase-tile"]
        self.assertTrue(card_saved["summary"].endswith("conv tensor traffic."))
        self.assertIn("store only pooled outputs.", card_saved["body"])
        rendered = ev23.render_card_for_hw_v23(card_saved, "nvidia/ampere/a30", compact=True)
        self.assertIn("store only pooled outputs.", rendered["body"])

        # 2. Cross-level L3 -> L2 transfer succeeds on matching Conv2d+MaxPool2d, while triu_matrix stays isolated from dense GEMM
        tinfo_l2_convpool = ev23.classify_task_ast("L2_P82", l3_p4_src)
        sel_l2, meta_l2 = ev23.select_v26_additive_cards(
            static_bank["cards"], bank_next["cards"], tinfo_l2_convpool, "nvidia/ampere/a30", loto=True,
        )
        self.assertEqual(meta_l2["evo_selected_id"], "fused-conv-relu-maxpool-phase-tile")
        self.assertIn("fused-conv-relu-maxpool-phase-tile", sel_l2)

        triu_src = "import torch, torch.nn as nn\nclass Model(nn.Module):\n  def forward(self, a, b): return torch.triu(torch.matmul(a, b))\n"
        dense_src = "import torch, torch.nn as nn\nclass Model(nn.Module):\n  def __init__(self): super().__init__(); self.fc = nn.Linear(64,64)\n  def forward(self, x): return torch.relu(self.fc(x))\n"
        tinfo_triu = ev23.classify_task_ast("L1_P14", triu_src)
        tinfo_dense = ev23.classify_task_ast("L2_P22", dense_src)
        self.assertIn("triu_matrix", tinfo_triu["subtypes"])
        self.assertNotIn("triu_matrix", tinfo_dense["subtypes"])
        tri_bank = {
            "triu-gemm-card": {
                "id": "triu-gemm-card", "title": "Upper-triangular triu packed GEMM",
                "summary": "Skip lower-triangle tiles in triu(matmul(A, B)).",
                "body": "Only compute blocks with m_block <= n_block for triu upper triangular output.",
                "v2_meta": {
                    "arch_scope": "nvidia/ampere/a30", "verified_speedup": 1.8, "source_tasks": ["L1_P14"],
                    "op_families": ["matmul_fusion", "gemm_epilogue"], "required_families": ["matmul_fusion"],
                    "level_scope": ["L1"], "v26_compact": True,
                },
            }
        }
        _, meta_dense = ev23.select_v26_additive_cards(static_bank["cards"], tri_bank, tinfo_dense, "nvidia/ampere/a30", loto=True)
        self.assertIsNone(meta_dense["evo_selected_id"])
        self.assertIn("hard2_subtype_mismatch", meta_dense["evo_rejected_reasons"]["triu-gemm-card"])

        # 3. Prefix-preserving wave extension (12 -> 20) & CampaignStore allow_plan_extension=True
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            kb_root = tdp / "KernelBench"
            for lvl, n in (("level1", 100), ("level2", 100), ("level3", 50)):
                ld = kb_root / "KernelBench" / lvl
                ld.mkdir(parents=True, exist_ok=True)
                for i in range(1, n + 1):
                    (ld / f"{i}_task.py").write_text(dense_src, encoding="utf-8")
            j12 = kb250.build_v26_kb100_jobs(kb_root, seed=20261213, max_waves=12, anchor_waves=5)
            j20 = kb250.build_v26_kb100_jobs(kb_root, seed=20261213, max_waves=20, anchor_waves=5)
            j12_map = {j["id"]: j for j in j12}
            j20_map = {j["id"]: j for j in j20}
            self.assertGreater(len(j20), len(j12))
            self.assertTrue(set(j12_map).issubset(set(j20_map)))
            for jid, j in j12_map.items():
                self.assertEqual(j, j20_map[jid])

            out_dir = tdp / "camp_ext"
            s12 = kb250.CampaignStore(out_dir, CLEAN_BANK_PATH, j12, cost_fuse_usd=0.0, protocol="v26_kb100_1214")
            m12 = s12.init_manifest()
            s12._op(lambda m: m["jobs"].__setitem__(j12[0]["id"], {**j12[0], "status": "completed"}))
            with self.assertRaises(RuntimeError):
                kb250.CampaignStore(out_dir, CLEAN_BANK_PATH, j20, cost_fuse_usd=0.0, protocol="v26_kb100_1214").init_manifest()
            s20 = kb250.CampaignStore(
                out_dir, CLEAN_BANK_PATH, j20, cost_fuse_usd=0.0, protocol="v26_kb100_1214", allow_plan_extension=True,
            )
            m20 = s20.init_manifest()
            self.assertEqual(m20["total_planned_jobs"], len(j20))
            self.assertEqual(m20["plan_sha256"], s20.plan_sha256)
            self.assertEqual(m20["plan_extensions"][0]["old_total_planned_jobs"], len(j12))


if __name__ == "__main__":
    unittest.main(verbosity=2)
