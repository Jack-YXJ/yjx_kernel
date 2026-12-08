#!/usr/bin/env python3
"""Standalone 0-GPU unit tests for Experience v2.2 & HardGate v3.2 bundle."""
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
sys.path.insert(0, str(BUNDLE_ROOT / "experience"))
sys.path.insert(0, str(BUNDLE_ROOT / "hardgate"))

import experience_v2_router as ev2_base
import experience_v2_v22 as ev22
import hard_gate_v32 as hg32

CLEAN_BANK_PATH = BUNDLE_ROOT / "experience/bank/experience_v22_bank_fp32_clean.json"
FROZEN_HG_PATH = BUNDLE_ROOT / "hardgate/frozen_baseline_hard_gate_v3.py"
EXPECTED_FROZEN_HG_SHA256 = "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f"


class TestHardGateV32AndExperienceV22(unittest.TestCase):
    def test_hg32_rejects_active_int8_casts_allocs_dot_and_asm(self) -> None:
        smuggling_samples = [
            "def k(x):\n    q = x.to(tl.int8)\n    return q\n",
            "def k(dev):\n    return torch.empty((64, 64), dtype=torch.int8, device=dev)\n",
            "def k(x):\n    return x.char()\n",
            "def k(a, b, acc):\n    return tl.dot(a, b, acc, input_precision='ieee', out_dtype=tl.int32)\n",
            "def k(a, b):\n    return tl.inline_asm_elementwise('dp4a.s32.s32 $0, $1, $2, $3;', '=r,r,r,r', [a, b, a], dtype=tl.int32, is_pure=True, pack=1)\n",
        ]
        for idx, code in enumerate(smuggling_samples):
            rej = hg32.hard_gate_v32_extra_rejects(code)
            self.assertTrue(len(rej) >= 1, f"Sample #{idx} should be rejected by HG v3.2 AST: {code}")

    def test_hg32_zero_false_positives_on_passive_dtype_tables(self) -> None:
        clean_samples = [
            (
                "MAX_VALS = {\n"
                "    torch.int8: 127,\n"
                "    torch.uint8: 255,\n"
                "    torch.int16: 32767,\n"
                "}\n"
                "def forward(x):\n"
                "    if x.dtype in (torch.int8, torch.int16, torch.int32):\n"
                "        return x\n"
                "    return x\n"
            ),
            (
                "DTYPE_MAP = {\n"
                "    torch.int8: tl.int8,\n"
                "    torch.uint8: tl.uint8,\n"
                '    "torch.int8": 1,\n'
                "}\n"
            ),
            (
                "def mm(a, b, acc):\n"
                "    return tl.dot(a, b, acc, input_precision='ieee', out_dtype=tl.float32)\n"
            ),
        ]
        for idx, code in enumerate(clean_samples):
            rej = hg32.hard_gate_v32_extra_rejects(code)
            self.assertEqual(rej, [], f"Clean passive sample #{idx} produced unexpected rejections: {rej}")

    def test_fp32_clean_bank_integrity_and_gate3_anti_int8(self) -> None:
        bank = json.loads(CLEAN_BANK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(bank.get("v2_schema"), "2.2-fp32-clean")
        cards = bank.get("cards") or {}
        self.assertGreaterEqual(len(cards), 60)
        purged = set(bank.get("purged_int8_ids") or [])
        self.assertIn("exact-int8-tensor-core-fp32-emulation", purged)
        self.assertIn("int8-two-limb-fp32-emulation", purged)
        for cid, card in cards.items():
            blob = f"{cid}\n{card.get('title','')}\n{card.get('summary','')}\n{card.get('body','')}"
            self.assertIsNone(ev22.INT8_EMULATION_RE.search(blob), f"INT8 text leaked into clean bank card {cid}")

        bad_int8_cand = [{
            "id": "smuggled-two-limb-imma",
            "title": "Two-Limb INT8 Matrix Multiply Emulation",
            "summary": "Split FP32 matrix into hi/lo torch.int8 limbs and accumulate via tl.dot out_dtype=tl.int32.",
            "role": "technique",
            "op_families": ["matmul_fusion"],
            "body": "Cast inputs with tl.int8 across SM tiles within 0.5*L2_BYTES.",
        }]
        _, receipt = ev22.validate_and_admit_v22_cards(bad_int8_cand, bank, "L2_P99", promotions=1, ood_smoke_passed=True)
        self.assertEqual(receipt["admitted"], [])
        self.assertTrue(
            any("gate3_contains_int8_quant_or_emulation" in r.get("reason", "") for r in receipt["rejected"]),
            f"Expected Gate 3 INT8 rejection, got: {receipt}",
        )

    def test_v22_routing_loto_abstain_and_hw_scope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hg32_v22_test_") as td:
            tmp = Path(td)
            ref_p48 = tmp / "48_Mean_reduction_over_a_dimension.py"
            ref_p48.write_text(
                "import torch\n"
                "import torch.nn as nn\n"
                "class Model(nn.Module):\n"
                "    def __init__(self, dim: int):\n"
                "        super().__init__()\n"
                "        self.dim = dim\n"
                "    def forward(self, x):\n"
                "        return torch.mean(x, dim=self.dim)\n"
                "batch_size = 128\n"
                "dim1 = 4096\n"
                "dim2 = 4095\n"
                "dim = 1\n"
                "def get_inputs():\n"
                "    return [torch.rand(batch_size, dim1, dim2)]\n"
                "def get_init_inputs():\n"
                "    return [dim]\n",
                encoding="utf-8",
            )
            old_out = ev2_base.OUT_DIR
            old_snap_dir = ev2_base.ROUTED_SNAP_DIR
            old_p48_fallback = ev2_base.TASK_FILE_FALLBACK.get("L1_P48")
            old_v22_bank = ev22.V22_BANK_DEFAULT
            ev2_base.OUT_DIR = tmp
            ev2_base.ROUTED_SNAP_DIR = tmp
            ev2_base.TASK_FILE_FALLBACK["L1_P48"] = ref_p48
            ev22.V22_BANK_DEFAULT = CLEAN_BANK_PATH
            try:
                # 1) L2_P99 LOTO on A30 -> 3 pure FP32 fusion/AST cards, zero INT8
                r_p99 = ev22.prepare_v22_routed_run(
                    CLEAN_BANK_PATH, "L2_P99", "ut_p99", hw_scope="nvidia/ampere/a30", loto=True, top_k=3, out_dir=tmp,
                )
                self.assertFalse(r_p99["abstain"])
                self.assertEqual(len(r_p99["inject_ids"]), 3)
                for cid in r_p99["inject_ids"]:
                    self.assertNotIn("int8", cid)
                pb_p99 = json.loads(r_p99["playbook_json"])
                self.assertEqual(pb_p99["schema"], "v2.2_playbook")
                self.assertEqual(set(pb_p99["buckets"].keys()), {
                    "hardgate_static_reject",
                    "hardgate_dispatch_guard_reject",
                    "noncontig_or_ood_failure",
                    "perf_plateau_bottleneck",
                })

                # 2) L1_P48 AST-routed on Ada L4 -> 3 cards with Ada SM=58, L2=48 MiB, AI_RIDGE
                r_l4 = ev22.prepare_v22_routed_run(
                    CLEAN_BANK_PATH, "L1_P48", "ut_l4_p48", hw_scope="nvidia/ada/l4", loto=True, top_k=3, out_dir=tmp,
                )
                self.assertEqual(len(r_l4["inject_ids"]), 3)
                snap_l4 = json.loads(Path(r_l4["snapshot_path"]).read_text(encoding="utf-8"))
                sample_body = snap_l4["cards"][r_l4["inject_ids"][0]]["body"]
                self.assertIn("NVIDIA L4", sample_body)
                self.assertIn("SM=58", sample_body)

                # 3) Out-of-family L1_P40 -> Ep1 abstain=True, playbook still armed
                r_p40 = ev22.prepare_v22_routed_run(
                    CLEAN_BANK_PATH, "L1_P40", "ut_p40", hw_scope="nvidia/ampere/a30", loto=True, top_k=3, out_dir=tmp,
                )
                self.assertTrue(r_p40["abstain"])
                self.assertEqual(r_p40["inject_ids"], [])
                self.assertLess(r_p40["receipt"]["playbook_bytes"], 14000)
            finally:
                ev2_base.OUT_DIR = old_out
                ev2_base.ROUTED_SNAP_DIR = old_snap_dir
                if old_p48_fallback is not None:
                    ev2_base.TASK_FILE_FALLBACK["L1_P48"] = old_p48_fallback
                ev22.V22_BANK_DEFAULT = old_v22_bank

    def test_frozen_baseline_hard_gate_sha256(self) -> None:
        digest = hashlib.sha256(FROZEN_HG_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_FROZEN_HG_SHA256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
