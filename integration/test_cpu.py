"""Offline protocol tests with synthetic fixtures, never experimental results."""
import json
from pathlib import Path
import tempfile
import unittest

from .adapters import CONTRACT_TEXT, pi_command, pi_configuration
from .budget_proxy import AccountingError, Ledger, receipt_from_wire
from .common import MODEL, agent_environment, write_json
from .evaluation import adapt_result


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

    def test_unknown_usage_blocks_retry_and_resume(self):
        ledger = Ledger(self.root / "budget.json", 100)
        identifier = ledger.begin(b"synthetic request")
        ledger.finish(identifier, failure="synthetic_disconnect")
        with self.assertRaises(AccountingError):
            ledger.begin(b"must not dispatch")
        with self.assertRaises(AccountingError):
            Ledger(self.root / "budget.json", 100)
        self.assertTrue(ledger.read()["unknown"])
        self.assertEqual(ledger.read()["total"], 0)  # missing remains unknown, never a free success

    def test_actual_usage_and_overshoot_are_retained(self):
        ledger = Ledger(self.root / "budget.json", 20)
        identifier = ledger.begin(b"synthetic request")
        receipt = receipt_from_wire(json.dumps(self.receipt()).encode(), "application/json")
        state = ledger.finish(identifier, receipt)
        self.assertEqual((state["total"], state["overshoot"]), (30, 10))
        with self.assertRaises(AccountingError):
            ledger.begin(b"must not dispatch")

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

    def test_provider_config_and_credential_boundary(self):
        models, settings = pi_configuration("http://127.0.0.1:12345/v1")
        public = json.dumps([models, settings, pi_command(["--thinking", "max", "synthetic prompt"])])
        self.assertNotIn("deepseek", public)
        self.assertNotIn("YJX_BRIDGE_KEY", public)
        self.assertIn("$YJX_PROXY_TOKEN", public)
        self.assertFalse(settings["retry"]["enabled"])
        env = agent_environment({"YJX_BRIDGE_KEY": "SYNTHETIC_ONLY", "OPENAI_API_KEY": "SYNTHETIC_ONLY",
                                 "YJX_PROXY_TOKEN": "TEMPORARY_SYNTHETIC", "PATH": "/usr/bin"})
        self.assertNotIn("SYNTHETIC_ONLY", json.dumps(env))
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertNotIn("C0", CONTRACT_TEXT)
        self.assertNotIn("C2", CONTRACT_TEXT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
