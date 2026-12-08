"""Offline integration protocol tests. Loopback HTTP only; no model or GPU."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from harness.contract import EvidenceError, load_contract
from harness.static_check import scan, require_clear
from .budget_proxy import AccountingError, BudgetProxy, Ledger, MAX_UNRESOLVED_USAGE
from .common import MODEL, ROOT, digest, read_json, write_json
from .profiling import prepare as prepare_profile
from .static_review import StaticGateRejected, bind_reviewer, check_source


# `to(tl.int64)` is now a recognised index widening, so it no longer reaches the
# reviewer. Use a genuine precision cast, which still requires a model decision.
SOURCE = b"import triton.language as tl\ndef narrow(x):\n    return x.half()\n"
REFERENCE = "def reference(x):\n    return x\n"


class FixtureProxy(BudgetProxy):
    """Serve synthetic ChatCompletion receipts inside the real proxy handler."""

    def __init__(self, ledger, *, decision="approve", missing_usage=False, partial=False):
        self.requests = []
        self.decision = decision
        self.missing_usage = missing_usage
        self.partial = partial
        super().__init__(ledger, "SYNTHETIC_UPSTREAM_NO_AUTHORITY")

    def forward(self, body):
        request = json.loads(body)
        self.requests.append(request)
        evidence = json.loads(request["messages"][1]["content"])["untrusted_evidence"]
        keys = [f"{f['line']}:{f['code']}" for f in evidence["findings"]]
        if self.partial:
            keys = keys[:-1]
        decision = {"decision": self.decision, "findings": [
            {"finding": key, "decision": self.decision,
             "rationale": "SYNTHETIC fixture: index conversion matches supplied domain."} for key in keys]}
        response = {"id": "synthetic-review-" + str(len(self.requests)), "model": MODEL,
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": "synthetic-tool", "type": "function", "function": {
                    "name": "static_review", "arguments": json.dumps(decision)}}]}}]}
        if self.missing_usage:
            del response["usage"]
        return json.dumps(response).encode(), "application/json"


class ReviewIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="offline-review-", dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = {"task_id": "L1_P47", "harness_config": str(ROOT / "harness/contract.json"),
                       "metadata": {"condition": "C0", "run_id": "transport-only-label"}}
        self.problem = {"source": REFERENCE, "reference_sha256": digest(REFERENCE.encode())}

    def directory(self, name):
        path = self.root / name
        path.mkdir()
        return path

    def test_review_real_proxy_receipt_then_task_cache_no_double_charge(self):
        ledger = Ledger(self.root / "budget.json")
        with FixtureProxy(ledger) as proxy:
            reviewer = bind_reviewer(proxy, self.root, self.config)
            first = check_source(SOURCE, self.problem, self.config, self.directory("first"), reviewer=reviewer)
            second = check_source(SOURCE, self.problem, self.config, self.directory("second"), reviewer=reviewer)
            self.assertEqual(first, second)
            require_clear(scan(SOURCE.decode()), digest(SOURCE), first)
            self.assertEqual(len(proxy.requests), 1)
            self.assertEqual(ledger.read()["total"], 18)
            self.assertEqual(len(ledger.read()["receipts"]), 1)
            self.assertIsNone(ledger.read()["api_usd"])
            request = proxy.requests[0]
            self.assertEqual((request["model"], request["reasoning_effort"]), (MODEL, "high"))
            wire = json.dumps(request)
            for private in ("C0", "L1_P47", "transport-only-label", proxy.key, proxy.token):
                self.assertNotIn(private, wire)
            audits = list((self.root / "runtime-review").glob("*/result.json"))
            self.assertEqual(len(audits), 1)
            self.assertEqual(read_json(audits[0])["model_call_id"], ledger.read()["receipts"][0]["bridge_request_id"])

    def test_hard_reject_and_clear_source_do_not_call_reviewer(self):
        reviewer = Mock(side_effect=AssertionError("No model should be requested"))
        with self.assertRaises(StaticGateRejected) as error:
            check_source(b"import os\n", self.problem, self.config, self.directory("reject"), reviewer=reviewer)
        self.assertEqual(error.exception.code, "hard_static_reject")
        self.assertIsNone(check_source(b"value = 1\n", self.problem, self.config, self.directory("clear"), reviewer=reviewer))
        reviewer.assert_not_called()

    def test_rejected_and_uncertain_decisions_remain_private_and_cached(self):
        for decision in ("reject", "uncertain"):
            task = self.directory(decision)
            ledger = Ledger(task / "budget.json")
            with FixtureProxy(ledger, decision=decision) as proxy:
                reviewer = bind_reviewer(proxy, task, self.config)
                for attempt in range(2):
                    with self.assertRaises(StaticGateRejected) as error:
                        check_source(SOURCE, self.problem, self.config, self.directory(decision + str(attempt)), reviewer=reviewer)
                    self.assertEqual(str(error.exception), "static_review_rejected_or_uncertain")
                    self.assertNotIn("index conversion", str(error.exception))
                self.assertEqual(len(proxy.requests), 1)
                self.assertEqual(ledger.read()["total"], 18)

    def test_missing_usage_is_charged_and_only_closes_at_the_bound(self):
        """A lost completion is billed and counted, never silently retried."""
        ledger = Ledger(self.root / "budget.json")
        with FixtureProxy(ledger, missing_usage=True) as proxy:
            reviewer = bind_reviewer(proxy, self.root, self.config)
            for attempt in range(2):
                with self.assertRaises(RuntimeError):
                    check_source(SOURCE, self.problem, self.config,
                                 self.directory("same" + str(attempt)), reviewer=reviewer)
            # Identical source is a cached context: the loss is not re-dispensed.
            self.assertEqual(len(proxy.requests), 1)
            state = ledger.read()
            self.assertFalse(state["unknown"])
            self.assertEqual(state["unresolved_count"], 1)
            self.assertIsNone(state["receipts"][0]["usage"])
            self.assertEqual(state["total"], state["receipts"][0]["charged_prompt_tokens"])
            self.assertGreater(state["total"], 0)
            # A genuinely new context is a new decision and is allowed to dispatch.
            with self.assertRaises(RuntimeError):
                check_source(SOURCE + b"\n", self.problem, self.config,
                             self.directory("changed"), reviewer=reviewer)
            self.assertEqual(len(proxy.requests), 2)
            self.assertEqual(ledger.read()["unresolved_count"], 2)

    def test_unresolved_losses_stop_the_campaign_at_the_bound(self):
        ledger = Ledger(self.root / "budget.json")
        with FixtureProxy(ledger, missing_usage=True) as proxy:
            reviewer = bind_reviewer(proxy, self.root, self.config)
            for index in range(MAX_UNRESOLVED_USAGE):
                with self.assertRaises(RuntimeError):
                    check_source(SOURCE + b"\n" * index, self.problem, self.config,
                                 self.directory("loss" + str(index)), reviewer=reviewer)
            self.assertEqual(ledger.read()["unresolved_count"], MAX_UNRESOLVED_USAGE)
            self.assertEqual(len(proxy.requests), MAX_UNRESOLVED_USAGE)
            with self.assertRaises(RuntimeError):
                check_source(SOURCE + b"\n" * 99, self.problem, self.config,
                             self.directory("after-bound"), reviewer=reviewer)
            self.assertEqual(len(proxy.requests), MAX_UNRESOLVED_USAGE)

    def test_partial_decision_is_billed_but_never_approved_or_retried(self):
        ledger = Ledger(self.root / "budget.json")
        with FixtureProxy(ledger, partial=True) as proxy:
            reviewer = bind_reviewer(proxy, self.root, self.config)
            for attempt in range(2):
                with self.assertRaises(RuntimeError):
                    check_source(SOURCE, self.problem, self.config, self.directory(str(attempt)), reviewer=reviewer)
            self.assertEqual(len(proxy.requests), 1)
            self.assertEqual(ledger.read()["total"], 18)

    def test_contract_reference_and_task_changes_never_reuse_other_context(self):
        ledger = Ledger(self.root / "budget.json")
        with FixtureProxy(ledger) as proxy:
            reviewer = bind_reviewer(proxy, self.root / "task-one", self.config)
            contract = load_contract(self.config["harness_config"])
            args = dict(source=SOURCE, reference=REFERENCE.encode(), contract=contract, findings=scan(SOURCE.decode()))
            reviewer(**args)
            reviewer(**{**args, "reference": (REFERENCE + "\n").encode()})
            changed = copy.deepcopy(contract)
            changed["review_context_fixture"] = "different exact contract hash"
            reviewer(**{**args, "contract": changed})
            bind_reviewer(proxy, self.root / "task-two", self.config)(**args)
            self.assertEqual(len(proxy.requests), 4)
            self.assertEqual(ledger.read()["total"], 72)

    def test_profile_revalidates_review_without_bypassing_reject(self):
        findings = scan(SOURCE.decode())
        review = {"candidate_sha256": digest(SOURCE), "reviewer": "synthetic",
                  "rationale": "synthetic fixture", "approved_findings": [f"{f['line']}:{f['code']}" for f in findings]}
        directory = self.directory("profile")
        (directory / "kernel.py").write_bytes(SOURCE)
        with self.assertRaisesRegex(EvidenceError, "Ambiguous"):
            prepare_profile(directory, self.problem, self.config, {})
        with self.assertRaisesRegex(RuntimeError, "Pinned NCU"):
            prepare_profile(directory, self.problem, self.config, {}, review=review)
        self.assertEqual(read_json(directory / "static-review.json"), review)
        (directory / "kernel.py").write_bytes(b"import os\n")
        with self.assertRaisesRegex(EvidenceError, "Static check rejected"):
            prepare_profile(directory, self.problem, self.config, {}, review=review)

    def test_evaluation_worker_passes_review_to_real_evaluate_interface(self):
        from .worker import main
        directory = self.directory("worker")
        (directory / "kernel.py").write_bytes(SOURCE)
        (directory / "reference.py").write_bytes(REFERENCE.encode())
        review = {"candidate_sha256": digest(SOURCE), "reviewer": "synthetic", "rationale": "fixture", "approved_findings": []}
        request = {"directory": str(directory), "kind": "candidate", "device": 0, "seed": 42,
                   "config": self.config["harness_config"], "metadata": {}, "review": review}
        write_json(directory / "request.json", request)

        def no_gpu_evaluate(**kwargs):
            from harness.contract import canonical_hash
            self.assertEqual(kwargs["review"], review)
            raw = {"kind": "candidate", "valid": False, "correct": False, "all_pass": False,
                   "reference_sha256": digest(REFERENCE.encode()), "candidate_sha256": digest(SOURCE),
                   "contract_sha256": canonical_hash(load_contract(self.config["harness_config"]))}
            write_json(kwargs["output"], raw)
            return raw

        with patch("sys.argv", ["worker", "--request", str(directory / "request.json")]), \
             patch("harness.evaluate.evaluate", side_effect=no_gpu_evaluate) as evaluate, patch("builtins.print"):
            with self.assertRaises(SystemExit) as exit_status:
                main()
            self.assertEqual(exit_status.exception.code, 1)
            evaluate.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
