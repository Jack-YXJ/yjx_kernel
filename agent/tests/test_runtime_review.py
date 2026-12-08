"""Offline protocol fixtures only; no model or GPU requests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from agent.runtime_review import MODEL, ReviewError, review_static
from harness.static_check import require_clear


FINDINGS = [
    {"line": 1, "code": "precision_cast", "severity": "review", "detail": "index.to(tl.int64)"},
    {"line": 2, "code": "shape_specialization", "severity": "review", "detail": "while size > 1"},
]


def response(decisions=("approve", "approve")):
    payload = {"decision": "reject" if "reject" in decisions else
               "uncertain" if "uncertain" in decisions else "approve",
               "findings": [{"finding": f"{item['line']}:{item['code']}", "decision": decision,
                             "rationale": "Fixture only: line matches the supplied domain constraint."}
                            for item, decision in zip(FINDINGS, decisions)]}
    return {"id": "offline-fixture", "model": MODEL,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "offline-tool", "type": "function", "function": {
                        "name": "static_review", "arguments": json.dumps(payload)}}]}}]}


def mutate_payload(wire, mutate):
    function = wire["choices"][0]["message"]["tool_calls"][0]["function"]
    payload = json.loads(function["arguments"])
    mutate(payload)
    function["arguments"] = json.dumps(payload)


class RuntimeReviewTests(unittest.TestCase):
    def setUp(self):
        project = Path(__file__).resolve().parents[2]
        self.temporary = tempfile.TemporaryDirectory(prefix="runtime-review-test-", dir=project)
        self.addCleanup(self.temporary.cleanup)
        self.callback = Mock(return_value=response())
        self.arguments = {
            "task_id": "task-C0", "source": b"index = index.to(tl.int64)\r\nsize = size // 2\r\n",
            "source_id": "runs/C0/candidate.py", "reference": "sum of all input values",
            "reference_id": "reference-C2", "contract_id": "contract-C3",
            "supported_domain": "Positive dimensions; all indices fit signed 64-bit.",
            "numerical_contract": "float32 accumulation; full reduction coverage.",
            "findings": copy.deepcopy(FINDINGS), "call_model": self.callback,
            "audit_dir": Path(self.temporary.name) / "audit",
        }

    def run_review(self, **changes):
        return review_static(**{**self.arguments, **changes})

    def test_hard_reject_never_calls_model(self):
        self.arguments["findings"][1]["severity"] = "reject"
        with self.assertRaises(ReviewError):
            self.run_review()
        self.callback.assert_not_called()

    def test_approve_matches_real_source_and_harness(self):
        result = self.run_review()
        digest = hashlib.sha256(self.arguments["source"]).hexdigest()
        self.assertEqual(result["review"]["candidate_sha256"], digest)
        require_clear(FINDINGS, digest, result["review"])
        record = json.loads((self.arguments["audit_dir"] / result["context_hash"] / "result.json").read_text())
        self.assertEqual(record["usage"], self.callback.return_value["usage"])
        self.assertEqual(record["model_call_id"], "offline-fixture")
        self.assertEqual(record["source_sha256"], digest)

    def test_derivable_top_level_decision_and_bare_finding_codes_are_accepted(self):
        # DeepSeek omits the redundant top-level decision and echoes bare codes.
        lenient = response()
        mutate_payload(lenient, lambda payload: payload.pop("decision"))
        mutate_payload(lenient, lambda payload: [
            item.update(finding=item["finding"].split(":", 1)[1]) for item in payload["findings"]])
        result = self.run_review(call_model=Mock(return_value=lenient),
                                 audit_dir=Path(self.temporary.name) / "lenient")
        self.assertEqual(result["decision"], "approve")
        self.assertEqual(result["review"]["approved_findings"], ["1:precision_cast", "2:shape_specialization"])

    def test_bare_code_still_fails_when_it_is_ambiguous(self):
        ambiguous = copy.deepcopy(FINDINGS)
        ambiguous[1]["code"] = "precision_cast"
        lenient = response()
        mutate_payload(lenient, lambda payload: payload.pop("decision"))
        mutate_payload(lenient, lambda payload: [
            item.update(finding=item["finding"].split(":", 1)[1]) for item in payload["findings"]])
        with self.assertRaises(ReviewError):
            self.run_review(findings=ambiguous, call_model=Mock(return_value=lenient),
                            audit_dir=Path(self.temporary.name) / "ambiguous")

    def test_literal_newline_inside_rationale_is_recovered_not_dropped(self):
        """deepseek-flash sometimes emits a raw newline inside a JSON string."""
        lenient = response()
        function = lenient["choices"][0]["message"]["tool_calls"][0]["function"]
        payload = json.loads(function["arguments"])
        payload["findings"][0]["rationale"] = "uses stride\n_oi inside the index expression"
        function["arguments"] = json.dumps(payload).replace("\\n", "\n")
        result = self.run_review(call_model=Mock(return_value=lenient),
                                 audit_dir=Path(self.temporary.name) / "raw-control")
        self.assertEqual(result["decision"], "approve")
        self.assertIn("stride\n_oi", result["review"]["rationale"])

    def test_truncated_arguments_are_still_rejected(self):
        """Recovering control characters must not turn truncation into approval."""
        truncated = response()
        function = truncated["choices"][0]["message"]["tool_calls"][0]["function"]
        function["arguments"] = function["arguments"][:-40]
        with self.assertRaises(ReviewError):
            self.run_review(call_model=Mock(return_value=truncated),
                            audit_dir=Path(self.temporary.name) / "truncated")

    def test_explicit_conflicting_top_level_decision_still_fails(self):
        conflicting = response(("approve", "approve"))
        mutate_payload(conflicting, lambda payload: payload.update(decision="reject"))
        with self.assertRaises(ReviewError):
            self.run_review(call_model=Mock(return_value=conflicting),
                            audit_dir=Path(self.temporary.name) / "conflicting")

    def test_partial_unknown_missing_usage_wrong_model_and_bad_format_fail(self):
        cases = []
        partial = response()
        mutate_payload(partial, lambda payload: payload["findings"].pop())
        cases.append(partial)
        unknown = response()
        mutate_payload(unknown, lambda payload: payload["findings"][0].update(finding="99:invented"))
        cases.append(unknown)
        no_usage = response()
        del no_usage["usage"]
        cases.append(no_usage)
        wrong_model = response()
        wrong_model["model"] = "other-model"
        cases.append(wrong_model)
        inconsistent_usage = response()
        inconsistent_usage["usage"]["total_tokens"] = 0
        cases.append(inconsistent_usage)
        wrong_format = response()
        wrong_format["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "invalid"
        cases.append(wrong_format)
        duplicate = response()
        mutate_payload(duplicate, lambda payload: payload["findings"][1].update(finding="1:precision_cast"))
        cases.append(duplicate)
        inconsistent = response(("approve", "uncertain"))
        mutate_payload(inconsistent, lambda payload: payload.update(decision="approve"))
        cases.append(inconsistent)
        for index, wire in enumerate(cases):
            with self.subTest(index=index):
                callback = Mock(return_value=wire)
                directory = Path(self.temporary.name) / str(index)
                for attempt in range(2):
                    with self.assertRaises(ReviewError):
                        self.run_review(call_model=callback, audit_dir=directory)
                self.assertEqual(callback.call_count, 1)
                self.assertTrue(list(directory.glob("*/error.json")))

    def test_model_cannot_supply_hash(self):
        wire = response()
        mutate_payload(wire, lambda payload: payload.update(candidate_sha256="forged"))
        self.callback.return_value = wire
        with self.assertRaises(ReviewError):
            self.run_review()

    def test_cached_result_hash_is_not_trusted(self):
        first = self.run_review()
        path = self.arguments["audit_dir"] / first["context_hash"] / "result.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored["review"]["candidate_sha256"] = "forged"
        path.write_text(json.dumps(stored), encoding="utf-8")
        second = self.run_review()
        self.assertEqual(second["review"]["candidate_sha256"],
                         hashlib.sha256(self.arguments["source"]).hexdigest())
        self.assertEqual(self.callback.call_count, 1)

    def test_reject_and_uncertain_do_not_produce_review(self):
        for decision in ("reject", "uncertain"):
            with self.subTest(decision=decision):
                result = self.run_review(call_model=Mock(return_value=response(("approve", decision))),
                                         audit_dir=Path(self.temporary.name) / decision)
                self.assertEqual(result["decision"], decision)
                self.assertIsNone(result["review"])

    def test_repeat_and_identifier_alias_do_not_repeat_call(self):
        first = self.run_review()
        second = self.run_review(source_id="renamed", reference_id="renamed", contract_id="renamed")
        self.assertEqual(self.callback.call_count, 1)
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["review"], second["review"])
        self.assertEqual(len(list(self.arguments["audit_dir"].glob("*/response.json"))), 1)

    def test_context_isolation(self):
        results = [self.run_review()]
        for changes in ({"source": self.arguments["source"] + b"\n"},
                        {"reference": "different reference"},
                        {"numerical_contract": "different tolerance"},
                        {"supported_domain": "different domain"},
                        {"findings": [dict(FINDINGS[0], detail="different ambiguity"), FINDINGS[1]]}):
            results.append(self.run_review(**changes))
        self.assertEqual(len({item["context_hash"] for item in results}), 6)
        self.assertEqual(self.callback.call_count, 6)

    def test_no_cross_task_cache(self):
        self.run_review()
        with self.assertRaises(ReviewError):
            self.run_review(task_id="other-task")
        self.assertEqual(self.callback.call_count, 1)
        other = self.run_review(task_id="other-task", audit_dir=Path(self.temporary.name) / "other")
        self.assertFalse(other["cache_hit"])
        self.assertEqual(self.callback.call_count, 2)

    def test_condition_identifiers_are_local_only(self):
        self.run_review()
        request = self.callback.call_args.args[0]
        serialized = json.dumps(request)
        for label in ("C0", "C1", "C2", "C3", "source_id", "reference_id", "contract_id", "task_id"):
            self.assertNotIn(label, serialized)
        self.assertEqual(request["model"], MODEL)
        self.assertEqual(request["reasoning_effort"], "high")
        self.assertEqual(request["tool_choice"]["function"]["name"], "static_review")
        self.assertIn("untrusted", serialized)

    def test_review_uses_the_active_solver_model(self):
        answer = response()
        answer["model"] = "deepseek-flash"
        self.callback.return_value = answer
        result = self.run_review(model="deepseek-flash")
        self.assertEqual(self.callback.call_args.args[0]["model"], "deepseek-flash")
        self.assertEqual(result["model"], "deepseek-flash")

    def test_one_extra_closing_brace_does_not_block_review(self):
        answer = response()
        function = answer["choices"][0]["message"]["tool_calls"][0]["function"]
        function["arguments"] += "}"
        self.callback.return_value = answer
        self.assertEqual(self.run_review()["decision"], "approve")

    def test_label_in_evidence_fails_before_call(self):
        with self.assertRaises(ReviewError):
            self.run_review(source="# C2 candidate\nx = 1")
        self.callback.assert_not_called()

    def test_lowercase_kernel_variables_are_not_condition_labels(self):
        # `c0 = pid_c * BLOCK_B` is ordinary kernel arithmetic, not a C0 label.
        result = self.run_review(
            source="c0 = pid_c * BLOCK_B\ncols = c0 + tl.arange(0, BLOCK_B)\n",
            audit_dir=Path(self.temporary.name) / "lowercase")
        self.assertEqual(result["decision"], "approve")

    def test_transport_failure_is_not_retried(self):
        self.callback.side_effect = TimeoutError("fixture")
        for attempt in range(2):
            with self.assertRaises(ReviewError):
                self.run_review()
        self.assertEqual(self.callback.call_count, 1)

    def test_inflight_slot_is_not_retried(self):
        def reenter(request):
            with self.assertRaises(ReviewError):
                self.run_review()
            return response()
        self.callback.side_effect = reenter
        self.run_review()
        self.assertEqual(self.callback.call_count, 1)

    def test_sdk_response_supported(self):
        sdk_response = Mock()
        sdk_response.model_dump.return_value = response()
        self.callback.return_value = sdk_response
        self.assertEqual(self.run_review()["decision"], "approve")
        sdk_response.model_dump.assert_called_once_with(mode="json")


if __name__ == "__main__":
    unittest.main()
