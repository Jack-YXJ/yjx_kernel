import json
import tempfile
import unittest
from pathlib import Path

from harness.contract import (EvidenceError, canonical_hash, load_contract, make_plan,
                              primary_candidate_median, trace_audit, validate_samples)
from harness.evaluate import _validate_metadata, evaluate, evaluate_reference
from harness.metrics import aggregate


class ContractTests(unittest.TestCase):
    def test_modified_contract_is_rejected(self):
        contract = load_contract()
        contract["warmup"] = 3
        root = Path(__file__).parent / ".tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            path = Path(directory) / "modified.json"
            path.write_text(json.dumps(contract), encoding="utf-8")
            with self.assertRaises(EvidenceError):
                load_contract(path)

    def test_metadata_cannot_contain_credentials(self):
        metadata = {"git_commit": "fixture", "model": "fixture", "condition": "test", "model_parameters": {"temperature": 0}}
        _validate_metadata(metadata)
        metadata["model_parameters"]["api_key"] = "synthetic secret fixture"
        with self.assertRaises(EvidenceError):
            _validate_metadata(metadata)

    def test_known_legal_shapes_and_unknown_task_fail_closed(self):
        contract = load_contract()
        reference = next(iter(contract["input_rule"]["references"]))
        plan = make_plan(contract, reference, 42, 0)
        self.assertEqual(len(plan), 9)
        self.assertEqual(sum(c["kind"] == "random_original" for c in plan), 5)
        self.assertEqual(len({c["seed"] for c in plan}), 9)
        self.assertTrue(all(len(c["shape"]) == 3 and min(c["shape"]) > 0 for c in plan))
        self.assertEqual(plan, make_plan(contract, reference, 42, 0))
        self.assertNotEqual(plan, make_plan(contract, reference, 42, 1))
        with self.assertRaises(EvidenceError):
            make_plan(contract, "unknown", 42, 0)

    def test_missing_runtime_or_extra_stream_fails(self):
        # Artificial trace dictionaries exercise parser logic, NOT GPU results.
        for trace in ({}, {"traceEvents": [{"cat": "kernel", "name": "fixture"}]},
                      {"traceEvents": [{"cat": "kernel", "name": "fixture", "args": {"stream": s}} for s in (1, 2)]},
                      {"traceEvents": [{"cat": "kernel", "name": "cublas_fixture", "args": {"stream": 1}}]}):
            with self.subTest(trace=trace), self.assertRaises(EvidenceError):
                trace_audit(trace)
        accepted = trace_audit({"traceEvents": [{"cat": "kernel", "name": "unit_fixture", "args": {"stream": 1}}]})
        self.assertEqual(accepted["kernel_count"], 1)

    def test_median_and_incomplete_measurements(self):
        self.assertEqual(validate_samples([1.0] * 99 + [101.0], 100), 1.0)
        for samples in ([1.0] * 99, [float("nan")] * 100, [float("inf")] * 100, [0] * 100):
            with self.assertRaises(EvidenceError):
                validate_samples(samples, 100)

    def test_primary_uses_retest_not_worst_or_best(self):
        for initial, retest in ((10.0, 2.0), (2.0, 10.0)):
            workers = {name: {"timing": {"median_ms": value, "samples_ms": [value] * 100}}
                       for name, value in (("candidate_0", initial), ("candidate_1", retest))}
            self.assertEqual(primary_candidate_median(workers), retest)

    def test_unknown_reference_cli_path_emits_failure_without_gpu(self):
        root = Path(__file__).parent / ".tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            folder = Path(folder)
            reference, candidate = folder / "ref.py", folder / "candidate.py"
            reference.write_text("raise RuntimeError('must never be imported')", encoding="utf-8")
            candidate.write_text("raise RuntimeError('must never be imported')", encoding="utf-8")
            result = evaluate(reference=reference, candidate=candidate, output=folder / "result.json", device=0, seed=42)
            self.assertFalse(result["valid"])
            self.assertEqual(result["workers"], {})
            self.assertIn("No source-bound", result["failure"]["reason"])
            self.assertEqual(result["status"], "not_run")
            self.assertEqual(result["speedup"], {"eager": None, "compile": None})
            anchor = evaluate_reference(reference=reference, output=folder / "anchor.json", device=0, seed=42)
            self.assertEqual(anchor["kind"], "reference-anchor")
            self.assertFalse(anchor["valid"])
            self.assertFalse(anchor["eligible_for_success"])


class MetricsTests(unittest.TestCase):
    def test_no_tasks_is_undefined_not_zero_rate(self):
        result = aggregate([])
        self.assertEqual(result["tasks"], 0)
        self.assertIsNone(result["success_rate"])
        self.assertIsNone(result["correctness_gated_geomean"])
        self.assertTrue(all(value is None for value in result["fast_p"].values()))

    def row(self, valid, speed):
        return {"contract_sha256": "unit-fixture", "valid": valid, "status": "passed" if valid else "candidate_failed",
                "reference_valid": True, "speedup": {"eager": speed, "compile": speed}}

    def test_failure_is_one_but_correct_slowdown_is_retained(self):
        result = aggregate([self.row(True, 4), self.row(False, 1000), self.row(True, 0.25)])
        self.assertAlmostEqual(result["correctness_gated_geomean"], 1.0)
        self.assertEqual(result["success_rate"], 1 / 3)
        self.assertEqual(result["fast_p"]["0.0"], 2 / 3)
        self.assertEqual(result["fast_p"]["1.0"], 1 / 3)
        self.assertEqual(aggregate([self.row(True, 1)])["successes"], 0)

    def test_zero_success_cost_is_undefined(self):
        result = aggregate([self.row(False, None), self.row(True, 0.8)],
                           totals={"cost_usd": 2.0, "calls": 3, "input_tokens": 10, "output_tokens": 20, "wall_seconds": 4})
        self.assertTrue(all(value is None for value in result["per_success"].values()))
        self.assertIsNone(aggregate([self.row(True, 2)])["per_success"]["cost_usd"])

    def test_missing_or_nonfinite_speed_fails_closed(self):
        result = aggregate([self.row(True, None), self.row(True, float("nan")), self.row(True, -1)])
        self.assertIsNone(result["correctness_gated_geomean"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_tasks"], 3)
        self.assertEqual(result["successes"], 0)

    def test_reference_anchor_and_unrun_cannot_be_scored_as_custom(self):
        anchor = self.row(True, 99)
        anchor["kind"] = "reference-anchor"
        with self.assertRaises(ValueError):
            aggregate([anchor])
        unrun = self.row(False, None)
        unrun["status"] = "not_run"
        result = aggregate([unrun, self.row(False, None)])
        self.assertEqual(result["measured_tasks"], 1)
        self.assertEqual(result["missing_tasks"], 1)
        self.assertIsNone(result["correctness_gated_geomean"])

    def test_contracts_cannot_be_mixed(self):
        a, b = self.row(True, 2), self.row(True, 2)
        b["contract_sha256"] = "old-contract"
        with self.assertRaises(ValueError):
            aggregate([a, b])
        with self.assertRaises(ValueError):
            aggregate([{"valid": False}])


if __name__ == "__main__":
    unittest.main()
