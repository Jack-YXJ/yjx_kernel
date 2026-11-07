"""Synthetic contract fixtures only: no GPU/LLM runs or claimed performance results."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from memory import (FrozenError, MemoryStore, Snapshot, TokenCounter, TokenMatchError,
                    make_record, prepare_pool, record_injection, render_cards, retrieve)
from memory.schema import canonical, digest


def failure(ident="a", task="A", *, family="reduction", lesson="test fixture"):
    return make_record(
        ident, source_task_ids=[task], lineage=[], family=family,
        bottleneck={"label": "memory-bound", "evidence_ids": ["profile"]},
        evidence=[{"evidence_id": "profile", "source_task_ids": [task],
                   "kind": "profiling", "summary": "synthetic unit-test evidence"}],
        hardware={"vendor": "NVIDIA", "model": "A30"}, prerequisites=[],
        correctness={"passed": False}, outcome="failure",
        failure={"reason": "synthetic failure", "lesson": lesson},
        provenance={"producer": "unittest synthetic fixture; not experimental data"})


def success(ident="s", task="S"):
    row = failure(ident, task)
    row.update(outcome="success", failure={"reason": None, "lesson": None})
    row["correctness"].update(passed=True, evidence_ids=["measurement"])
    row["performance"].update(speedup_vs_eager=1.2, evidence_ids=["measurement"])
    row["evidence"].append({"evidence_id": "measurement", "source_task_ids": [task],
                            "kind": "measurement", "summary": "synthetic test only"})
    return row


def byte_counter():
    # Each UTF-8 byte is a symbol in this TEST tokenizer. Never use it for an LLM budget.
    return TokenCounter("test-only/utf8-byte-symbols-v1", lambda text: len(text.encode("utf-8")))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="memory-test-", dir=Path(__file__).parent)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.log = self.root / "audit.jsonl"
        self.counter = byte_counter()

    def pool(self, rows, **query):
        store = MemoryStore()
        for row in rows:
            store.add(row)
        return prepare_pool(store.freeze(), current_task_id="CURRENT", family="reduction", **query)

    def retrieve(self, pool, condition="C2", **options):
        args = dict(token_budget=100000, max_cards=3, counter=self.counter, audit_path=self.log)
        args.update(options)
        return retrieve(pool, condition, **args)

    def test_unknown_fields_are_null_and_not_fabricated(self):
        row = make_record("unknown")
        self.assertIsNone(row["source_task_ids"])
        self.assertIsNone(row["lineage"])
        self.assertIsNone(row["outcome"])
        self.assertIsNone(row["hardware"]["model"])
        self.assertIsNone(row["performance"]["speedup_vs_eager"])
        self.assertIsNone(row["performance"]["measurement_conditions"]["warmup"])
        self.assertIsNone(row["provenance"]["code_version"])
        self.assertEqual(self.pool([row]).to_dict()["eligible"], [])

    def test_invalid_or_unsupported_schema_values_rejected(self):
        cases = [{"version": True}, {"schema_version": 22}, {"bogus": 1},
                 {"source_task_ids": "task"}, {"source_task_ids": [" A "]},
                 {"correctness": {"passed": "true"}},
                 {"performance": {"speedup_vs_eager": float("nan")}},
                 {"profiling": {"metrics": {"value": float("inf")}}},
                 {"code_diff": {"before_sha256": "not-a-hash"}}]
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                make_record("invalid", **fields)

    def test_bottleneck_requires_traceable_profile_or_roofline(self):
        with self.assertRaisesRegex(ValueError, "bottleneck label"):
            make_record("bad", bottleneck={"label": "memory-bound"})
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            make_record("bad", bottleneck={"evidence_ids": ["missing"]})

    def test_success_gate_rejects_wrong_slow_and_unmeasured(self):
        for passed, speedup in ((False, 2), (None, 2), (True, 1), (True, 0.9), (True, None)):
            row = success()
            row["correctness"]["passed"] = passed
            row["performance"]["speedup_vs_eager"] = speedup
            with self.subTest(passed=passed, speedup=speedup), self.assertRaises(ValueError):
                MemoryStore().add(row)
        row = success()
        row["correctness"]["evidence_ids"] = None
        with self.assertRaises(ValueError):
            MemoryStore().add(row)

    def test_direct_and_mixed_source_exclusion_for_all_conditions(self):
        own = failure("own", "CURRENT")
        mixed = failure("mixed", "OTHER")
        mixed["source_task_ids"].append("CURRENT")
        pool = self.pool([failure(), own, mixed])
        self.assertEqual([r["record_id"] for r in pool.to_dict()["eligible"]], ["a"])
        c2 = self.retrieve(pool)
        for result in (c2, self.retrieve(pool, "C0"), self.retrieve(pool, "C1"),
                       self.retrieve(pool, "C3", seed=7, reference=c2)):
            self.assertNotIn('"record_id":"own"', result.text)
            self.assertNotIn('"record_id":"mixed"', result.text)
            for row in result.audit["prepared_records"]:
                self.assertNotIn("CURRENT", row["source_task_ids"])

    def test_current_task_in_evidence_is_excluded(self):
        row = failure()
        row["evidence"][0]["source_task_ids"].append("CURRENT")
        pool = self.pool([row])
        self.assertEqual(pool.to_dict()["eligible"], [])
        self.assertIn("current_task_source", pool.to_dict()["excluded"][0]["reasons"])

    def test_revision_and_transitive_renaming_cannot_remove_sources(self):
        parent = failure("parent", "CURRENT")
        revision = failure("parent", "OTHER")
        revision["version"] = 2
        child = failure("renamed", "OTHER")
        child["lineage"] = [{"record_id": "parent", "version": 2}]
        grandchild = failure("again", "OTHER")
        grandchild["lineage"] = [{"record_id": "renamed", "version": 1}]
        pool = self.pool([parent, revision, child, grandchild, failure("safe", "SAFE")])
        self.assertEqual([r["record_id"] for r in pool.to_dict()["eligible"]], ["safe"])
        for excluded in pool.to_dict()["excluded"]:
            self.assertIn("CURRENT", excluded["source_task_ids"])

    def test_unknown_sources_lineage_and_evidence_are_quarantined(self):
        for field in ("source_task_ids", "lineage", "evidence_sources"):
            row = failure()
            if field == "evidence_sources":
                row["evidence"][0]["source_task_ids"] = None
            else:
                row[field] = None
            with self.subTest(field=field):
                pool = self.pool([row])
                self.assertEqual(pool.to_dict()["eligible"], [])
                self.assertIn("unknown_or_empty_sources", pool.to_dict()["excluded"][0]["reasons"])

    def test_inherited_unknown_sources_stay_unknown(self):
        parent = failure("parent")
        parent["lineage"] = None
        child = failure("child")
        child["lineage"] = [{"record_id": "parent", "version": 1}]
        self.assertEqual(self.pool([parent, child]).to_dict()["eligible"], [])

    def test_explicit_alias_exclusion_does_not_infer_shape_policy(self):
        row = failure("shape-card", "original-op")
        row["shape_scope"]["observed_shapes"] = {"x": [[32, 32]]}
        pool = self.pool([row], shape={"x": [64, 64]})
        self.assertEqual(len(pool.to_dict()["eligible"]), 1)
        excluded = self.pool([row], shape={"x": [64, 64]}, excluded_task_ids=["original-op"])
        self.assertEqual(excluded.to_dict()["eligible"], [])
        self.assertEqual(excluded.to_dict()["query"]["shape"], {"x": [64, 64]})

    def test_hardware_and_prerequisite_filters_fail_closed(self):
        a, b, c, d = [failure(name, name.upper()) for name in "abcd"]
        b["hardware"]["model"] = "MI300X"
        c["prerequisites"] = ["contiguous"]
        d["prerequisites"] = None
        pool = self.pool([a, b, c, d], hardware={"model": "A30"}, prerequisites=[])
        self.assertEqual([r["record_id"] for r in pool.to_dict()["eligible"]], ["a"])
        pool = self.pool([a, b, c, d], hardware={"model": "A30"}, prerequisites=["contiguous"])
        self.assertEqual([r["record_id"] for r in pool.to_dict()["eligible"]], ["a", "c"])
        with self.assertRaises(ValueError):
            self.pool([a], hardware={"model": None})

    def test_c0_injects_nothing_even_with_available_successes(self):
        result = self.retrieve(self.pool([success()]), "C0", counter=None)
        self.assertEqual(result.text, "")
        self.assertEqual(result.token_count, 0)
        self.assertEqual(result.audit["prepared_records"], [])
        self.assertTrue(result.ready)

    def test_c1_filters_failures_slow_and_unknown_records(self):
        slow = failure("slow")
        slow["correctness"]["passed"] = True
        slow["performance"]["speedup_vs_eager"] = 0.8
        unknown = failure("unknown")
        unknown["outcome"] = None
        pool = self.pool([success(), failure(), slow, unknown])
        c1 = self.retrieve(pool, "C1")
        self.assertEqual([r["record_id"] for r in c1.audit["prepared_records"]], ["s"])
        self.assertEqual({r["record_id"] for r in self.retrieve(pool).audit["prepared_records"]},
                         {"s", "a", "slow"})

    def test_c1_store_rejects_negative_write_and_negative_snapshot(self):
        store = MemoryStore(success_only=True)
        store.add(success())
        with self.assertRaises(ValueError):
            store.add(failure())
        bad = MemoryStore()
        bad.add(failure())
        data = bad.snapshot().to_dict()
        data["success_only"] = True
        with self.assertRaises(ValueError):
            Snapshot(canonical(data))

    def test_latest_version_controls_c1_selection(self):
        old = success("x")
        revised = failure("x")
        revised["version"] = 2
        pool = self.pool([old, revised])
        self.assertEqual(self.retrieve(pool, "C1").text, "")
        self.assertEqual(self.retrieve(pool).audit["prepared_records"][0]["version"], 2)

    def test_rule_ranking_uses_family_then_bottleneck(self):
        exact = failure("z")
        family = failure("y")
        family["bottleneck"] = {"label": None, "evidence_ids": None}
        bottleneck = failure("b", family="matmul")
        unrelated = failure("a", family="matmul")
        unrelated["bottleneck"] = {"label": None, "evidence_ids": None}
        pool = self.pool([unrelated, family, bottleneck, exact], bottleneck="memory-bound")
        result = self.retrieve(pool, max_cards=4)
        self.assertEqual([r["record_id"] for r in result.audit["prepared_records"]], ["z", "y", "b"])
        self.assertEqual([r["record_id"] for r in result.audit["eligible"]], ["a", "b", "y", "z"])

    def test_unknown_query_does_not_match_null_fields(self):
        store = MemoryStore()
        store.add(failure())
        pool = prepare_pool(store.freeze(), current_task_id="CURRENT")
        self.assertEqual(self.retrieve(pool).text, "")

    def test_exact_whole_fragment_count_and_budget(self):
        pool = self.pool([failure("a", "A", lesson="中文经验"), failure("b", "B")])
        result = self.retrieve(pool)
        self.assertEqual(result.token_count, len(result.text.encode("utf-8")))
        self.assertGreater(result.token_count, len(result.text))
        self.assertEqual(result.audit["candidate_token_count"], result.token_count)
        too_small = self.retrieve(pool, token_budget=1)
        self.assertEqual(too_small.text, "")
        self.assertEqual(too_small.token_count, 0)
        self.assertTrue(all(not row["selected"] for row in too_small.audit["considered"]))

    def test_nonadditive_tokenizer_count_includes_wrapper_and_separators(self):
        counter = TokenCounter("test-only/byte-pairs-v1", lambda text: (len(text.encode("utf-8")) + 1) // 2)
        pool = self.pool([failure("a", "A"), failure("b", "B")])
        result = self.retrieve(pool, counter=counter)
        rows = pool.to_dict()["eligible_records"]
        self.assertEqual(result.token_count, counter.count(render_cards(rows)))
        self.assertNotEqual(result.token_count, sum(counter.count(render_cards([row])) for row in rows))
        limited = self.retrieve(pool, counter=counter, token_budget=result.token_count)
        self.assertEqual(limited.text, result.text)

    def test_no_counter_and_bad_counter_never_fall_back_to_estimates(self):
        pool = self.pool([failure()])
        for counter in (None, TokenCounter("bad-bool", lambda text: True),
                        TokenCounter("bad-float", lambda text: 1.5),
                        TokenCounter("bad-negative", lambda text: -1),
                        TokenCounter("bad-empty-overhead", lambda text: 1)):
            with self.subTest(counter=counter), self.assertRaises(ValueError):
                self.retrieve(pool, counter=counter)

    def test_counter_exception_propagates(self):
        def broken(text):
            raise RuntimeError("tokenizer unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.retrieve(self.pool([failure()]), counter=TokenCounter("broken", broken))

    def test_c3_same_pool_exact_match_seed_and_insertion_order_determinism(self):
        rows = [failure(name, name.upper()) for name in "abcdef"]
        pool = self.pool(rows)
        reversed_pool = self.pool(list(reversed(rows)))
        self.assertEqual(pool.pool_id, reversed_pool.pool_id)
        c2 = self.retrieve(pool, max_cards=2)
        c3 = self.retrieve(pool, "C3", max_cards=2, seed=17, reference=c2)
        again = self.retrieve(reversed_pool, "C3", max_cards=2, seed=17, reference=c2)
        self.assertEqual(c3.audit, again.audit)
        self.assertEqual(c3.receipt_id, again.receipt_id)
        self.assertEqual(c3.audit["eligible"], c2.audit["eligible"])
        self.assertEqual(c3.audit["snapshot_id"], c2.audit["snapshot_id"])
        self.assertEqual(c3.token_count, c2.token_count)
        self.assertTrue(c3.audit["token_match"]["matched"])
        selections = {tuple(row["record_id"] for row in self.retrieve(
            pool, "C3", max_cards=2, seed=seed, reference=c2).audit["prepared_records"])
            for seed in range(8)}
        self.assertGreater(len(selections), 1)

    def test_c3_permutation_covers_full_pool_without_relevance_filter(self):
        relevant = failure("a", "A")
        other = failure("b", "B", family="unrelated")
        other["bottleneck"] = {"label": None, "evidence_ids": None}
        pool = self.pool([relevant, other])
        c2 = self.retrieve(pool)
        c3 = self.retrieve(pool, "C3", seed=23, reference=c2)
        self.assertEqual([r["record_id"] for r in c2.audit["candidate_order"]], ["a"])
        self.assertEqual({r["record_id"] for r in c3.audit["candidate_order"]}, {"a", "b"})
        self.assertEqual(c2.audit["pool_id"], c3.audit["pool_id"])
        self.assertTrue(all(r["rule_score"] is None for r in c3.audit["considered"]))

    def test_c3_mismatch_is_audited_and_cannot_be_injected(self):
        rows = [failure("a", "A", lesson="long lesson " * 20), failure("b", "B", lesson="short")]
        pool = self.pool(rows)
        c2 = self.retrieve(pool, max_cards=1)
        results = [self.retrieve(pool, "C3", max_cards=1, seed=seed, reference=c2) for seed in range(8)]
        failed = [result for result in results if not result.ready]
        self.assertTrue(failed)
        result = failed[0]
        self.assertFalse(result.audit["token_match"]["matched"])
        self.assertEqual(result.audit["token_match"]["target"], c2.token_count)
        self.assertGreater(result.audit["candidate_token_count"], 0)
        self.assertLess(result.audit["candidate_token_count"], c2.token_count)
        self.assertEqual(result.text, "")
        self.assertEqual(result.token_count, 0)
        self.assertEqual(result.audit["prepared_records"], [])
        with self.assertRaises(TokenMatchError):
            result.require_ready()
        with self.assertRaises(TokenMatchError):
            record_injection(result, actual_text="", request_id="should-not-send")
        events = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(e["receipt_id"] == result.receipt_id and not e["ready"] for e in events))
        self.assertTrue(all(e["event"] == "prepared" for e in events))

    def test_c3_empty_reference_matches_zero_explicitly(self):
        pool = self.pool([failure()])
        c2 = self.retrieve(pool, token_budget=0)
        c3 = self.retrieve(pool, "C3", token_budget=0, reference=c2, seed=1)
        self.assertTrue(c3.ready)
        self.assertEqual(c3.token_count, 0)
        self.assertTrue(c3.audit["token_match"]["matched"])

    def test_c3_rejects_changed_snapshot_query_budget_caps_or_tokenizer(self):
        pool = self.pool([failure()])
        c2 = self.retrieve(pool)
        for changes in ({"token_budget": 99999}, {"max_cards": 1},
                        {"counter": TokenCounter("different", self.counter.callback)},
                        {"seed": None}, {"reference": None},
                        {"reference": self.retrieve(pool, "C1")}):
            args = {"seed": 1, "reference": c2, **changes}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.retrieve(pool, "C3", **args)
        for changed_pool in (self.pool([failure(), failure("b", "B")]),
                             self.pool([failure()], shape={"x": [64]})):
            with self.assertRaises(ValueError):
                self.retrieve(changed_pool, "C3", seed=1, reference=c2)
        drift = TokenCounter(self.counter.tokenizer_id, lambda text: 0 if not text else len(text.encode()) + 1)
        with self.assertRaisesRegex(ValueError, "recorded exact token count"):
            self.retrieve(pool, "C3", seed=1, reference=c2, counter=drift)

    def test_actual_injection_receipt_is_distinct_from_preparation(self):
        parent = failure("parent", "SOURCE_A")
        child = failure("child", "SOURCE_B")
        child["lineage"] = [{"record_id": "parent", "version": 1}]
        result = self.retrieve(self.pool([parent, child]), max_cards=1)
        self.assertIsNone(result.audit["actual_injected"])
        with self.assertRaises(ValueError):
            record_injection(result, actual_text=result.text + "changed", request_id="req1")
        event = record_injection(result, actual_text=result.text, request_id="req1")
        self.assertEqual(event["event"], "injected")
        self.assertEqual(event["request_id"], "req1")
        self.assertEqual(event["actual_token_count"], self.counter.count(result.text))
        self.assertEqual(event["actual_text_sha256"], digest(result.text))
        self.assertEqual(event["actual_injected"][0]["source_task_ids"], ["SOURCE_A", "SOURCE_B"])
        self.assertEqual(event["actual_injected"][0]["version"], 1)
        events = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["event"] for e in events], ["prepared", "injected"])
        self.assertEqual(events[0]["snapshot_id"], events[1]["snapshot_id"])

    def test_audit_write_failure_is_not_swallowed(self):
        with self.assertRaises(OSError):
            self.retrieve(self.pool([failure()]), audit_path=self.root / "missing" / "audit.jsonl")

    def test_freeze_rejects_new_and_revised_records_and_reopen_writes(self):
        store = MemoryStore()
        store.add(failure())
        snapshot = store.freeze()
        original = snapshot.to_dict()
        for destination in (store, MemoryStore.from_snapshot(snapshot)):
            revised = failure()
            revised["version"] = 2
            for row in (failure("new"), revised):
                with self.assertRaises(FrozenError):
                    destination.add(row)
        self.assertEqual(store.snapshot().to_dict(), original)

    def test_snapshot_pool_and_receipts_are_immune_to_caller_mutation(self):
        row = failure()
        store = MemoryStore()
        returned = store.add(row)
        snapshot = store.snapshot()
        before = snapshot.snapshot_id
        row["source_task_ids"].append("CURRENT")
        returned["source_task_ids"].append("CURRENT")
        snapshot.to_dict()["records"][0]["source_task_ids"].append("CURRENT")
        store.add(failure("later"))
        self.assertEqual(before, snapshot.snapshot_id)
        self.assertNotEqual(before, store.snapshot().snapshot_id)
        pool = prepare_pool(snapshot, current_task_id="CURRENT", family="reduction")
        pool.to_dict()["eligible_records"][0]["source_task_ids"].append("CURRENT")
        result = self.retrieve(pool)
        result.audit["prepared_records"].clear()
        self.assertEqual(len(result.audit["prepared_records"]), 1)
        self.assertNotIn("CURRENT", result.audit["prepared_records"][0]["source_task_ids"])
        with self.assertRaises(FrozenInstanceError):
            snapshot._json = "changed"

    def test_frozen_snapshot_bytes_unchanged_by_retrieval_and_injection(self):
        store = MemoryStore()
        store.add(failure())
        snapshot = store.freeze()
        path = self.root / "snapshot.json"
        snapshot.save(path)
        before = path.read_bytes()
        pool = prepare_pool(Snapshot.load(path), current_task_id="CURRENT", family="reduction")
        c2 = self.retrieve(pool)
        self.retrieve(pool, "C3", reference=c2, seed=7)
        record_injection(c2, actual_text=c2.text, request_id="req")
        snapshot.save(path)
        self.assertEqual(path.read_bytes(), before)

    def test_snapshot_roundtrip_hash_and_overwrite_protection(self):
        store = MemoryStore()
        store.add(failure())
        snapshot = store.snapshot()
        path = self.root / "snapshot.json"
        snapshot.save(path)
        self.assertEqual(Snapshot.load(path), snapshot)
        store.add(failure("new"))
        with self.assertRaises(FrozenError):
            store.snapshot().save(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["payload"]["records"][0]["failure"]["lesson"] = "changed"
        path.write_text(canonical(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            Snapshot.load(path)

    def test_missing_cyclic_or_duplicate_versions_rejected(self):
        store = MemoryStore()
        row = failure()
        row["lineage"] = [{"record_id": "missing", "version": 1}]
        with self.assertRaises(ValueError):
            store.add(row)
        row = failure()
        row["version"] = 2
        with self.assertRaises(ValueError):
            store.add(row)
        store.add(failure())
        with self.assertRaises(ValueError):
            store.add(failure())
        data = store.snapshot().to_dict()
        data["records"][0]["lineage"] = [{"record_id": "a", "version": 1}]
        with self.assertRaises(ValueError):
            Snapshot(canonical(data))
        data = store.snapshot().to_dict()
        data["records"].append(deepcopy(data["records"][0]))
        with self.assertRaises(ValueError):
            Snapshot(canonical(data))

    def test_determinism_across_fresh_processes_and_python_hash_seeds(self):
        script = """
import json, sys
from memory import MemoryStore, prepare_pool, retrieve
from memory.tests.test_memory import failure, byte_counter
store = MemoryStore()
for name in sys.argv[1]:
    store.add(failure(name, name.upper()))
pool = prepare_pool(store.freeze(), current_task_id='CURRENT', family='reduction')
args = dict(token_budget=100000, max_cards=2, counter=byte_counter(), audit_path=sys.argv[2])
c2 = retrieve(pool, 'C2', **args)
c3 = retrieve(pool, 'C3', seed=71, reference=c2, **args)
print(json.dumps([pool.pool_id, c3.receipt_id, c3.text, c3.token_count]))
"""
        results = []
        for order, hash_seed in (("abcd", "1"), ("dcba", "981")):
            output = subprocess.check_output(
                [sys.executable, "-B", "-c", script, order, str(self.log)],
                cwd=Path(__file__).resolve().parents[2],
                env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONDONTWRITEBYTECODE": "1"},
                text=True, encoding="utf-8", timeout=30)
            results.append(json.loads(output))
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
