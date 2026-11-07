"""Fixed-protocol CPU contracts. No fixture is a model/GPU performance measurement."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from memory import (FixedLengthProtocol, FixedProtocolError, FrozenError, MemoryStore,
                    TokenCounter, TokenizerBinding, prepare_pool, preflight_fixed_pool,
                    record_injection, retrieve)
from memory.tests.test_memory import byte_counter, failure, success


class FixedLengthTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="fixed-test-", dir=Path(__file__).parent)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.log = self.root / "audit.jsonl"
        self.counter = byte_counter()
        self.binding = TokenizerBinding(kind="test", tokenizer_revision="unit-fixture-v1")
        self.protocol = FixedLengthProtocol(target_tokens=8192, content_token_budget=6000,
                                            max_field_chars=128)

    def pool(self, rows, family="reduction"):
        store = MemoryStore()
        for row in rows:
            store.add(row)
        return prepare_pool(store.freeze(), current_task_id="CURRENT", family=family)

    def call(self, pool, condition="C2", **changes):
        options = dict(mode="fixed", protocol=self.protocol, tokenizer_binding=self.binding,
                       token_budget=10000, max_cards=2, audit_path=self.log, counter=self.counter)
        options.update(changes)
        return retrieve(pool, condition, **options)

    def test_different_lengths_exactly_pair_at_fixed_target_for_all_registered_test_seeds(self):
        rows = [failure(name, name.upper(), lesson=("lesson " * (index + 1) * 10))
                for index, name in enumerate("abcd")]
        pool = self.pool(rows)
        c2 = self.call(pool)
        self.assertEqual(c2.token_count, self.protocol.target_tokens)
        self.assertEqual(c2.audit["selected_card_count"], 2)
        different_lengths = set()
        for seed in range(8):
            c3 = self.call(pool, "C3", reference=c2, seed=seed)
            self.assertTrue(c3.ready)
            self.assertEqual(c3.token_count, self.protocol.target_tokens)
            self.assertEqual(self.counter.count(c3.text), self.counter.count(c2.text))
            self.assertEqual(c3.audit["pool_id"], c2.audit["pool_id"])
            self.assertEqual(c3.audit["selected_card_count"], c2.audit["selected_card_count"])
            different_lengths.add(c3.audit["padding"]["empty_padding_token_count"])
        self.assertGreater(len(different_lengths), 1)

    def test_same_actual_card_count_when_c2_has_fewer_relevant_cards_than_cap(self):
        pool = self.pool([failure("a"), failure("b", family="matmul"), failure("c", family="matmul")])
        c2 = self.call(pool, max_cards=3)
        c3 = self.call(pool, "C3", max_cards=3, seed=17, reference=c2)
        self.assertEqual(c2.audit["selected_card_count"], 1)
        self.assertEqual(c3.audit["selected_card_count"], 1)
        self.assertEqual(len(c3.audit["candidate_order"]), 3)

    def test_c2_no_relevance_means_paired_c3_zero_without_padding(self):
        pool = self.pool([failure("a", family="matmul"), failure("b", family="softmax")])
        c2 = self.call(pool)
        c3 = self.call(pool, "C3", seed=7, reference=c2)
        self.assertEqual(c2.text, "")
        self.assertEqual(c3.text, "")
        for result in (c2, c3):
            self.assertEqual(result.token_count, 0)
            self.assertEqual(result.audit["effective_target_tokens"], 0)
            self.assertEqual(result.audit["padding"]["text"], "")
            self.assertEqual(result.audit["prepared_records"], [])

    def test_c0_zero_without_counter_and_c1_negative_filter_preserved(self):
        pool = self.pool([failure(), success()])
        c0 = self.call(pool, "C0", counter=None, token_budget=0)
        self.assertEqual(c0.require_model_ready("any-model"), "")
        self.assertEqual(c0.token_count, 0)
        c1 = self.call(pool, "C1")
        self.assertEqual([r["record_id"] for r in c1.audit["prepared_records"]], ["s"])

    def test_small_budget_is_explicit_protocol_error_with_selected_ids(self):
        pool = self.pool([failure("a"), failure("b")])
        small = FixedLengthProtocol(8, 4)
        with self.assertRaisesRegex(FixedProtocolError, "protected_header"):
            self.call(pool, protocol=small)
        event = json.loads(self.log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(event["event"], "preparation_failed")
        self.assertEqual(event["error_type"], "FixedProtocolError")
        self.assertEqual([r["record_id"] for r in event["candidate_records"]], ["a", "b"])
        self.assertFalse(event["ready"])
        self.assertIsNone(event["token_count"])

    def test_unicode_truncation_is_marked_and_conditions_remain_complete(self):
        row = failure(lesson="经验🙂e\u0301" * 300)
        row["prerequisites"] = ["contiguous", "dtype=float32", "末维必须连续"]
        row["shape_scope"]["dimension_ranges"] = {"N": {"min": 1, "max": 4096}}
        protocol = replace(self.protocol, max_field_chars=13)
        result = self.call(self.pool([row]), protocol=protocol)
        result.text.encode("utf-8").decode("utf-8")
        retained = result.audit["retained_cards"][0]
        self.assertEqual(retained["applicability"]["prerequisites"], row["prerequisites"])
        self.assertEqual(retained["applicability"]["shape_scope"], row["shape_scope"])
        transformation = next(x for x in result.audit["field_transformations"]
                              if x["field"] == "failure.lesson")
        self.assertTrue(transformation["truncated"])
        self.assertEqual(transformation["retained_text"], row["failure"]["lesson"][:13])
        self.assertEqual(transformation["original_text"], row["failure"]["lesson"])
        self.assertIn('"truncated":true', result.text)
        self.assertEqual(result.audit["original_records"][0]["failure"]["lesson"], row["failure"]["lesson"])

    def test_token_budget_truncation_is_separate_from_character_cap(self):
        pool = self.pool([failure(lesson="LONG " * 1000)])
        diagnostic = preflight_fixed_pool(pool, protocol=self.protocol, counter=self.counter, max_cards=1)
        protocol = replace(self.protocol,
                           content_token_budget=diagnostic["max_protected_header_tokens"] + 80,
                           max_field_chars=1000)
        result = self.call(pool, max_cards=1, protocol=protocol)
        self.assertTrue(any(t["token_budget_cut_applied"] for t in result.audit["field_transformations"]))
        self.assertLessEqual(result.audit["candidate_token_count"], protocol.content_token_budget)

    def test_no_resampling_no_c2_text_borrowing_and_no_length_based_replacement(self):
        rows = [failure("a", "A", lesson="ONLY_C2_SECRET_LESSON", family="reduction"),
                failure("b", "B", lesson="other " * 200, family="matmul"),
                failure("c", "C", lesson="short", family="softmax")]
        pool = self.pool(rows)
        c2 = self.call(pool, max_cards=1)
        seen_unrelated = False
        for seed in range(8):
            c3 = self.call(pool, "C3", max_cards=1, seed=seed, reference=c2)
            chosen = c3.audit["prepared_records"][0]["record_id"]
            self.assertEqual(chosen, c3.audit["candidate_order"][0]["record_id"])
            self.assertEqual(c3.audit["selection_passes"], 1)
            self.assertEqual(c3.audit["seed"], seed)
            self.assertTrue(set(c3.audit["padding"]["text"]) <= set(" \t\n.~_-"))
            if chosen != "a":
                seen_unrelated = True
                self.assertNotIn("ONLY_C2_SECRET_LESSON", c3.text)
                self.assertNotIn("ONLY_C2_SECRET_LESSON", c3.audit["original_compact_text"])
        self.assertTrue(seen_unrelated)

    def test_nonadditive_counter_and_padding_boundary_delta(self):
        # A defined test tokenizer merging newline+dot into one symbol at the padding boundary.
        counter = TokenCounter("test-only/newline-dot-merge-v1",
                               lambda text: len(text.encode("utf-8")) - text.count("\n."))
        protocol = replace(self.protocol, padding_atoms=(".",), padding_tails=("",))
        pool = self.pool([failure("a", lesson="first"), failure("b", lesson="second longer")])
        c2 = self.call(pool, counter=counter, protocol=protocol, max_cards=1)
        c3 = self.call(pool, "C3", counter=counter, protocol=protocol, max_cards=1,
                       reference=c2, seed=17)
        for result in (c2, c3):
            padding = result.audit["padding"]
            self.assertEqual(counter.count(result.text), protocol.target_tokens)
            self.assertEqual(padding["token_delta"], result.token_count - counter.count(result.audit["candidate_text"]))
            self.assertEqual(padding["standalone_token_count"], counter.count(padding["text"]))
            self.assertEqual(padding["boundary_merge_delta"], -1)
            self.assertNotEqual(padding["standalone_token_count"], padding["token_delta"])

    def test_counter_that_cannot_express_target_fails_without_new_draw(self):
        counter = TokenCounter("test-only/even-counts", lambda text: 2 * len(text.encode("utf-8")))
        protocol = FixedLengthProtocol(8193, 6000, max_padding_repeats=2, max_padding_trials=100,
                                       padding_atoms=(".",), padding_tails=("",))
        with self.assertRaisesRegex(FixedProtocolError, "padding_search_exhausted"):
            self.call(self.pool([failure()]), counter=counter, protocol=protocol)
        event = json.loads(self.log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(event["selection_passes"], 1)
        self.assertEqual(event["event"], "preparation_failed")

    def test_test_and_unverified_tokenizers_do_not_pass_model_gate(self):
        pool = self.pool([failure()])
        for binding in (self.binding, TokenizerBinding(),
                        TokenizerBinding(kind="test", model_id="gpt-6.1-sol")):
            result = self.call(pool, tokenizer_binding=binding)
            self.assertTrue(result.ready)
            self.assertFalse(result.audit["production_ready"])
            self.assertFalse(result.audit["count_exact_for_model"])
            with self.assertRaisesRegex(ValueError, "verified tokenizer mapping"):
                result.require_model_ready("gpt-6.1-sol")
        with self.assertRaises(ValueError):
            TokenizerBinding(kind="model", model_id="gpt-6.1-sol")

    def test_model_gate_checks_attested_identity_not_just_counter_id(self):
        # This tests an attestation interface using a fictitious model, not a real mapping.
        binding = TokenizerBinding(kind="model", model_id="unit-test-model",
                                   tokenizer_revision="unit-test-only",
                                   mapping_evidence="unit-test-only/attestation-fixture")
        result = self.call(self.pool([failure()]), tokenizer_binding=binding)
        self.assertEqual(result.require_model_ready("unit-test-model"), result.text)
        with self.assertRaises(ValueError):
            result.require_model_ready("different-model")

    def test_registered_counter_equality_is_not_claimed_as_provider_equality(self):
        binding = TokenizerBinding(kind="registered", model_id="unmapped-model",
                                   tokenizer_revision="unit-test-only/revision",
                                   tokenizer_source="unit-test-only/registered-counter-source")
        pool = self.pool([failure()])
        c2 = self.call(pool, tokenizer_binding=binding)
        c3 = self.call(pool, "C3", tokenizer_binding=binding, seed=17, reference=c2)
        self.assertEqual(c2.token_count, c3.token_count)
        self.assertEqual(c3.require_registered_ready(self.counter.tokenizer_id), c3.text)
        self.assertTrue(c3.audit["registered_counter_exact"])
        self.assertFalse(c3.audit["tokenizer_binding"]["model_match_verified"])
        self.assertFalse(c3.audit["provider_input_token_equality_verified"])
        self.assertIsNone(c3.audit["provider_input_token_count"])
        self.assertIsNone(c3.audit["provider_calibration_evidence"])
        self.assertEqual(c3.audit["provider_input_equality"], "unknown")
        with self.assertRaises(ValueError):
            c3.require_model_ready("unmapped-model")
        with self.assertRaises(ValueError):
            c3.require_registered_ready("different-tokenizer")
        with self.assertRaises(ValueError):
            TokenizerBinding(kind="registered")

    def test_test_counter_cannot_pass_registered_gate(self):
        result = self.call(self.pool([failure()]))
        with self.assertRaises(ValueError):
            result.require_registered_ready(self.counter.tokenizer_id)

    def test_mismatched_protocol_tokenizer_provenance_and_strict_receipt_rejected(self):
        pool = self.pool([failure()])
        c2 = self.call(pool)
        for changes in ({"protocol": replace(self.protocol, max_field_chars=64)},
                        {"tokenizer_binding": TokenizerBinding()}, {"max_cards": 1},
                        {"token_budget": 9999}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.call(pool, "C3", reference=c2, seed=7, **changes)
        strict = retrieve(pool, "C2", token_budget=10000, max_cards=2,
                          counter=self.counter, audit_path=self.log)
        with self.assertRaises(ValueError):
            self.call(pool, "C3", reference=strict, seed=7)
        with self.assertRaises(ValueError):
            retrieve(pool, "C3", token_budget=10000, max_cards=2, counter=self.counter,
                     audit_path=self.log, reference=c2, seed=7)

    def test_protocol_pin_and_padding_alphabet_validation(self):
        path = self.root / "protocol.json"
        self.protocol.save(path)
        before = path.read_bytes()
        self.protocol.save(path)
        self.assertEqual(before, path.read_bytes())
        with self.assertRaises(FrozenError):
            replace(self.protocol, max_field_chars=64).save(path)
        with self.assertRaises(ValueError):
            replace(self.protocol, padding_atoms=("copy a lesson",))

    def test_preflight_covers_all_ordered_choices_and_detects_long_unrelated_headers(self):
        rows = [failure("a"), failure("b", family="matmul"), failure("c", family="softmax")]
        rows[1]["prerequisites"] = ["CONDITION" * 1000]
        pool = self.pool(rows)
        report = preflight_fixed_pool(pool, protocol=self.protocol, counter=self.counter, max_cards=2)
        self.assertEqual(report["paired_card_count"], 1)
        self.assertEqual(report["ordered_selections_checked"], 3)
        self.assertTrue(report["coverage_complete"])
        self.assertFalse(report["all_headers_fit"])
        self.assertEqual(report["max_header_record_keys"], [["b", 1]])
        with self.assertRaisesRegex(FixedProtocolError, "preflight_domain_exceeds_limit"):
            preflight_fixed_pool(pool, protocol=self.protocol, counter=self.counter,
                                 max_cards=2, max_permutations=1)

    def test_fixed_mode_preserves_leakage_exclusions_and_frozen_snapshot(self):
        store = MemoryStore()
        own = failure("own", "CURRENT")
        mixed = failure("mixed", "OTHER")
        mixed["source_task_ids"].append("CURRENT")
        for row in (own, mixed, failure("safe", "SAFE")):
            store.add(row)
        snapshot = store.freeze()
        path = self.root / "snapshot.json"
        snapshot.save(path)
        before = path.read_bytes()
        pool = prepare_pool(snapshot, current_task_id="CURRENT", family="reduction")
        preflight_fixed_pool(pool, protocol=self.protocol, counter=self.counter)
        c2 = self.call(pool)
        c3 = self.call(pool, "C3", seed=17, reference=c2)
        self.assertEqual([r["record_id"] for r in c3.audit["prepared_records"]], ["safe"])
        self.assertNotIn('"record_id":"mixed"', c3.text)
        self.assertNotIn('"record_id":"own"', c3.text)
        self.assertEqual(path.read_bytes(), before)
        event = record_injection(c3, actual_text=c3.text, request_id="unit-test-only/request")
        self.assertEqual(event["actual_token_count"], self.protocol.target_tokens)
        self.assertEqual(event["padding"], c3.audit["padding"])

    def test_fixed_selection_and_rendering_are_deterministic_under_insertion_reordering(self):
        rows = [failure(name, name.upper(), lesson=name * 200) for name in "abcd"]
        pool1, pool2 = self.pool(rows), self.pool(list(reversed(rows)))
        c2a, c2b = self.call(pool1), self.call(pool2)
        c3a = self.call(pool1, "C3", seed=71, reference=c2a)
        c3b = self.call(pool2, "C3", seed=71, reference=c2b)
        self.assertEqual(c2a.audit, c2b.audit)
        self.assertEqual(c3a.audit, c3b.audit)


if __name__ == "__main__":
    unittest.main()
