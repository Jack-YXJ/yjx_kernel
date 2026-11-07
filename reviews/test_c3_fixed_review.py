"""Independent fixed-C3 CPU checks; no filesystem writes, GPU, or LLM calls.

Synthetic counters are explicitly NOT model tokenizers. Audit output is captured
in memory. This suite checks renderer behavior, not provider token compatibility.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODULES = ('memory/fixed_length.py', 'memory/retrieval.py', 'memory/schema.py',
           'memory/store.py', 'reviews/test_c3_fixed_review.py')
IMPORT_HASHES = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in MODULES}
from memory import (FixedLengthProtocol, FixedProtocolError, MemoryStore, TokenCounter,
                    TokenizerBinding, prepare_pool, preflight_fixed_pool, retrieve)
from memory import fixed_length, retrieval
from memory.schema import canonical, digest
from test_contract_review import failure

def hashes():
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in MODULES}


class FixedReviewTests(unittest.TestCase):
    def setUp(self):
        self.audit = []

        def capture(path, event):
            self.audit.append(event)
            return event

        for module in (retrieval, fixed_length):
            handle = patch.object(module, '_append_audit', side_effect=capture)
            handle.start()
            self.addCleanup(handle.stop)
        self.counter = TokenCounter('test-only/verifier-utf8-byte-counter',
                                    lambda text: len(text.encode('utf-8')))
        self.binding = TokenizerBinding(kind='test', tokenizer_revision='verifier-fixture-v1')
        self.protocol = FixedLengthProtocol(4096, 3000, max_field_chars=73)

    def pool(self, rows, family='reduction', current='CURRENT'):
        store = MemoryStore()
        for item in rows:
            store.add(item)
        return prepare_pool(store.freeze(), current_task_id=current, family=family)

    def call(self, pool, condition='C2', **kwargs):
        options = {'mode': 'fixed', 'protocol': self.protocol, 'token_budget': 4096,
                   'max_cards': 1, 'counter': self.counter, 'tokenizer_binding': self.binding,
                   'audit_path': ROOT / 'reviews/not-written-fixed.jsonl'}
        options.update(kwargs)
        return retrieve(pool, condition, **options)

    def test_unequal_cards_match_without_resampling_or_c2_text_borrowing(self):
        pool = self.pool([failure('A', ['a'], lesson='ONLY_A_CONTENT' * 70),
                          failure('B', ['b'], family='matmul', lesson='B短内容🙂' * 300),
                          failure('C', ['c'], family='softmax', lesson='c')])
        c2 = self.call(pool)
        saw_other = False
        for seed in (0, 1, 7, 17):
            c3 = self.call(pool, 'C3', reference=c2, seed=seed)
            expected = sorted(pool.to_dict()['eligible_records'], key=lambda record: (
                digest(canonical([retrieval.RANDOM_VERSION, seed, record['record_id'], record['version']])),
                (record['record_id'], record['version'])))[0]['record_id']
            self.assertEqual(c3.audit['prepared_records'][0]['record_id'], expected)
            self.assertEqual(c3.audit['selection_passes'], 1)
            self.assertEqual(c3.audit['seed'], seed)
            self.assertEqual(self.counter.count(c2.text), 4096)
            self.assertEqual(self.counter.count(c3.text), 4096)
            self.assertTrue(set(c3.audit['padding']['text']) <= set(' \t\n.~_-'))
            if expected != 'A':
                saw_other = True
                self.assertNotIn('ONLY_A_CONTENT', c3.text)
        self.assertTrue(saw_other)

    def test_no_relevant_c2_means_both_zero(self):
        pool = self.pool([failure('B', ['b'], family='matmul')])
        c2 = self.call(pool)
        c3 = self.call(pool, 'C3', reference=c2, seed=17)
        for value in (c2, c3):
            self.assertEqual(value.text, '')
            self.assertEqual(value.token_count, 0)
            self.assertEqual(value.audit['padding']['text'], '')

    def test_unicode_prefix_marks_truncation_and_preserves_applicability(self):
        record = failure('A', ['a'], lesson='教训🙂e\u0301边界' * 100)
        record['prerequisites'] = ['dtype=float32', 'contiguous', '不能省略边界']
        record['shape_scope']['dimension_ranges'] = {'R': {'min': 1, 'max': 257}}
        result = self.call(self.pool([record]))
        retained = result.audit['retained_cards'][0]
        self.assertEqual(retained['applicability']['prerequisites'], record['prerequisites'])
        self.assertEqual(retained['applicability']['shape_scope'], record['shape_scope'])
        change = next(item for item in result.audit['field_transformations']
                      if item['field'] == 'failure.lesson')
        self.assertTrue(change['truncated'])
        self.assertTrue(record['failure']['lesson'].startswith(change['retained_text']))
        self.assertEqual(result.text, result.text.encode('utf-8').decode('utf-8'))

    def test_nonadditive_padding_boundary_recount(self):
        counter = TokenCounter('test-only/verifier-newline-period-merge',
                               lambda text: len(text.encode('utf-8')) - text.count('\n.'))
        protocol = FixedLengthProtocol(4096, 3000, padding_atoms=('.',), padding_tails=('',))
        pool = self.pool([failure('A', ['a'], lesson='A' * 300),
                          failure('B', ['b'], lesson='不同长度' * 80)])
        c2 = self.call(pool, counter=counter, protocol=protocol)
        c3 = self.call(pool, 'C3', counter=counter, protocol=protocol, reference=c2, seed=17)
        for result in (c2, c3):
            padding = result.audit['padding']
            self.assertEqual(counter.count(result.text), 4096)
            self.assertEqual(padding['standalone_token_count'], counter.count(padding['text']))
            self.assertEqual(padding['token_delta'], 4096 - counter.count(result.audit['candidate_text']))
            self.assertEqual(padding['boundary_merge_delta'], -1)

    def test_tiny_budget_is_protocol_error_not_fake_candidate_failure(self):
        with self.assertRaises(FixedProtocolError):
            self.call(self.pool([failure('A', ['a'])]), protocol=FixedLengthProtocol(8, 4))
        event = self.audit[-1]
        self.assertEqual(event['event'], 'preparation_failed')
        self.assertEqual(event['selection_passes'], 1)
        self.assertIsNone(event['token_count'])
        self.assertFalse(event['ready'])
        self.assertNotIn('speedup', event)

    def test_model_gate_rejects_fixture_binding(self):
        result = self.call(self.pool([failure('A', ['a'])]))
        self.assertFalse(result.audit['tokenizer_binding']['model_match_verified'])
        with self.assertRaises(ValueError):
            result.require_model_ready('gpt-6.1-sol')

    def test_registered_counter_does_not_claim_model_or_provider_equality(self):
        # Attestation-interface fixture only; this does not register a real model codec.
        binding = TokenizerBinding(kind='registered', tokenizer_revision='unit-fixture-v1',
                                   tokenizer_source='unit-test-only/counter-registration')
        result = self.call(self.pool([failure('A', ['a'])]), tokenizer_binding=binding)
        self.assertEqual(result.require_registered_ready(self.counter.tokenizer_id), result.text)
        self.assertFalse(result.audit['count_exact_for_model'])
        self.assertFalse(result.audit['tokenizer_binding']['model_match_verified'])
        self.assertFalse(result.audit['provider_input_token_equality_verified'])
        self.assertIsNone(result.audit['provider_input_token_count'])
        with self.assertRaises(ValueError):
            result.require_model_ready('gpt-6.1-sol')
        with self.assertRaises(ValueError):
            result.require_registered_ready('different-counter')
        with self.assertRaises(ValueError):
            TokenizerBinding(kind='registered')

    def test_preflight_checks_long_unrelated_header_without_removing_card(self):
        long = failure('B', ['b'], family='matmul')
        long['prerequisites'] = ['FULL_CONDITION' * 500]
        pool = self.pool([failure('A', ['a']), long])
        before = pool.pool_id
        report = preflight_fixed_pool(pool, protocol=self.protocol, counter=self.counter, max_cards=1)
        self.assertTrue(report['coverage_complete'])
        self.assertEqual(report['ordered_selections_checked'], 2)
        self.assertFalse(report['all_headers_fit'])
        self.assertEqual(pool.pool_id, before)
        self.assertEqual(len(pool.to_dict()['eligible_records']), 2)

    def test_fixed_mode_preserves_mixed_source_exclusion_and_actual_text_receipt(self):
        pool = self.pool([failure('OWN', ['CURRENT']), failure('MIX', ['CURRENT', 'other']),
                          failure('SAFE', ['safe'])])
        c2 = self.call(pool)
        c3 = self.call(pool, 'C3', reference=c2, seed=17)
        self.assertEqual([row['record_id'] for row in c3.audit['prepared_records']], ['SAFE'])
        with self.assertRaises(ValueError):
            retrieval.record_injection(c3, actual_text=c3.text + 'changed', request_id='fixture')
        receipt = retrieval.record_injection(c3, actual_text=c3.text, request_id='fixture')
        self.assertEqual(receipt['actual_token_count'], 4096)

    def test_changed_protocol_cannot_reuse_c2_receipt(self):
        pool = self.pool([failure('A', ['a'])])
        c2 = self.call(pool)
        with self.assertRaises(ValueError):
            self.call(pool, 'C3', reference=c2, seed=17,
                      protocol=FixedLengthProtocol(4096, 3000, max_field_chars=71))


if __name__ == '__main__':
    started = datetime.now(timezone.utc).isoformat()
    before = IMPORT_HASHES
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(FixedReviewTests))
    after = hashes()
    print(json.dumps({'cpu_fixtures_only': True, 'model_match_verified': False,
                      'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                      'tests_run': result.testsRun, 'failures': [test.id() for test, _ in result.failures],
                      'errors': [test.id() for test, _ in result.errors], 'source_hashes': before,
                      'sources_unchanged': before == after}, indent=2))
    sys.exit(0 if result.wasSuccessful() and before == after else 1)
