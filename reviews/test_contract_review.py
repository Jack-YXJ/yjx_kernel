"""Independent CPU regression tests; all numbers/texts below are test fixtures.

No GPU/LLM, no candidate execution, no benchmark claims, no filesystem writes.
Audit I/O is intercepted in memory; persistence/provider tokenization is untested.
Run from yjx_kernel: python -B reviews/test_contract_review.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODULES = ('memory/schema.py', 'memory/store.py', 'memory/retrieval.py',
           'harness/metrics.py', 'harness/static_check.py', 'harness/cost.py',
           'harness/contract.py', 'harness/contract.json', 'reviews/test_contract_review.py')
IMPORT_HASHES = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in MODULES}
from memory import FrozenError, MemoryStore, TokenCounter, make_record, prepare_pool, retrieve
from memory import retrieval
from harness.contract import EvidenceError, load_contract, make_plan
from harness.cost import Price
from harness.metrics import aggregate
from harness.static_check import scan

def hashes():
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in MODULES}


def failure(ident, sources, *, version=1, lineage=None, family='reduction', lesson='fixture'):
    return make_record(ident, version=version, source_task_ids=sources,
                       lineage=[] if lineage is None else lineage, family=family,
                       outcome='failure', failure={'reason': 'synthetic unit fixture', 'lesson': lesson})


def row(speedup, valid=True):
    return {'task_id': 'fixture', 'contract_sha256': 'unit-fixture-only',
            'kind': 'candidate', 'reference_valid': True,
            'status': 'passed' if valid else 'candidate_failed',
            'valid': valid, 'speedup': {'eager': speedup, 'compile': speedup}}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        # This is deliberately not a model tokenizer and is never used as evidence of one.
        self.counter = TokenCounter('unit-fixture-character-counter-NOT-model-tokenizer', len)
        self.audit = []
        self.patch = patch.object(retrieval, '_append_audit',
                                  side_effect=lambda path, event: self.audit.append(event))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def pool(self, rows, current='current'):
        store = MemoryStore()
        for item in rows:
            store.add(item)
        return prepare_pool(store.snapshot(), current_task_id=current, family='reduction')

    def options(self):
        return {'counter': self.counter, 'audit_path': ROOT / 'reviews/not-written.jsonl',
                'token_budget': 100000, 'max_cards': 1}

    def test_mixed_evidence_ancestor_and_history_excluded(self):
        direct = failure('direct', ['A'])
        mixed = failure('mixed', ['A', 'B'])
        child = failure('child', ['B'], lineage=[{'record_id': 'direct', 'version': 1}])
        evidence = failure('evidence', ['B'])
        evidence['evidence'] = [{'evidence_id': 'ev', 'source_task_ids': ['A']}]
        renamed = failure('direct', ['B'], version=2)
        pool = self.pool([direct, mixed, child, evidence, renamed], current='A').to_dict()
        self.assertEqual(pool['eligible'], [])
        self.assertEqual(len(pool['excluded']), 4)
        self.assertTrue(all('current_task_source' in r['reasons'] for r in pool['excluded']))

    def test_unknown_sources_and_current_shape_stay_excluded(self):
        store = MemoryStore()
        for item in [failure('known', ['A']), failure('unknown', None), failure('empty', [])]:
            store.add(item)
        pool = prepare_pool(store.snapshot(), current_task_id='A', shape={'variant': 'new-shape'})
        self.assertEqual(pool.to_dict()['eligible'], [])

    def test_freeze_and_snapshot_detachment(self):
        store = MemoryStore()
        store.add(failure('a', ['A']))
        frozen = store.freeze()
        before = frozen.snapshot_id
        frozen.records()[0]['source_task_ids'].append('B')
        with self.assertRaises(FrozenError):
            store.add(failure('b', ['B']))
        with self.assertRaises(FrozenError):
            MemoryStore.from_snapshot(frozen).add(failure('b', ['B']))
        self.assertEqual(frozen.snapshot_id, before)
        self.assertEqual(frozen.records()[0]['source_task_ids'], ['A'])

    def test_c3_same_pool_and_exact_fixture_count(self):
        pool = self.pool([failure('a', ['A'])])
        c2 = retrieve(pool, 'C2', **self.options())
        c3 = retrieve(pool, 'C3', seed=17, reference=c2, **self.options())
        self.assertTrue(c3.ready)
        self.assertEqual(c2.token_count, c3.token_count)
        other = self.pool([failure('b', ['B'])])
        with self.assertRaises(ValueError):
            retrieve(other, 'C3', seed=17, reference=c2, **self.options())

    def test_c3_mismatch_is_not_silently_injected(self):
        pool = self.pool([failure('a', ['A'], lesson='long' * 100),
                          failure('b', ['B'], family='other')])
        c2 = retrieve(pool, 'C2', **self.options())
        # Search only a synthetic fixture's seed to exercise the rejected branch.
        # This is not an experimental randomization or permission to retry real C3 seeds.
        outcomes = [retrieve(pool, 'C3', seed=s, reference=c2, **self.options()) for s in range(8)]
        rejected = [out for out in outcomes if not out.ready]
        self.assertTrue(rejected)
        for out in rejected:
            self.assertEqual(out.text, '')
            with self.assertRaises(retrieval.TokenMatchError):
                out.require_ready()

    def test_actual_injection_must_equal_preparation(self):
        c2 = retrieve(self.pool([failure('a', ['A'])]), 'C2', **self.options())
        with self.assertRaises(ValueError):
            retrieval.record_injection(c2, actual_text=c2.text + 'changed', request_id='fixture')

    def test_gm_failure_one_is_not_fast_p_success(self):
        result = aggregate([row(2), row(.5), row(None, False)], thresholds=(0., .5, 1.))
        self.assertAlmostEqual(result['correctness_gated_geomean'], 1)
        self.assertAlmostEqual(result['success_rate'], 1 / 3)
        self.assertEqual(result['fast_p'], {'0.0': 2 / 3, '0.5': 1 / 3, '1.0': 1 / 3})

    def test_zero_success_unit_cost_undefined(self):
        result = aggregate([row(None, False)], totals={'calls': 2, 'cost_usd': 1})
        self.assertTrue(all(value is None for value in result['per_success'].values()))

    def test_empty_fast_p_is_missing_not_zero(self):
        self.assertTrue(all(value is None for value in aggregate([])['fast_p'].values()))

    def test_missing_measurement_not_converted_to_failure_one(self):
        self.assert_missing_not_scored(row(None, True))

    def assert_missing_not_scored(self, item):
        # Either an explicit error or an incomplete/undefined result meets the
        # requirement. Do not turn a preferred exception API into a hard rule.
        try:
            result = aggregate([item])
        except (ValueError, EvidenceError):
            return
        self.assertIs(result.get('complete'), False, result)
        self.assertEqual(result.get('missing_tasks'), 1, result)
        self.assertEqual(result.get('measured_tasks'), 0, result)
        self.assertIsNone(result['success_rate'])
        self.assertIsNone(result['correctness_gated_geomean'])
        self.assertTrue(all(value is None for value in result['fast_p'].values()), result)

    def test_pending_task_not_converted_to_measured_failure(self):
        pending = {'task_id': 'unrun', 'contract_sha256': 'unit-fixture-only', 'status': 'pending'}
        self.assert_missing_not_scored(pending)

    def test_builtin_shape_minmax_not_tensor_fallback(self):
        findings = scan('def launch_width(n: int):\n    return min(max(n, 1), 1024)\n')
        self.assertFalse(any(item['code'] == 'tensor_fallback' and item['severity'] == 'reject'
                             for item in findings), findings)

    def test_actual_torch_reduction_rejected(self):
        findings = scan('import torch\ndef forward(x):\n    return torch.sum(x, dim=1)\n')
        self.assertTrue(any(item['severity'] == 'reject' for item in findings))

    def test_price_maximum_and_round_up_units(self):
        price = Price('fixture', '1', '25', 'unit fixture not real pricing', 'fixture-date')
        self.assertEqual(price.charge(1000000, 1000000), 26 * 10**9)
        tiny = Price('fixture', '0.0000001', '0', 'unit fixture not real pricing', 'fixture-date')
        self.assertEqual(tiny.charge(1, 0), 1)

    def test_contract_input_counts_and_fresh_seeds(self):
        contract = load_contract()
        ref = next(iter(contract['input_rule']['references']))
        first = make_plan(contract, ref, 42, 0)
        fresh = make_plan(contract, ref, 42, 1)
        self.assertGreaterEqual(sum(case['kind'] == 'random_original' for case in first), 5)
        self.assertTrue(any(case['kind'] == 'boundary' for case in first))
        self.assertTrue(set(case['seed'] for case in first).isdisjoint(case['seed'] for case in fresh))
        with self.assertRaises(EvidenceError):
            make_plan(contract, 'unregistered-source-hash', 42, 0)


if __name__ == '__main__':
    started = datetime.now(timezone.utc).isoformat()
    before = IMPORT_HASHES
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ReviewTests))
    after = hashes()
    print(json.dumps({'cpu_unit_fixtures_only': True, 'started_at_utc': started,
                      'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                      'tests_run': result.testsRun,
                      'failures': [test.id() for test, _ in result.failures],
                      'errors': [test.id() for test, _ in result.errors],
                      'source_hashes': before, 'sources_unchanged': before == after}, indent=2))
    sys.exit(0 if result.wasSuccessful() and before == after else 1)
