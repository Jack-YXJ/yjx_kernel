"""Validate saved Scout evidence without SSH, GPU, model calls or file writes."""
import ast
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
audit = json.loads((ROOT / 'starmind_evidence_20261108.json').read_text(encoding='utf-8'))
sources = json.loads((ROOT / 'official_source_versions_20261108.json').read_text(encoding='utf-8'))
ast.parse((ROOT / 'read_starmind_evidence.py').read_text(encoding='utf-8'))

assert len(audit['tasks']) == len({t['task_id'] for t in audit['tasks']}) == 3
assert sum(t['budget']['total'] for t in audit['tasks']) == audit['total_confirmed_tokens'] == 31177484
assert sum(t['receipt_count'] for t in audit['tasks']) == audit['total_receipts'] == 399
expected = {
    'L1_P47': ('torch.sum', 156),
    'L1_P48': ('torch.mean', 104),
    'L1_P49': ('torch.max', 161),
}
for task in audit['tasks']:
    measured = task['measurement']['candidate']
    # Independently recompute the linkage, not just the collector's Boolean.
    hashes = {
        task['final_source']['sha256'],
        task['archived_candidate']['sha256'],
        task['last_record']['kernels']['candidate']['kernel_artifact_digest'].removeprefix('sha256:'),
        measured['candidate_sha256'],
    }
    assert len(hashes) == 1 and task['source_digest_matches_record']
    assert all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes)
    assert task['receipt_total_sum'] == task['budget']['total']
    assert task['receipt_models'] == {'deepseek-flash': task['receipt_count']}
    calls = [c for c in task['torch_calls'] if c['classification'] == 'operator_fallback']
    assert len(calls) == 1 and (calls[0]['operator'], calls[0]['line']) == expected[task['task_id']]
    context = {row['line']: row['text'] for row in task['fallback_context']}
    assert calls[0]['operator'] in context[calls[0]['line']]
    assert all(c['operator'] in {'torch.empty', 'torch.zeros', 'torch.full'}
               for c in task['torch_calls'] if c['classification'] == 'allocation_or_initialization')
    rows = task['abba_samples_summary']
    assert [r['revision'] for r in rows] == ['incumbent', 'candidate', 'candidate', 'incumbent']
    assert all(r['sample_count'] == 100 and r['correct']
               and r['correctness_passed'] == r['correctness_total'] == 5 for r in rows)
    latency = math.sqrt(rows[1]['sample_mean_ms'] * rows[2]['sample_mean_ms']) * 1000
    assert math.isclose(latency, measured['latency_us_geomean'], rel_tol=1e-12)
    assert math.isclose(measured['reference_runtime_stats']['mean'] * 1000 / latency,
                        measured['speedup_vs_ref_geomean'], rel_tol=1e-12)
    assert len(task['journals']) == 3

assert len(sources['sources']) == 11 and len(sources['repositories']) == 7
for item in sources['sources']:
    assert re.fullmatch('[0-9a-f]{64}', item['sha256'])
    assert re.fullmatch('[0-9a-f]{40}', item['commit'])
    assert '/' + item['commit'] + '/' in item['url']

tokenizer = json.loads((ROOT / 'gpt-6.1-sol_tokenizer_sources_20261108.json').read_text(encoding='utf-8'))
assert tokenizer['target_model'] == 'gpt-6.1-sol'
assert len(tokenizer['mapping_checks']) == 2
assert all(row['exact_mapping'] is None and row['matching_prefixes'] == []
           for row in tokenizer['mapping_checks'])
assert len({row['sha256'] for row in tokenizer['mapping_checks']}) == 1
assert tokenizer['codex_model_catalog']['tokenizer_named_fields'] == []
assert tokenizer['model_calls'] == tokenizer['authentication_reads'] == tokenizer['tokenizer_vocabulary_downloads'] == 0

for file in (ROOT.parent / '02_队友进展.md', *ROOT.glob('*.md')):
    for dest in re.findall(r'\]\(([^)]+)\)', file.read_text(encoding='utf-8')):
        if '://' in dest or dest.startswith('#'):
            continue
        target = (file.parent / dest.split('#', 1)[0]).resolve()
        assert target.exists(), str(target)

print(json.dumps({
    'status': 'PASS', 'collector_syntax': 'PASS',
    'source_hash_linkage': '3/3, four matching digests each',
    'fallback_line_and_type': '3/3',
    'abba_record_consistency': '12/12 measurements; 100 samples and 5/5 correctness each',
    'usage_totals': '31177484 totalTokens / 399 receipts',
    'upstream_source_metadata': '11 pinned files / 7 repositories',
    'tokenizer_mapping_evidence': 'two inspected official maps lack the model; actual token equality unresolved',
    'local_document_links': 'PASS', 'gpu_tests': 0, 'paid_model_requests': 0,
    'scope': 'Internal consistency of saved evidence; not independent GPU validation.',
}, ensure_ascii=False))
