"""Audit remaining cells and combine them with the immutable prior recovery report."""
import collections
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/weiruiyang2024/yjx_kernel').resolve()
OUT = ROOT / 'results/completion_20261109'
OLD = ROOT / 'results/rerun_20261109_recovery'
sys.path.insert(0, str(ROOT))
from harness.task_registry import build_contract
from scripts.audit_matrix_artifacts import check_selected
from scripts.completion_batch_check_20261109 import resource_issues


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(path)


def text_number(value):
    return '—' if value is None else f'{value:.4f}×'


def main():
    os.environ['TIKTOKEN_CACHE_DIR'] = str(ROOT / '.cache/tiktoken')
    import tiktoken
    counter = tiktoken.get_encoding('o200k_base')
    setup, historical = read(OUT / 'setup.json'), read(OLD / 'combined-summary.json')
    retry_path = OUT / 'retries/setup.json'
    retry_setup = read(retry_path) if retry_path.is_file() else {'tasks': [], 'preserved_interrupted_attempts': []}
    resource_setups = [read(path) for path in sorted((OUT / 'retries').glob('resource-setup-*.json'))]
    attempt_specs = setup['tasks'] + retry_setup['tasks'] + [task for group in resource_setups for task in group['tasks']]
    require(historical['effective_completed_task_identities'] == 57, 'Prior completed count changed')
    require(digest(OLD / 'SHA256SUMS') == setup['prior_archive_manifest_sha256'], 'Prior archive manifest changed')
    verified_old = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=OLD,
                                  capture_output=True, text=True)
    require(verified_old.returncode == 0, 'Prior archive integrity check failed')
    preservation_errors, all_prior_ids = [], set()
    for item in setup['prior_budget_hashes']:
        path = Path(item['budget'])
        if not path.is_file() or digest(path) != item['sha256']:
            preservation_errors.append(item['run_id'])
            continue
        for receipt in read(path).get('receipts', []):
            ident = receipt.get('bridge_request_id')
            if ident:
                require(ident not in all_prior_ids, 'Duplicate prior bridge receipt')
                all_prior_ids.add(ident)
    for order, ref in setup['references'].items():
        if (digest(Path(ref['source_store']) / 'state.json') != ref['state_sha256']
                or digest(Path(ref['snapshot'])) != ref['snapshot_sha256']
                or digest(Path(ref['paired_receipt'])) != ref['paired_receipt_sha256']):
            preservation_errors.append('source_store_or_receipt_' + order)
    for ref in read(OLD / 'setup.json')['copies']:
        source = Path(ref['source'])
        state = read(source / 'state.json')
        snapshot = (source / state['active_snapshot_path']).resolve(strict=True)
        if (not snapshot.is_relative_to(source.resolve())
                or digest(source / 'state.json') != ref['state_sha256']
                or digest(snapshot) != ref['snapshot_file_sha256']):
            preservation_errors.append('historical_store_' + ref['name'])
    for old in retry_setup['preserved_interrupted_attempts']:
        budget_path = Path(old['budget'])
        if (digest(budget_path) != old['budget_sha256'] or
                digest(budget_path.parent / 'result.json') != old['result_sha256']):
            preservation_errors.append('interrupted_attempt_' + old['run_id'])
    for old in (item for group in resource_setups for item in group['preserved_attempts']):
        budget_path = Path(old['budget'])
        if (digest(budget_path) != old['budget_sha256'] or
                digest(budget_path.parent / 'result.json') != old['result_sha256']):
            preservation_errors.append('resource_affected_attempt_' + old['run_id'])

    with (OLD / 'combined-experiments.csv').open(encoding='utf-8-sig', newline='') as stream:
        old_rows = list(csv.DictReader(stream))
    columns = list(old_rows[0])
    rows, errors, requests = [], [], []
    seen = set(all_prior_ids)
    numeric = read(OUT / 'tensor-recheck.json') if (OUT / 'tensor-recheck.json').is_file() else None
    tensor_by_id = {r['run_id']: r for r in numeric['tasks']} if numeric else {}

    for spec in attempt_specs:
        directory = Path(spec['run_directory'])
        job_path = ROOT / 'runs/jobs' / spec['job_id'] / 'state.json'
        job = read(job_path) if job_path.exists() else {}
        result_path, budget_path = directory / 'result.json', directory / 'budget.json'
        result = read(result_path) if result_path.exists() else {}
        budget = read(budget_path) if budget_path.exists() else {}
        state = result.get('status', job.get('status', 'not_started'))
        item = dict(spec, job_status=job.get('status', 'not_started'), result_status=state,
                    known_tokens=budget.get('total', 0), unknown_usage=budget.get('unknown'),
                    inflight=bool(budget.get('inflight')), settled_calls=0, unknown_calls=0,
                    candidate_verified=False, audit_complete=False)
        task_errors = []
        try:
            total = 0
            for receipt in budget.get('receipts', []):
                usage = receipt.get('usage')
                if usage is None:
                    item['unknown_calls'] += 1
                    continue
                require(usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens'], 'usage sum mismatch')
                bridge_id = receipt['bridge_request_id']
                require(bridge_id.startswith('chatcmpl-req_') and bridge_id not in seen, 'duplicate or invalid bridge receipt')
                seen.add(bridge_id)
                total += usage['total_tokens']
                item['settled_calls'] += 1
                requests.append({'run_id': spec['run_id'], 'request_id': bridge_id.removeprefix('chatcmpl-'),
                                 'request_sha256': receipt['request_sha256'], 'usage': usage})
            if budget:
                require(total == budget['total'], 'ledger total mismatch')
            if state == 'completed':
                require(job.get('status') == 'completed' and job.get('returncode') == 0, 'job wrapper incomplete')
                require(result.get('episodes') == 3 and len(result.get('attempts', [])) == 3, 'not three episodes')
                require(budget['limit'] == 512000 and not budget['unknown'] and not budget['inflight']
                        and not budget['overshoot'] and item['unknown_calls'] == 0, 'unsettled or exceeded budget')
                manifest = read(directory / 'manifest.json')
                meta = manifest['metadata']
                require(meta['run_id'] == spec['run_id'] and meta['task_id'] == spec['task_id']
                        and meta['condition'] == spec['condition'] and meta['order'] == spec['order'], 'metadata mismatch')
                require(meta['model'] == 'gpt-6.1-sol' and meta['model_parameters'] ==
                        {'reasoning_effort': 'high', 'service_tier': 'default'}, 'model configuration mismatch')
                require(read(directory / 'contract.json') == build_contract(spec['task_id'], 'final'), 'contract mismatch')
                store = read(Path(spec['store']) / 'state.json')
                receipt = read(directory / 'paired-receipt.json')
                audit = receipt['injection_audit']
                require(store['frozen'] and store['active_snapshot_id'] == spec['snapshot_id'], 'store snapshot mismatch')
                store_snapshot = (Path(spec['store']) / store['active_snapshot_path']).resolve(strict=True)
                require(store_snapshot.is_relative_to(Path(spec['store']).resolve()) and
                        digest(store_snapshot) == setup['references'][spec['order'][-1]]['snapshot_sha256'],
                        'copied snapshot file mismatch')
                require(receipt['snapshot_id'] == spec['snapshot_id'] and receipt['task_id'] == spec['task_id']
                        and receipt['order'] == spec['order'], 'retrieval receipt mismatch')
                require(audit['condition'] == spec['condition'] and audit['max_cards'] == spec['top_k']
                        and audit['query']['current_task_id'] == spec['task_id'], 'retrieval settings mismatch')
                injection_text = (directory / 'experience_injected.md').read_text(encoding='utf-8')
                require(injection_text == audit['injection_text'] and
                        hashlib.sha256(injection_text.encode('utf-8')).hexdigest() == audit['injection_sha256'] and
                        len(counter.encode(injection_text)) == audit['token_count'], 'injection text or local token count mismatch')
                events = [json.loads(line) for line in (directory / 'retrieval.jsonl').read_text(encoding='utf-8').splitlines()]
                prepared = [event for event in events if event.get('event') == 'prepared']
                injected = [event for event in events if event.get('event') == 'injected']
                require(len(prepared) == 1 and prepared[0]['injection_sha256'] == audit['injection_sha256'],
                        'prepared injection event mismatch')
                receipt_ids = {r['id'] for r in budget['receipts'] if r.get('usage') is not None}
                require(len(injected) == (3 if injection_text else 0), 'unexpected actual injection event count')
                require(len({event['request_id'] for event in injected}) == len(injected) and
                        all(event['request_id'] in receipt_ids and
                            event['injection_sha256'] == audit['injection_sha256'] and
                            event['actual_token_count'] == audit['token_count'] for event in injected),
                        'actual injection event is not matched to a settled request')
                for record in audit['eligible']:
                    require(spec['task_id'] not in record['source_task_ids'], 'current-task source in eligible pool')
                item.update(snapshot_id=receipt['snapshot_id'], pool_id=audit['pool_id'],
                            injected_cards=audit['selected_card_count'], injected_tokens=audit['token_count'],
                            actual_injection_events=len(injected),
                            injection_sha256=audit['injection_sha256'], budget_sha256=digest(budget_path),
                            result_sha256=digest(result_path), promotions=result.get('promotions'),
                            gpu=read(directory / 'gpu.json'))
                item['actual_gpu_index'] = item['gpu'].get('index')
                item['device_assignment_changed'] = str(item['actual_gpu_index']) != str(spec['device'])
                if spec['condition'] == 'C3':
                    paired = read(Path(spec['paired_receipt']))
                    paired_audit = paired['injection_audit']
                    require(paired['snapshot_id'] == receipt['snapshot_id'] and
                            paired_audit['pool_id'] == audit['pool_id'] and
                            paired_audit['token_count'] == audit['token_count'], 'C2/C3 pairing mismatch')
                    item['paired_injection_identical'] = paired_audit['injection_text'] == audit['injection_text']
                if result.get('selected'):
                    selected = check_selected(directory, result)
                    item.update(candidate_verified=True, selected=selected,
                                speedup_eager=selected['speedup']['eager'],
                                speedup_compile=selected['speedup']['compile'])
                    if numeric is not None:
                        check = tensor_by_id.get(spec['run_id'])
                        require(check is not None and check['status'] == 'saved_outputs_passed_contract_comparison'
                                and check['result_sha256'] == item['result_sha256'], 'saved tensor check missing or failed')
                        item['tensor_pairs_checked'] = check['checked_pairs']
                else:
                    item['selected'] = {'reason': 'no_candidate_passed'}
                item['audit_complete'] = True
        except (KeyError, ValueError, TypeError, OSError, ZeroDivisionError) as exc:
            task_errors.append(str(exc))
        if state == 'completed':
            issues = resource_issues(directory, result)
            if issues:
                item['resource_interference'] = issues
                item['audit_complete'] = False
        if task_errors:
            item['errors'] = task_errors
            errors.append({'run_id': spec['run_id'], 'errors': task_errors})
        rows.append(item)

    for item in rows:
        old_rows.append({'record_kind': 'completion_retry' if item.get('retry_of') else 'completion', 'canonical_id': item['canonical_id'],
                         'run_id': item['run_id'], 'task_id': item['task_id'], 'condition': item['condition'],
                         'order': item['order'], 'status': item['result_status'],
                         'in_completed_identity_count': str(item['result_status'] == 'completed' and item['audit_complete']),
                         'known_tokens': item['known_tokens'], 'usage_unknown': item['unknown_usage'],
                         'selected_verified': item['candidate_verified'],
                         'speedup_eager': item.get('speedup_eager'), 'speedup_compile': item.get('speedup_compile'),
                         'result_path': str(Path(item['run_directory']) / 'result.json') if Path(item['run_directory']).exists() else '',
                         'note': (('Fresh retry of ' + item['retry_of'] + '; prior resource-affected attempt preserved.')
                                  if item.get('retry_reason') == 'external_gpu_contention' else
                                  ('Explicit fresh retry of ' + item['retry_of'] + '; unknown earlier ledger preserved.')
                                  if item.get('retry_of') else 'New remaining-cell experiment; independent frozen snapshot.')})
    with (OUT / 'combined-experiments.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(old_rows)

    def yes(value):
        return str(value).lower() == 'true'

    valid_rows = [r for r in old_rows if yes(r['in_completed_identity_count'])]
    require(len({r['canonical_id'] for r in valid_rows}) == len(valid_rows), 'duplicate completed task identity')
    groups = []
    keys = set()
    for row in valid_rows:
        k = int(row['canonical_id'].rsplit('-k', 1)[1])
        phase = 'capacity' if k != 3 else ('heldout' if row['task_id'] in ('L1_P49', 'L1_P24') else 'training')
        key = (phase, row['condition'], k, row['task_id'] if phase == 'capacity' else 'all')
        keys.add(key)
    for phase, condition, k, task in sorted(keys):
        members = []
        for row in valid_rows:
            row_k = int(row['canonical_id'].rsplit('-k', 1)[1])
            row_phase = 'capacity' if row_k != 3 else ('heldout' if row['task_id'] in ('L1_P49', 'L1_P24') else 'training')
            if (row_phase, row['condition'], row_k, row['task_id'] if row_phase == 'capacity' else 'all') == (phase, condition, k, task):
                members.append(row)
        selected = [r for r in members if yes(r['selected_verified']) and r['speedup_eager'] not in ('', None)]
        def geo(key):
            return math.exp(sum(math.log(float(r[key])) for r in selected) / len(selected)) if selected else None
        groups.append({'phase': phase, 'condition': condition, 'top_k': k, 'task_id': task,
                       'completed': len(members), 'verified_candidates': len(selected),
                       'faster_than_eager': sum(float(r['speedup_eager']) > 1 for r in selected),
                       'eager_geomean': geo('speedup_eager'), 'compile_geomean': geo('speedup_compile')})

    # Include the original k=3 C2 measurement next to k=1/6 without counting it twice.
    capacity_comparison = []
    for task in ('L1_P49', 'L1_P24'):
        for order in ('Order_A', 'Order_B', 'Order_C'):
            comparison = {'task_id': task, 'order': order, 'settings': {}}
            for k in (1, 3, 6):
                canonical = f"matrix-v1-{order[-1]}-C2-{task}-held-k{k}"
                matches = [r for r in old_rows if r['canonical_id'] == canonical and yes(r['in_completed_identity_count'])]
                require(len(matches) <= 1, 'duplicate capacity comparison identity')
                if not matches:
                    comparison['settings'][str(k)] = {'status': 'not_completed'}
                    continue
                row = matches[0]
                audit_path = Path(row['result_path']).parent / 'retrieval_audit.json'
                audit = read(audit_path)
                comparison['settings'][str(k)] = {
                    'status': 'completed', 'run_id': row['run_id'],
                    'record_kind': row['record_kind'], 'selected_verified': yes(row['selected_verified']),
                    'speedup_eager': float(row['speedup_eager']) if row['speedup_eager'] not in ('', None) else None,
                    'speedup_compile': float(row['speedup_compile']) if row['speedup_compile'] not in ('', None) else None,
                    'selected_cards': audit['selected_card_count'], 'local_injection_tokens': audit['token_count'],
                    'injection_sha256': audit['injection_sha256'], 'snapshot_id': audit['snapshot_id']}
            baseline = comparison['settings']['3']
            for k in ('1', '6'):
                setting = comparison['settings'][k]
                if baseline['status'] == 'completed' and setting['status'] == 'completed':
                    setting['same_snapshot_as_k3'] = setting['snapshot_id'] == baseline['snapshot_id']
                    setting['same_injection_as_k3'] = setting['injection_sha256'] == baseline['injection_sha256']
                    if not setting['same_snapshot_as_k3']:
                        errors.append({'run_id': setting['run_id'], 'errors': ['capacity comparison snapshot differs from k=3']})
            capacity_comparison.append(comparison)

    verified_new = [r for r in rows if r['result_status'] == 'completed' and r['audit_complete']]
    summary = {'observed_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
               'planned_total': 72, 'prior_completed': 57, 'new_planned': 15,
               'new_completed_audited': len(verified_new), 'effective_completed_identities': len(valid_rows),
               'new_candidate_verified': sum(r['candidate_verified'] for r in verified_new),
               'new_known_tokens': sum(r['known_tokens'] for r in rows),
               'new_settled_calls': sum(r['settled_calls'] for r in rows),
               'new_unknown_calls': sum(r['unknown_calls'] for r in rows),
               'new_inflight_tasks': sum(r['inflight'] for r in rows),
               'prior_known_token_subtotal_including_first_failed_attempt': historical['known_matrix_token_subtotal_including_first_rerun'],
               'known_token_subtotal': historical['known_matrix_token_subtotal_including_first_rerun'] + sum(r['known_tokens'] for r in rows),
               'historical_unknown_receipts': historical['historical_unknown_receipts'],
               'usd_cost': None, 'prior_ledger_count': len(setup['prior_budget_hashes']),
               'preservation_errors': preservation_errors, 'errors': errors, 'groups': groups,
               'capacity_comparison': capacity_comparison,
               'tensor_recheck': {'available': numeric is not None, 'tasks_checked': numeric.get('tasks_checked') if numeric else None,
                                  'tensor_pairs_checked': numeric.get('tensor_pairs_checked') if numeric else None,
                                  'errors': numeric.get('errors') if numeric else None},
               'tasks': rows}
    reconciliation_path = OUT / 'unknown-request-reconciliation.json'
    if reconciliation_path.is_file():
        reconciliation = read(reconciliation_path)
        unknown_index = read(OUT / 'unknown-request-index.json')['unknown_requests']
        def fingerprint(row):
            return (row['run_id'], row['id'], row['request_sha256'], row['started_at'], row['finished_at'])
        require({fingerprint(row) for row in reconciliation['requests']} ==
                {fingerprint(row) for row in unknown_index}, 'supplementary reconciliation identity mismatch')
        matched = [row for row in reconciliation['requests'] if len(row['matching_local_requests']) == 1]
        for row in matched:
            match = row['matching_local_requests'][0]
            require('chatcmpl-' + match['request_id'] not in seen, 'supplementary request already in settled ledger')
            require(row['started_at'] - 5 <= match['created'] <= row['finished_at'] + 5,
                    'supplementary request time outside matching window')
        summary['supplementary_reconciliation'] = {
            'unknown_requests': len(reconciliation['requests']), 'unique_possible_matches': len(matched),
            'reported_tokens_in_possible_matches': sum(
                (row['matching_local_requests'][0].get('usage') or {}).get('total_tokens', 0) for row in matched),
            'included_in_known_token_subtotal': False,
            'remote_ledger_modified': False,
            'evidence': str(reconciliation_path)}
    atomic(OUT / 'combined-summary.json', json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    atomic(OUT / 'model-request-index.json', json.dumps({'records': requests}, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 剩余实验与现有结果汇总', '', f"更新时间：{summary['observed_at']}（Australia/Perth）。", '',
             f"原有完成 57 项；本轮计划 15 项，已完成并核对 {len(verified_new)} 项；按任务身份合计 {len(valid_rows)}/72。",
             f"本轮通过候选记录核对 {summary['new_candidate_verified']} 项；任务完成与候选通过分开统计。", '',
             '速度比大于 1 表示快于对应基线。以下新任务独立编号和快照；未完成项不计入完成数。', '',
             '| 任务 | 顺序 | 条件 | top-k | 尝试 | 状态 | 选中候选核对 | eager 比 | compile 比 | 已知 tokens | 注入卡/本地 tokens |',
             '| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        injection = f"{r['injected_cards']}/{r['injected_tokens']}" if 'injected_cards' in r else '—'
        attempt = '新重跑' if r.get('retry_of') else '首次尝试'
        state_label = r['result_status'] + ('（共享 GPU 干扰，不计完成）' if r.get('resource_interference') else '')
        lines.append(f"| {r['task_id']} | {r['order']} | {r['condition']} | {r['top_k']} | {attempt} | {state_label} | "
                     f"{'通过' if r['candidate_verified'] else '未核对/无合格候选'} | {text_number(r.get('speedup_eager'))} | "
                     f"{text_number(r.get('speedup_compile'))} | {r['known_tokens']} | {injection} |")
    lines += ['', '## 原有和新增结果分层', '',
              'C0 基线由三个顺序共享。容量消融按任务和 top-k 单独列出；几何均值只含通过候选记录核对的结果。', '',
              '| 范围 | 任务 | 条件 | top-k | 完成 | 合格候选 | 快于 eager | eager 几何均值 | compile 几何均值 |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for g in groups:
        labels = {'training': '训练', 'heldout': '留出', 'capacity': '容量消融'}
        lines.append(f"| {labels[g['phase']]} | {g['task_id']} | {g['condition']} | {g['top_k']} | {g['completed']} | "
                     f"{g['verified_candidates']} | {g['faster_than_eager']} | {text_number(g['eager_geomean'])} | {text_number(g['compile_geomean'])} |")
    lines += ['', '## 容量消融与 k=3 原有对照', '',
              '每格为 eager 速度比（实际注入卡数）；k=3 是此前完成的 C2 对照，不重复计入 12 项新增消融。注入文本是否相同按哈希核对；本地等长不代表已验证服务端分词等长。', '',
              '| 任务 | 顺序 | k=1 | k=3 | k=6 | 与 k=3 的注入文本 |', '| --- | --- | ---: | ---: | ---: | --- |']
    for comparison in capacity_comparison:
        def cell(k):
            value = comparison['settings'][str(k)]
            if value['status'] != 'completed':
                return '未完成'
            return f"{text_number(value['speedup_eager'])}（{value['selected_cards']}）"
        def same(k):
            setting = comparison['settings'][str(k)]
            return ('相同' if setting['same_injection_as_k3'] else '不同') if 'same_injection_as_k3' in setting else '待核对'
        lines.append(f"| {comparison['task_id']} | {comparison['order']} | {cell(1)} | {cell(3)} | {cell(6)} | k=1：{same(1)}；k=6：{same(6)} |")
    for task in ('L1_P49', 'L1_P24'):
        matching = [c for c in capacity_comparison if c['task_id'] == task]
        counts = []
        for k in ('1', '6'):
            compared = [c['settings'][k] for c in matching if 'same_injection_as_k3' in c['settings'][k]]
            if compared:
                counts.append(f"k={k} 与 k=3 注入相同 {sum(x['same_injection_as_k3'] for x in compared)}/{len(compared)} 对")
        if counts:
            lines.append('')
            lines.append(f"{task}：{'；'.join(counts)}。注入文本相同的对照不能识别不同经验处理的效果。")
    lines += ['', '## 复核、用量与限制', '',
              f"- 本轮记录核对错误：{len(errors)}；原有 65 份账本和 6 个冻结库的保全异常：{len(preservation_errors)}。",
              f"- 保存张量 CPU 数值复核：{summary['tensor_recheck']['tasks_checked']} 项、{summary['tensor_recheck']['tensor_pairs_checked']} 组比较；错误：{len(summary['tensor_recheck']['errors'] or [])}。仅复核已保存工件，并非新增 GPU 重跑。" if numeric else '- 保存张量 CPU 数值复核尚未完成。',
              '- 历史 50 项和此前 7 项重跑分别通过 2,000 组和 280 组保存张量比较，证据保留在此前归档。',
              f"- 本轮已结算 {summary['new_settled_calls']} 次、{summary['new_known_tokens']} tokens；新增未知回执 {summary['new_unknown_calls']} 次。含此前已知回执和一次关联补充回执的已知小计为 {summary['known_token_subtotal']} tokens。",
              '- 本轮连接中断的三项原始账本保留为未知；用户要求的新重跑使用独立编号和快照，不把旧未知用量清零。',
              '- 若共享 GPU 占用导致评测超时或干扰，受影响尝试单独保留且不计入有效完成数；后续新尝试独立记账。',
              f"- 历史 {summary['historical_unknown_receipts']} 次未知用量保持未知；此前首次重跑的远端未知账本保留，关联本地回执 16,865 tokens 已计入已知小计。订阅美元成本无法从回执分摊。",
              '- P49 开发时已有暴露；训练 C2/C3 注入文本相同，不能据此证明经验迁移的因果收益。P24/C3 与重跑后的 C2 配对收据使用同一快照，空注入仍是空注入。',
              '- 这里的 12 项为 top-k 容量消融；第二项正交消融及 Tier-2 仍未执行，不计为完成。', '',
              '## 证据入口', '',
              '- `combined-experiments.csv` / `combined-summary.json`：原有、重跑和本轮任务分列数据。',
              '- `setup.json`：任务身份、独立快照、原账本哈希和配对来源。',
              '- `tensor-recheck.json`：已保存张量的 CPU 数值复核。',
              '- `task-records/`：本轮候选、合同、收据、评测和账本；大张量仍在 `runs/integration/`。',
              '- `model-request-index.json`：远端账本中已结算的请求索引；本机模型侧原始日志仍保留在本机。',
              '- 上一份完整归档在 `results/rerun_20261109_recovery/`，原记录未覆盖。',
              '- `SHA256SUMS`：本目录文件校验清单。', '']
    if 'supplementary_reconciliation' in summary:
        evidence = summary['supplementary_reconciliation']
        lines.insert(-2, f"- `unknown-request-reconciliation.json`：三笔中断请求中 {evidence['unique_possible_matches']} 笔存在唯一可能匹配的本机超时记录，显示 {evidence['reported_tokens_in_possible_matches']} tokens；该补充数未计入已知小计，也未改写远端未知账本。")
    atomic(OUT / 'report.md', '\n'.join(lines))
    print(json.dumps({k: summary[k] for k in ('new_completed_audited', 'effective_completed_identities',
          'new_known_tokens', 'new_unknown_calls', 'new_inflight_tasks', 'errors', 'preservation_errors')}, ensure_ascii=False))
    return 1 if errors or preservation_errors or (numeric and numeric['errors']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
