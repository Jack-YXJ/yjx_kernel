"""Offline v5 acceptance review against existing contract and saved evidence only."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/'reviews'
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode = True
evidence = json.loads((P/'v5-final-evidence.json').read_text(encoding='utf-8-sig'))
cpu = json.loads((P/'v5-cpu-artifacts.json').read_text(encoding='utf-8-sig'))
base = 'runs/preflight-sum-20261108-a1/'
ev = base+'harness-result-v5.evidence/'


def data(name):
    return json.loads(evidence['files'][name]['text'])


result = data(base+'harness-result-v5.json')
state = data('runs/jobs/preflight-sum-a1-v5/state.json')
assert hashlib.sha256((ROOT/'harness/trace.py').read_bytes()).hexdigest() == result['harness_sha256']['trace.py']
from harness.trace import case_traces
from harness.contract import trace_audit, canonical_hash, make_plan

contract = data(ev+'contract.json')
plans = [make_plan(contract,result['reference_sha256'],42,repeat) for repeat in (0,1)]
approved = json.loads((P/'v5-batch-version-review.json').read_text())['source_sha256']
identity = {
    'candidate': result['candidate_sha256'] == evidence['artifact_hashes'][ev+'candidate.py']['sha256'] == '5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f',
    'reference': result['reference_sha256'] == evidence['artifact_hashes'][ev+'reference.py']['sha256'] == '537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab',
    'contract': canonical_hash(contract) == result['contract_sha256'] == '18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df',
    'approved_source_versions': all(result['harness_sha256'][Path(name).name] == digest for name,digest in approved.items() if name.startswith('harness/') and not name.startswith('harness/tests/') and name.endswith('.py')),
    'seed_42': result['seed'] == 42,
    'device0': result['device'] == result['gpu_binding']['index'] == 0,
    'metadata_revision': result['git_commit'] == result['metadata']['git_commit'],
}
workers = {}
for role,worker in result.get('workers',{}).items():
    expected = plans[0]+plans[1] if role in ('eager','compile') else plans[int(role[-1])]
    request = data(ev+role+'.inputs/request.json')
    launch = data(ev+role+'.inputs/launch.json')
    rawworker = data(ev+role+'/worker.json')
    rows = cpu['outputs'][role]
    samples,wall = worker['timing']['samples_ms'],worker['timing']['synchronized_wall_samples_ms']
    mountflags = {line.split()[4]:line.split()[5].split(',') for line in evidence['files'][ev+role+'/mountinfo.txt']['text'].splitlines()}
    checks = {
        'case_plan': len(worker['cases'])==len(expected) and all(all(actual[k]==v for k,v in planned.items()) for actual,planned in zip(worker['cases'],expected)),
        'request_and_common_timing_case': request['cases']==expected and request['timing_case']==plans[0][0],
        'source_binding': request['source_sha256']==worker['source_sha256']==result['candidate_sha256' if role.startswith('candidate') else 'reference_sha256'],
        'raw_worker_matches_result': all(worker[k]==v for k,v in rawworker.items()),
        'output_hashes': all(evidence['artifact_hashes'][ev+role+'/'+case['id']+'.pt']['sha256']==case['output_sha256'] for case in worker['cases']),
        'CPU_outputs_and_post_timing': len(rows)==len(expected)+1 and all(row['finite'] and row['shape_matches_plan'] and row['dtype']=='torch.float32' and row['matches_eager_atol_rtol_1e4'] and evidence['artifact_hashes'][ev+role+'/'+row['name']]['sha256']==row['sha256'] for row in rows),
        'warmup10_samples100': worker['timing']['warmup']==10 and len(samples)==100 and all(math.isfinite(x) and x>0 for x in samples),
        'median': statistics.median(samples)==worker['timing']['median_ms'],
        'wall_samples': len(wall)==100 and all(math.isfinite(x) and x>0 for x in wall) and statistics.median(wall)==worker['timing']['wall_median_ms'],
        'L2_flush': worker['timing']['l2_flush_bytes']==268435456,
        'isolation_observed': worker['isolation_observed']['readonly_probes_passed'] is True and worker['isolation_observed']['gpu_nodes']==['/dev/nvidia0'] and worker['isolation_observed']['network_interfaces']==['lo'],
        'private_proc_root_dev': 'rw' in mountflags['/proc'] and all('ro' in mountflags[path] for path in ('/','/dev')) and '--unshare-all' in launch['command'] and all(item['source']!='/proc' for item in launch['mounts']),
        'readonly_dependencies': all('ro' in mountflags[path] for path in ('/etc/ld.so.cache','/etc/alternatives','/etc/localtime','/input/source.py','/input/contract.json','/input/request.json','/harness_src/harness/worker.py')),
        'fixed_cache_identity': all(launch['environment'][name]=='yjx-worker' for name in ('USER','LOGNAME')),
    }
    audits = []
    if role.startswith('candidate'):
        fullitem = evidence['files'][ev+role+'/full.trace.json']
        checks['raw_trace_hash'] = fullitem['sha256']==worker['full_trace_sha256']
        full = json.loads(fullitem['text'])
        selected = case_traces(full,['yjx_case_'+case['id'] for case in expected])
        checks['audit_count'] = len(worker['audit'])==len(expected)
        for case,recorded in zip(expected,worker['audit']):
            sliced = selected['yjx_case_'+case['id']]
            sliced['yjx_case']['full_trace_sha256'] = fullitem['sha256']
            sliceitem = evidence['files'][ev+role+'/'+case['id']+'.trace.json']
            audit = trace_audit(sliced)
            match = sliceitem['sha256']==recorded['trace_sha256'] and recorded['case']==case['id'] and sliced==json.loads(sliceitem['text']) and all(recorded.get(k)==v for k,v in audit.items())
            audits.append({'case':case['id'],'verified':match,**audit,'yjx_case':sliced['yjx_case']})
        checks['all_case_audits_rebuilt_from_raw'] = len(audits)==len(expected) and all(row['verified'] for row in audits)
    workers[role] = {'checks':checks,'median_ms':statistics.median(samples),'wall_seconds':worker['wall_seconds'],
                     'launcher_pid':worker['launcher_pid'],'case_count':len(expected),'audits':audits,
                     'maximum_output_abs_difference':max(row['max_abs_difference_from_eager'] for row in rows)}

complete = set(workers)=={'eager','compile','candidate_0','candidate_1'}
ratios = None
score_checks = {}
if complete:
    median = workers['candidate_1']['median_ms']
    ratios = {baseline:workers[baseline]['median_ms']/median for baseline in ('eager','compile')}
    score_checks = {'distinct_candidate_processes':workers['candidate_0']['launcher_pid']!=workers['candidate_1']['launcher_pid'],
                    'primary_fixed_retest':result['primary_measurement']=='candidate_1_independent_retest' and result['latency_ms']['candidate']==median,
                    'speedups_recomputed':result['speedup']==ratios,
                    'candidate0_not_primary':result['search_feedback']['used_for_primary_score'] is False and result['search_feedback']['candidate_median_ms']==workers['candidate_0']['median_ms']}
passed = complete and all(identity.values()) and all(all(row['checks'].values()) for row in workers.values()) and all(score_checks.values()) and result['valid'] is True and result['status']=='passed'
report = {'scope':'existing v5 complete engineering evidence; not formal C0-C3/pilot research results',
          'independent_engineering_acceptance_passed':passed,'state':state,'producer_status':result['status'],
          'failure':result.get('failure'),'identity_checks':identity,'workers':workers,'score_checks':score_checks,
          'speedup_recomputed_if_complete':ratios,'evaluation_commit':result['git_commit'],'harness_sha256':result['harness_sha256'],
          'process_snapshot':evidence['process_snapshot'],'formal_pilot_completed':False,'formal_contract_freeze_declared':False,
          'GPU_LLM_profiler_started_by_verifier':False}
(P/'v5-final-review.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'passed':passed,'producer_status':result['status'],'identity_checks':identity,
                  'workers':{role:{k:v for k,v in row.items() if k!='audits'} for role,row in workers.items()},
                  'score_checks':score_checks,'speedup_recomputed_if_complete':ratios,'failure':result.get('failure')},indent=2))
