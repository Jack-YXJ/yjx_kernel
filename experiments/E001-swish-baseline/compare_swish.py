#!/usr/bin/env python3
"""E001: recheck a historical Swish candidate, then time both implementations."""
import argparse
import ast
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import traceback
import types
from typing import Optional

ROOT = Path(__file__).resolve().parent
KB = Path('/data/weiruiyang2024/starmind/third_party/KernelBench')
COMMIT = '423217d9fda91e0c2d67e4a43bf62f96f6d104f1'
CANDIDATE_HASH = '70b85d494c1479d8aa31bc0ccbc8687df94007cc211d97c5957e3ffa95a9d7b3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_correctness(source, torch):
    """Load only the official checker and its dependencies, without API clients."""
    from pydantic import BaseModel
    names = {'get_error_name', 'set_seed', 'get_torch_dtype_from_string',
             'get_tolerance_for_precision', 'KernelExecResult', '_process_input_tensor',
             'register_and_format_exception', 'run_and_check_correctness'}
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in names]
    if {n.name for n in nodes} != names:
        raise RuntimeError('固定版正确性检查入口发生变化。')
    checker = next(n for n in nodes if n.name == 'run_and_check_correctness')
    loops = [n for n in ast.walk(checker) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'trial']
    if len(loops) != 1:
        raise RuntimeError('正确性循环结构发生变化。')
    # Same lifecycle adjustment as prev/kb_eval.py::release_iteration_outputs:
    # discard dead tensors after each verdict, before allocating the next trial.
    loops[0].body.extend(ast.parse('del inputs, output, output_new').body)
    selected = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    module = types.ModuleType('e001_official_correctness')
    module.__dict__.update(torch=torch, nn=torch.nn, BaseModel=BaseModel,
                           Optional=Optional, traceback=traceback)
    sys.modules[module.__name__] = module
    exec(compile(selected, str(source), 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description='Swish：正确性检查及原版/候选同口径测速')
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--abba', action='store_true', help='按原版/候选/候选/原版顺序复测，检查时间顺序影响')
    parser.add_argument('--check-only', action='store_true', help='检查入口和依赖，不做 GPU 计算')
    args = parser.parse_args()
    reference = KB / 'KernelBench/level1/25_Swish.py'
    timing_path = KB / 'src/kernelbench/timing.py'
    eval_path = KB / 'src/kernelbench/eval.py'
    candidate = ROOT / 'candidate_swish.py'
    support = ROOT / 'comparison_memory.py'
    provenance = json.loads((ROOT / 'candidate_provenance.json').read_text())

    def query(*flags):
        return subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), *flags],
                                       text=True, stderr=subprocess.STDOUT, timeout=10).strip()

    def pids():
        output = query('--query-compute-apps=pid', '--format=csv,noheader,nounits')
        return {int(line.strip()) for line in output.splitlines() if line.strip()}

    if subprocess.check_output(['git', '-C', str(KB), 'rev-parse', 'HEAD'],
                               text=True, timeout=10).strip() != COMMIT:
        raise RuntimeError('KernelBench 版本已变化。')
    for path in (reference, timing_path, eval_path):
        committed = subprocess.check_output(
            ['git', '-C', str(KB), 'show', 'HEAD:' + path.relative_to(KB).as_posix()], timeout=10)
        if path.read_bytes() != committed:
            raise RuntimeError(f'{path.name} 与固定版本不一致。')
    if sha(candidate) != CANDIDATE_HASH or sha(support) != provenance['memory_helper_sha256']:
        raise RuntimeError('候选或比较辅助文件发生变化，请先核对。')
    row = next(csv.reader([query('--query-gpu=uuid,name,memory.free,utilization.gpu',
                                '--format=csv,noheader,nounits')]))
    uuid, gpu_name, free_mib, utilization = [v.strip() for v in row]
    if pids() or float(utilization) != 0:
        raise RuntimeError(f'GPU {args.gpu} 当前有计算占用，请稍后再试。')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    import torch
    import triton
    original = load_module('e001_swish_reference', reference)
    optimized = load_module('e001_swish_candidate', candidate)
    timing = load_module('e001_swish_timing', timing_path)
    evaluation = load_correctness(eval_path, torch)
    memory = load_module('e001_comparison_memory', support)
    comparator = memory.bounded_allclose(evaluation, torch)
    if args.check_only:
        print('检查通过：候选、固定版检查/计时函数与依赖可用；未执行 GPU 计算。')
        return 0

    mode = 'abba' if args.abba else 'compare'
    order = ['reference', 'candidate', 'candidate', 'reference'] if args.abba else ['reference', 'candidate']
    run = ROOT / 'runs' / (datetime.now().strftime('%Y%m%d-%H%M%S') + f'-{mode}-pid{os.getpid()}')
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / 'sources'
    snapshot.mkdir()
    for path in (Path(__file__), candidate, support, ROOT / 'candidate_provenance.json',
                 reference, eval_path, timing_path):
        shutil.copyfile(path, snapshot / path.name)
    record = {
        'step': 'historical_candidate_order_recheck' if args.abba else 'historical_candidate_recheck',
        'status': 'started',
        'time': datetime.now().astimezone().isoformat(),
        'gpu_index': args.gpu, 'gpu_uuid': uuid, 'gpu_name': gpu_name,
        'free_mib_before': float(free_mib), 'kernelbench_commit': COMMIT,
        'reference_sha256': sha(reference), 'candidate_sha256': sha(candidate),
        'timing_source_sha256': sha(timing_path), 'eval_source_sha256': sha(eval_path),
        'runner_sha256': sha(Path(__file__)), 'candidate_provenance': provenance,
        'python': sys.executable, 'torch': torch.__version__, 'triton': triton.__version__,
        'torch_cuda': torch.version.cuda, 'precision': 'fp32', 'seed': 42,
        'num_correct_trials': 5, 'atol': 1e-4, 'rtol': 1e-4,
        'num_warmup': 3, 'num_trials': 100, 'discard_first': 1,
        'correctness_comparator': comparator,
        'correctness_lifecycle': 'release inputs/output/output_new after each verdict',
        'timing_output_lifetime': 'discard each forward output; callable returns None',
        'cache_policy': 'unchanged KernelBench CUDA-event clear_l2_cache',
        'timing_order': order, 'timing_blocks': [],
        'aggregation': 'arithmetic mean of all retained samples for each implementation',
        'interpretation': 'single-candidate recheck; not new agent run, ABBA acceptance or transfer evidence',
        'model_api_calls': 0, 'profiling_ncu_performed': False,
        'interference_check': 'compute process IDs before/during (1s polling)/after; not a reservation',
    }
    stop = threading.Event()
    foreign = set()
    errors = []

    def contenders():
        try:
            foreign.update(pids() - {os.getpid()})
        except Exception as exc:
            message = f'{type(exc).__name__}: {exc}'
            if message not in errors:
                errors.append(message)

    def monitor():
        while not stop.is_set():
            contenders()
            if stop.wait(1):
                break

    worker = threading.Thread(target=monitor, daemon=True)
    exit_code = 1
    try:
        if pids():
            raise RuntimeError('GPU 出现其他计算进程，本次停止。')
        worker.start()
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            torch.manual_seed(42)
            model = original.Model(*original.get_init_inputs()).to(device=device, dtype=torch.float32)
            torch.manual_seed(42)
            model_new = optimized.ModelNew(*original.get_init_inputs()).to(device=device, dtype=torch.float32)
            print(f'[1/{len(order)+1}] 用原题输入检查候选正确性，共 5 次；首次包含 Triton 编译。', flush=True)
            verdict = evaluation.run_and_check_correctness(
                model, model_new, original.get_inputs, {}, num_correct_trials=5,
                verbose=True, seed=42, device=device, backend='triton', precision=torch.float32)
            record['correctness_result'] = verdict.model_dump(mode='json')
            record['correctness_peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            if not verdict.correctness:
                record['status'] = 'correctness_failed'
                raise RuntimeError('候选未通过正确性检查，本次不计算加速比。')
            if foreign or errors:
                raise RuntimeError('检测到外部 GPU 占用或占用检查失败，停止测速。')
            torch.manual_seed(42)
            inputs = original.get_inputs()
            inputs = [evaluation._process_input_tensor(x, device, 'triton', torch.float32) for x in inputs]
            record['input_shape'] = list(inputs[0].shape)
            record['input_dtype'] = str(inputs[0].dtype)
            means = {}
            instances = {'reference': model, 'candidate': model_new}
            for index, label in enumerate(order, 2):
                if foreign or errors:
                    raise RuntimeError('检测到外部 GPU 占用或查询失败，停止后续测量。')
                instance = instances[label]
                print(f'[{index}/{len(order)+1}] 测量 {label}：预热 3 次，保留 100 次耗时。', flush=True)
                torch.cuda.reset_peak_memory_stats(device)

                def forward_and_release(*values):
                    instance(*values)

                samples = timing.time_execution_with_cuda_event(
                    forward_and_release, inputs, num_warmup=3, num_trials=100,
                    discard_first=1, verbose=False, device=device)
                if len(samples) != 100 or not all(math.isfinite(x) and x > 0 for x in samples):
                    raise RuntimeError(f'{label} 计时无效。')
                record['timing_blocks'].append({
                    'block': index - 1, 'implementation': label,
                    'samples_ms': samples, 'stats_ms': timing.get_timing_stats(samples, device=device),
                    'mean_ms_unrounded': statistics.mean(samples),
                    'first10_mean_ms': statistics.mean(samples[:10]),
                    'last10_mean_ms': statistics.mean(samples[-10:]),
                    'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(device),
                })
            for label in ['reference', 'candidate']:
                blocks = [b for b in record['timing_blocks'] if b['implementation'] == label]
                samples = [value for b in blocks for value in b['samples_ms']]
                means[label] = statistics.mean(samples)
                record[label + '_timing'] = {
                    'samples_ms': samples, 'stats_ms': timing.get_timing_stats(samples, device=device),
                    'mean_ms_unrounded': means[label], 'num_blocks': len(blocks),
                    'peak_torch_allocated_bytes': max(b['peak_torch_allocated_bytes'] for b in blocks),
                }
            if args.abba:
                a1, b1, b2, a2 = [b['mean_ms_unrounded'] for b in record['timing_blocks']]
                record['order_pair_speedups'] = {
                    'reference_then_candidate': a1 / b1,
                    'candidate_then_reference': a2 / b2,
                }
                record['order_check_scope'] = 'ABBA timing order only; not Atrex GatewayABBAValidator or candidate promotion'
            record['speedup'] = means['reference'] / means['candidate']
            record['status'] = 'comparison_completed'
            exit_code = 0
    except (Exception, KeyboardInterrupt) as exc:
        if record['status'] == 'started':
            record['status'] = 'failed'
        record.update(error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join()
        contenders()
        record['observed_foreign_compute_pids'] = sorted(foreign)
        record['interference_check_errors'] = errors
        if record['status'] == 'comparison_completed' and (foreign or errors):
            record['status'] = 'comparison_invalid_interference_or_unknown'
            record['unvalidated_speedup'] = record.pop('speedup')
            if 'order_pair_speedups' in record:
                record['unvalidated_order_pair_speedups'] = record.pop('order_pair_speedups')
            exit_code = 1
        result = run / 'comparison.json'
        result.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if record['status'] == 'comparison_completed':
        text = (f"正确性：{record['correctness_result']['metadata'].get('correctness_trials')}\n"
                f"原版平均：{means['reference']:.4f} ms\n"
                f"候选平均：{means['candidate']:.4f} ms\n"
                f"本次同口径加速比：{record['speedup']:.3f} 倍\n"
                '这是历史候选的本次复测，不代表新的 Agent 或经验迁移结果。\n')
        if args.abba:
            pairs = record['order_pair_speedups']
            text += (f"先原版后候选：{pairs['reference_then_candidate']:.3f} 倍\n"
                     f"先候选后原版：{pairs['candidate_then_reference']:.3f} 倍\n"
                     '四段均已保存；本次是顺序复测，不是 Atrex supervisor 验收。\n')
    else:
        text = f"本次未得到有效比较：{record['status']}\n{record.get('error', '')}\n"
    (run / 'summary.txt').write_text(text, encoding='utf-8')
    print(text)
    print(f'结果已保存：{result}')
    return exit_code


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'尚未开始实验：{type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
