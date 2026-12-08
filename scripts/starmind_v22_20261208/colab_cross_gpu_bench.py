#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Server-Side Google Colab CLI Cross-GPU & GPT-6.1-Sol Comparison Harness.

Stays 100% on `MyProject` (`/data/weiruiyang2024/starmind_hardgate_v3_probe`):
  - Never copies datasets or repo state to user PC.
  - Emits self-contained strict pure-Triton verification & L2-flushed timing payloads
    (matching HardGate v3.1 TorchDispatchMode + 5 canonical + OOD + non-contig + fp32 no-TF32).
  - Drives `scripts/colab_cli.sh` (`new -> optional version align -> exec -> always stop`).
  - Supports `--generate-with-gpt61` via local reverse proxy tunnel `http://127.0.0.1:13425/v1`
    (`auto/gpt-6.1-sol`) routed with Experience v2.1 target-GPU hardware scope (`T4`/`L4`/`A100`).
  - Computes GPU-specific hardware Roofline % (`T4=320`, `L4=300`, `A30=933`, `A100=1935` GB/s).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
COLAB_OUT_DIR = OUT_DIR / "colab_cross_gpu"
COLAB_CLI = V3_PROBE / "scripts/colab_cli.sh"
KB_ROOT = V3_PROBE / "third_party/KernelBench"
SCRIPTS_DIR = V3_PROBE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

COLAB_GPUS: dict[str, dict[str, Any]] = {
    "T4": {"hw_scope": "nvidia/turing/t4", "cc": "7.5", "hbm_gbps": 320.0, "fp32_tflops": 8.1},
    "L4": {"hw_scope": "nvidia/ada/l4", "cc": "8.9", "hbm_gbps": 300.0, "fp32_tflops": 30.3},
    "A100": {"hw_scope": "nvidia/ampere/a100", "cc": "8.0", "hbm_gbps": 1935.0, "fp32_tflops": 19.5},
    "H100": {"hw_scope": "nvidia/hopper/h100", "cc": "9.0", "hbm_gbps": 3350.0, "fp32_tflops": 67.0},
    "G4": {"hw_scope": "nvidia/blackwell/g4", "cc": "12.0", "hbm_gbps": 1792.0, "fp32_tflops": 125.0},
}

DEFAULT_WINNERS: dict[str, str] = {
    "L1_P40": "ds_expv21_24h_20261128_v21_abstain_p40/L1_P40/workspace/kernel.py",
    "L1_P47": "ds_expv21_24h_20261128_v21_w2_p47_v21_loto/L1_P47/workspace/kernel.py",
    "L1_P48": "ds_expv21_24h_20261128_v21_loto_p48/L1_P48/workspace/kernel.py",
    "L1_P49": "ds_expv2_phase2_20261127_v2_loto_p49/L1_P49/workspace/kernel.py",
    "L1_P51": "ds_expv21_24h_20261128_v21_loto_p51/L1_P51/workspace/kernel.py",
    "L1_P52": "ds_expv21_24h_20261128_v21_loto_p52/L1_P52/workspace/kernel.py",
    "L1_P53": "ds_expv21_24h_20261128_v21_w2_p53_v21_loto/L1_P53/workspace/kernel.py",
    "L1_P88": "ds_expv21_24h_20261128_v21_abstain_p88/L1_P88/workspace/kernel.py",
    "L2_P99": "ds_expv21_24h_20261128_v21_w2_l2p99_v21/L2_P99/workspace/kernel.py",
}

TASK_REL_PATHS: dict[str, str] = {
    "L1_P40": "KernelBench/level1/40_LayerNorm.py",
    "L1_P44": "KernelBench/level1/44_Average_Pooling_1D.py",
    "L1_P47": "KernelBench/level1/47_Sum_reduction_over_a_dimension.py",
    "L1_P48": "KernelBench/level1/48_Mean_reduction_over_a_dimension.py",
    "L1_P49": "KernelBench/level1/49_Max_reduction_over_a_dimension.py",
    "L1_P51": "KernelBench/level1/51_Argmax_over_a_dimension.py",
    "L1_P52": "KernelBench/level1/52_Argmin_over_a_dimension.py",
    "L1_P53": "KernelBench/level1/53_Min_reduction_over_a_dimension.py",
    "L1_P88": "KernelBench/level1/88_MinGPTNewGelu.py",
    "L1_P98": "KernelBench/level1/98_KLDivLoss.py",
    "L1_P99": "KernelBench/level1/99_TripletMarginLoss.py",
    "L2_P14": "KernelBench/level2/14_Gemm_Divide_Sum_Scaling.py",
    "L2_P99": "KernelBench/level2/99_Matmul_GELU_Softmax.py",
}

SERVER_TORCH_TARGET = "2.9.1"
SERVER_TRITON_TARGET = "3.5.1"


def validate_gpu(gpu: str) -> str:
    g = gpu.strip().upper()
    if g not in COLAB_GPUS:
        raise ValueError(f"Unsupported Colab GPU {gpu!r}. Must be one of {sorted(COLAB_GPUS.keys())}.")
    return g


def strip_template_functions(src: str) -> str:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    lines = src.splitlines(keepends=True)
    rem: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("get_inputs", "get_init_inputs"):
            rem.append((node.lineno - 1, node.end_lineno))
    if not rem:
        return src
    keep = [True] * len(lines)
    for a, b in rem:
        for i in range(max(0, a), min(len(lines), b)):
            keep[i] = False
    return "".join(l for l, k in zip(lines, keep) if k)


def compute_gpu_roofline(task_id: str, gpu: str, cand_ms: float | None, ref_ms: float | None) -> dict[str, Any]:
    try:
        import strict_universal_final_eval as sufe
        spec = sufe.TASK_ROOFLINE_SPEC.get(task_id.upper())
    except Exception:
        spec = None
    if not spec or gpu not in COLAB_GPUS:
        return {}
    g = COLAB_GPUS[gpu]
    if spec["bound"] == "MEM":
        rl_ms = (spec["min_bytes_gb"] / g["hbm_gbps"]) * 1000.0
    else:
        rl_ms = (spec["flops_g"] / (g["fp32_tflops"] * 1000.0)) * 1000.0
    return {
        "roofline_gpu": gpu,
        "roofline_bound": spec["bound"],
        "roofline_ms": round(rl_ms, 6),
        "cand_roofline_pct": round(rl_ms / cand_ms * 100.0, 2) if (cand_ms and cand_ms > 0) else None,
        "ref_roofline_pct": round(rl_ms / ref_ms * 100.0, 2) if (ref_ms and ref_ms > 0) else None,
    }


def generate_candidate_with_gpt61(
    task_id: str,
    ref_path: Path,
    gpu: str,
    *,
    proxy_url: str = "http://127.0.0.1:13425/v1/chat/completions",
    model: str = "auto/gpt-6.1-sol",
    out_path: Path,
) -> Path:
    """Synthesize a pure-Triton candidate via local reverse-proxied GPT-6.1-Sol + v2.1 target-GPU routing."""
    import experience_v2_v21 as ev21

    hw_scope = COLAB_GPUS[gpu]["hw_scope"]
    lib_path = OUT_DIR / "task2_libraries/experience_v2_46.json"
    routed_ctx = ""
    if lib_path.is_file():
        r = ev21.prepare_v21_routed_run(
            lib_path, task_id, f"colab_{gpu}_{task_id}_gpt61",
            hw_scope=hw_scope, loto=True, top_k=3, advisory=True, zero_injection_abstain=True,
        )
        if r.get("inject_ids") and r.get("snapshot_path"):
            snap = json.loads(Path(r["snapshot_path"]).read_text(encoding="utf-8"))
            cards_txt = []
            for cid in r["inject_ids"]:
                c = (snap.get("cards") or {}).get(cid)
                if c:
                    cards_txt.append(f"### {cid}: {c.get('title')}\n{c.get('summary')}\n{c.get('body','')[:900]}")
            if cards_txt:
                routed_ctx = f"\n\nRelevant Experience v2.1 priors for {hw_scope}:\n" + "\n\n".join(cards_txt)

    ref_src = ref_path.read_text(encoding="utf-8")
    prompt = (
        f"Write a 100% pure-Triton `ModelNew(nn.Module)` implementation optimizing KernelBench `{task_id}` "
        f"for NVIDIA `{gpu}` (compute capability {COLAB_GPUS[gpu]['cc']}, HBM {COLAB_GPUS[gpu]['hbm_gbps']} GB/s, FP32 no-TF32).\n"
        "STRICT CONTRACT:\n"
        "1. Define `ModelNew(nn.Module)` matching `Model`'s constructor signature and `forward` inputs/outputs.\n"
        "2. ZERO PyTorch computation/reduction/scan/softmax/matmul fallbacks (only torch.empty/empty_like/empty_strided/view/reshape).\n"
        "3. NO `@triton.autotune`.\n"
        "4. Generalize cleanly across arbitrary positive shapes (tiny, odd, non-power-of-two, large reductions) AND non-contiguous strides using explicit strides + int64 offsets.\n"
        "5. Output ONLY valid executable Python inside a single ```python ... ``` block.\n\n"
        f"Reference code:\n```python\n{ref_src}\n```{routed_ctx}"
    )

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 8192,
    }).encode("utf-8")
    req = urllib.request.Request(
        proxy_url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-proxy"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    m = re.search(r"```python\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
    code = (m.group(1) if m else content).strip() + "\n"
    ast.parse(code)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")
    return out_path


def build_colab_payload(reference_path: Path, candidate_path: Path, task_id: str, timing_trials: int = 100) -> str:
    """Build a standalone self-contained subprocess-isolated Python script for `colab exec`."""
    ref_src = reference_path.read_text(encoding="utf-8")
    cand_src = strip_template_functions(candidate_path.read_text(encoding="utf-8"))
    is_l2 = task_id.upper().startswith("L2_")

    inner_script = f'''# Self-contained inner worker for {task_id}
import gc, importlib.util, json, os, statistics, sys, tempfile, traceback, uuid
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ALLOWED_ATEN_OPS = {{
    "aten.empty.memory_format", "aten.empty_strided.default", "aten.empty_like.default",
    "aten.new_empty.default", "aten.new_empty_strided.default",
    "aten.zeros.default", "aten.zeros_like.default", "aten.ones.default", "aten.ones_like.default",
    "aten.full.default", "aten.full_like.default",
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default",
    "aten.alias.default", "aten.detach.default", "aten.as_strided.default", "aten.expand.default",
    "aten.unsqueeze.default", "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.transpose.int", "aten.permute.default", "aten.slice.Tensor", "aten.select.int",
    "aten.t.default", "aten.clone.default", "aten._to_copy.default", "aten.copy_.default",
    "aten.lift_fresh_copy.default", "aten.is_same_size.default", "aten._local_scalar_dense.default",
}}

TASK_ID = {task_id!r}
TIMING_TRIALS = {int(timing_trials)}
IS_L2 = {bool(is_l2)!r}

def main():
    import triton
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device on Colab runtime!")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(0)
    env_info = {{
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": f"{{cc[0]}}.{{cc[1]}}",
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "triton_version": triton.__version__,
    }}

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ref_file = os.path.join(base_dir, "ref_mod.py")
    cand_file = os.path.join(base_dir, "cand_mod.py")
    def _load_py(path, mod_name):
        sp = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(sp)
        sys.modules[mod_name] = mod
        sp.loader.exec_module(mod)
        return mod.__dict__
    ref_ns = _load_py(ref_file, f"colab_ref_{{uuid.uuid4().hex[:8]}}")
    cand_ns = _load_py(cand_file, f"colab_cand_{{uuid.uuid4().hex[:8]}}")

    seed = 1042
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    init_inputs = list(ref_ns["get_init_inputs"]()) if "get_init_inputs" in ref_ns else []
    ref_model = ref_ns["Model"](*init_inputs).to(device).eval()

    cand_cls = cand_ns.get("ModelNew") or cand_ns.get("Model")
    if cand_cls is None:
        raise RuntimeError("Candidate defines neither ModelNew nor Model")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cand_model = cand_cls(*init_inputs).to(device).eval()

    ref_sd, cand_sd = ref_model.state_dict(), cand_model.state_dict()
    if ref_sd and cand_sd:
        matched = {{k: v.to(device) for k, v in ref_sd.items() if k in cand_sd and cand_sd[k].shape == v.shape}}
        if matched:
            cand_model.load_state_dict(matched, strict=False)

    def _to_dev_free(raw_inps):
        raw_list = list(raw_inps)
        out = []
        while raw_list:
            t = raw_list.pop(0)
            if isinstance(t, torch.Tensor):
                td = t.to(device)
                del t
                out.append(td)
            else:
                out.append(t)
        del raw_list, raw_inps
        gc.collect()
        return out

    disallowed = []
    class GuardMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if name not in ALLOWED_ATEN_OPS:
                disallowed.append(name)
            return func(*args, **(kwargs or {{}}))

    atol = 1e-2 if IS_L2 else 1e-4
    rtol = 1e-2 if IS_L2 else 1e-4

    def check_one(cname, inputs):
        disallowed.clear()
        with torch.no_grad():
            ro = ref_model(*inputs)
            torch.cuda.synchronize()
            if isinstance(ro, (tuple, list)): ro = ro[0]
            large = (ro.numel() * ro.element_size()) > (1024 * 1024 * 1024)
            rc = ro.detach().cpu() if large else ro
            if large:
                del ro; torch.cuda.empty_cache()
            with GuardMode():
                co = cand_model(*inputs)
            torch.cuda.synchronize()
        if disallowed:
            return {{"case": cname, "passed": False, "error": f"Forbidden ATen fallback: {{sorted(set(disallowed))[:6]}}"}}
        if isinstance(co, (tuple, list)): co = co[0]
        cc_out = co.detach().cpu() if large else co
        if large:
            del co; torch.cuda.empty_cache()
        if tuple(cc_out.shape) != tuple(rc.shape) or cc_out.dtype != rc.dtype:
            return {{"case": cname, "passed": False, "error": f"Shape/dtype mismatch {{cc_out.shape}}/{{cc_out.dtype}} vs {{rc.shape}}/{{rc.dtype}}"}}
        if rc.dtype.is_floating_point:
            ok = bool(torch.allclose(cc_out, rc, rtol=rtol, atol=atol, equal_nan=True))
            diff = float((cc_out.float() - rc.float()).abs().max().item()) if rc.numel() > 0 else 0.0
        else:
            ok = bool(torch.equal(cc_out, rc))
            diff = float((cc_out.long() - rc.long()).abs().max().item()) if rc.numel() > 0 else 0.0
        del rc, cc_out
        return {{"case": cname, "passed": ok, "max_diff": diff}}

    cases = []
    for i in range(5):
        torch.manual_seed(seed + i); torch.cuda.manual_seed_all(seed + i)
        inps = _to_dev_free(ref_ns["get_inputs"]())
        cases.append(check_one(f"canon_{{i}}", inps))
        del inps; gc.collect(); torch.cuda.empty_cache()

    torch.manual_seed(seed)
    c0 = ref_ns["get_inputs"]()
    if len(c0) == 1 and isinstance(c0[0], torch.Tensor):
        sh = list(c0[0].shape)
        dt = c0[0].dtype
        del c0; gc.collect()
        has_params = any(True for _ in ref_model.parameters())
        def mk(s, sd):
            g = torch.Generator(device="cpu").manual_seed(sd)
            t_cpu = torch.randn(s, generator=g, dtype=dt)
            t_gpu = t_cpu.to(device)
            del t_cpu, g
            gc.collect()
            return t_gpu
        if not has_params and len(sh) == 3:
            for idx, s in enumerate([(1, 1, 1), (3, 19, 37), (5, 257, 131)]):
                tin = [mk(s, 2400 + idx)]
                cases.append(check_one(f"ood_3d_{{s}}", tin))
                del tin; gc.collect(); torch.cuda.empty_cache()
            t = mk((3, 37, 19), 2499).transpose(1, 2)
            cases.append(check_one("ood_3d_noncontig", [t]))
            del t; gc.collect(); torch.cuda.empty_cache()
        elif len(sh) >= 2:
            for idx, b in enumerate([1, 17]):
                tin = [mk([b] + sh[1:], 2100 + idx)]
                cases.append(check_one(f"ood_b_{{b}}", tin))
                del tin; gc.collect(); torch.cuda.empty_cache()
            tsl = [mk([10] + sh[1:], 2201)[::2]]
            cases.append(check_one("ood_slice_noncontig", tsl))
            del tsl; gc.collect(); torch.cuda.empty_cache()
    else:
        del c0; gc.collect()

    all_ok = all(c["passed"] for c in cases)
    if not all_ok:
        first_fail = next(c for c in cases if not c["passed"])
        return {{**env_info, "task_id": TASK_ID, "all_pass": False, "cases_passed": sum(c["passed"] for c in cases), "cases_total": len(cases), "failure": first_fail}}

    gc.collect(); torch.cuda.empty_cache()
    flush = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=device)
    torch.manual_seed(seed)
    tinps = _to_dev_free(ref_ns["get_inputs"]())
    ref_times, cand_times = [], []
    with torch.no_grad():
        for _ in range(5):
            _ = ref_model(*tinps); _ = cand_model(*tinps)
        torch.cuda.synchronize()
        for i in range(TIMING_TRIALS):
            for who in (("ref", "cand") if i % 2 == 0 else ("cand", "ref")):
                flush.zero_()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = ref_model(*tinps) if who == "ref" else cand_model(*tinps)
                e1.record()
                torch.cuda.synchronize()
                (ref_times if who == "ref" else cand_times).append(float(e0.elapsed_time(e1)))
    rm, cm = statistics.median(ref_times), statistics.median(cand_times)
    return {{
        **env_info,
        "task_id": TASK_ID,
        "all_pass": True,
        "cases_passed": len(cases),
        "cases_total": len(cases),
        "candidate_ms": round(cm, 6),
        "reference_ms": round(rm, 6),
        "speedup_eager": round(rm / cm if cm > 0 else 0.0, 6),
    }}

try:
    res = main()
except Exception as e:
    res = {{"task_id": TASK_ID, "all_pass": False, "failure": {{"type": type(e).__name__, "reason": str(e), "traceback": traceback.format_exc()[-1000:]}}}}
print("__COLAB_RESULT_JSON_BEGIN__")
print(json.dumps(res, ensure_ascii=False))
print("__COLAB_RESULT_JSON_END__")
'''

    return f'''# Outer subprocess isolator for {task_id} (protects parent Jupyter kernel from CPU/CUDA OOM)
import json, os, shutil, subprocess, sys, tempfile, uuid

TASK_ID = {task_id!r}
REF_SRC = {ref_src!r}
CAND_SRC = {cand_src!r}
INNER_SRC = {inner_script!r}

_tmp_dir = os.path.join(tempfile.gettempdir(), f"colab_kb_run_{{uuid.uuid4().hex[:10]}}")
try:
    os.makedirs(_tmp_dir, exist_ok=True)
    with open(os.path.join(_tmp_dir, "ref_mod.py"), "w", encoding="utf-8") as _rf:
        _rf.write(REF_SRC)
    with open(os.path.join(_tmp_dir, "cand_mod.py"), "w", encoding="utf-8") as _cf:
        _cf.write(CAND_SRC)
    _inner_path = os.path.join(_tmp_dir, "inner_bench.py")
    with open(_inner_path, "w", encoding="utf-8") as _if:
        _if.write(INNER_SRC)
    _proc = subprocess.run([sys.executable, _inner_path], text=True, capture_output=True)
    if _proc.stdout and "__COLAB_RESULT_JSON_BEGIN__" in _proc.stdout:
        sys.stdout.write(_proc.stdout)
        if _proc.stderr:
            sys.stderr.write(_proc.stderr)
    else:
        _tail = ((_proc.stdout or "") + "\\n" + (_proc.stderr or ""))[-1000:]
        print("__COLAB_RESULT_JSON_BEGIN__")
        print(json.dumps({{
            "task_id": TASK_ID,
            "all_pass": False,
            "failure": {{"type": "SubprocessExit", "returncode": _proc.returncode, "tail": _tail}},
        }}, ensure_ascii=False))
        print("__COLAB_RESULT_JSON_END__")
finally:
    shutil.rmtree(_tmp_dir, ignore_errors=True)
'''


def _run_colab(
    args: list[str],
    timeout: float = 600.0,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    return subprocess.run(
        [str(COLAB_CLI), *args],
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
    )


def run_bench_on_colab(
    task_id: str,
    candidate_path: Path,
    gpu: str,
    *,
    run_tag: str,
    align_versions: bool = False,
    timing_trials: int = 100,
    dry_run_payload: bool = False,
) -> dict[str, Any]:
    ref_path = KB_ROOT / TASK_REL_PATHS[task_id]
    payload = build_colab_payload(ref_path, candidate_path, task_id, timing_trials=timing_trials)
    COLAB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload_file = COLAB_OUT_DIR / f"_payload_{run_tag}_{gpu}.py"
    payload_file.write_text(payload, encoding="utf-8")

    if dry_run_payload:
        ast.parse(payload)
        return {
            "dry_run": True,
            "task_id": task_id,
            "gpu_target": gpu,
            "candidate": str(candidate_path),
            "payload_file": str(payload_file),
            "payload_bytes": len(payload.encode("utf-8")),
        }

    session = f"cmp_{task_id.lower()}_{gpu.lower()}_{int(time.time()) % 100000}"
    started_session = False
    try:
        p_new = _run_colab(["new", "-s", session, "--gpu", gpu], timeout=180.0)
        combined = (p_new.stdout or "") + "\n" + (p_new.stderr or "")
        if p_new.returncode != 0:
            if "400" in combined or "quota" in combined.lower() or "limit" in combined.lower() or "unavailable" in combined.lower():
                raise RuntimeError(
                    f"Colab refused GPU {gpu!r} (possible HTTP 400 / no quota for {gpu}). "
                    f"Try `./scripts/colab_cli.sh usage` or retry with `--gpu T4` / CPU. Details: {combined[-500:]}"
                )
            raise RuntimeError(f"colab new failed rc={p_new.returncode}: {combined[-500:]}")
        started_session = True

        # Log remote versions & optionally align torch/triton with MyProject
        probe = COLAB_OUT_DIR / f"_probe_{session}.py"
        probe.write_text("import torch, triton; print(torch.__version__, triton.__version__)\n", encoding="utf-8")
        p_ver = _run_colab(["exec", "-s", session, "-f", str(probe)], timeout=180.0)
        probe.unlink(missing_ok=True)
        ver_out = (p_ver.stdout or "").strip()
        if align_versions and (SERVER_TORCH_TARGET not in ver_out or SERVER_TRITON_TARGET not in ver_out):
            _run_colab(["install", "-s", session, f"torch=={SERVER_TORCH_TARGET}", f"triton=={SERVER_TRITON_TARGET}"], timeout=600.0)

        p_exec = _run_colab(["exec", "-s", session, "-f", str(payload_file), "--timeout", "600"], timeout=660.0)
        out = (p_exec.stdout or "") + "\n" + (p_exec.stderr or "")
        m = re.search(r"__COLAB_RESULT_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_RESULT_JSON_END__", out, re.DOTALL)
        if not m:
            raise RuntimeError(f"Colab exec did not return JSON marker (rc={p_exec.returncode}): {out[-800:]}")
        res = json.loads(m.group(1))
        res["run_tag"] = run_tag
        res["gpu_target"] = gpu
        res["candidate_source"] = str(candidate_path)
        res["version_alignment_checked"] = ver_out
        res.update(compute_gpu_roofline(task_id, gpu, res.get("candidate_ms"), res.get("reference_ms")))
        out_json = COLAB_OUT_DIR / f"{run_tag}_{gpu}.json"
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return res
    finally:
        if started_session:
            try:
                _run_colab(["stop", "-s", session], timeout=60.0)
            except Exception:
                pass


def build_phase0_probe_payload() -> str:
    """Self-contained ~15s Colab probe checking GPU specs, versions, Triton JIT, deps, and ncu permission."""
    return '''import json, shutil, subprocess, traceback
res = {}
try:
    import torch, triton
    import triton.language as tl
    res["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        res["gpu_name"] = torch.cuda.get_device_name(0)
        res["compute_capability"] = f"{props.major}.{props.minor}"
        res["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        res["sm_count"] = int(props.multi_processor_count)
    res["torch_version"] = torch.__version__
    res["cuda_version"] = getattr(torch.version, "cuda", None)
    res["triton_version"] = triton.__version__
    for pkg in ("requests", "pydantic"):
        try:
            __import__(pkg)
            res[f"{pkg}_ok"] = True
        except Exception as e:
            res[f"{pkg}_ok"] = False
            res[f"{pkg}_err"] = str(e)

    # Triton JIT compile + numerical sanity check
    @triton.jit
    def _vadd_k(x_ptr, y_ptr, out_ptr, n, BS: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BS + tl.arange(0, BS)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        y = tl.load(y_ptr + offs, mask=m, other=0.0)
        tl.store(out_ptr + offs, x + y, mask=m)

    a = torch.randn(4096, device="cuda", dtype=torch.float32)
    b = torch.randn(4096, device="cuda", dtype=torch.float32)
    out = torch.empty_like(a)
    _vadd_k[(4,)](a, b, out, 4096, BS=1024)
    torch.cuda.synchronize()
    res["triton_jit_ok"] = bool(torch.allclose(out, a + b, atol=1e-5, rtol=1e-5))

    ncu_bin = shutil.which("ncu")
    res["ncu_path"] = ncu_bin
    if ncu_bin:
        try:
            p = subprocess.run(
                [ncu_bin, "--metrics", "launch__grid_size", "python3", "-c",
                 "import torch; x=torch.randn(1024,device='cuda'); (x+1).sum(); torch.cuda.synchronize()"],
                text=True, capture_output=True, timeout=30,
            )
            comb = (p.stdout or "") + "\\n" + (p.stderr or "")
            res["ncu_rc"] = p.returncode
            res["ncu_perm_ok"] = (p.returncode == 0 and "ERR_NVGPUCTRPERM" not in comb)
            res["ncu_note"] = comb.strip()[-350:]
        except Exception as e:
            res["ncu_perm_ok"] = False
            res["ncu_note"] = str(e)
    else:
        res["ncu_perm_ok"] = False
        res["ncu_note"] = "ncu not found in PATH"
except Exception as e:
    res["probe_error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-800:]

print("__COLAB_PROBE_JSON_BEGIN__")
print(json.dumps(res, ensure_ascii=False))
print("__COLAB_PROBE_JSON_END__")
'''


def _run_phase0_one_gpu(gpu: str, *, min_balance: float) -> dict[str, Any]:
    import colab_pi_backend as cpb

    before = cpb.colab_usage_snapshot()
    bal_before = before.get("balance_cu")
    if bal_before is not None and bal_before < min_balance:
        raise RuntimeError(f"Aborting {gpu} probe: balance {bal_before:.2f} CU < min_balance {min_balance:.2f} CU")

    session = f"p0_{gpu.lower()}_{int(time.time()) % 100000}"
    started = False
    entry: dict[str, Any] = {"gpu_target": gpu, "session": session, "balance_before_cu": bal_before}
    probe_file = COLAB_OUT_DIR / f"_phase0_{gpu.lower()}.py"
    COLAB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe_file.write_text(build_phase0_probe_payload(), encoding="utf-8")
    try:
        t0 = time.time()
        try:
            p_new = _run_colab(
                ["new", "-s", session, "--gpu", gpu],
                timeout=140.0,
                extra_env={"COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "5"},
            )
        except subprocess.TimeoutExpired as te:
            entry["available"] = False
            entry["refusal_reason"] = f"timeout after {te.timeout}s (possible backend 503/capacity)"
            return entry
        comb = ((p_new.stdout or "") + "\n" + (p_new.stderr or "")).strip()
        if p_new.returncode != 0:
            entry["available"] = False
            entry["refusal_reason"] = comb[-500:]
            return entry
        started = True
        entry["available"] = True
        entry["boot_s"] = round(time.time() - t0, 1)

        try:
            p_exec = _run_colab(["exec", "-s", session, "-f", str(probe_file), "--timeout", "180"], timeout=210.0)
        except subprocess.TimeoutExpired as te:
            entry["probe_parse_error"] = f"exec timeout after {te.timeout}s"
            return entry
        out = (p_exec.stdout or "") + "\n" + (p_exec.stderr or "")
        m = re.search(r"__COLAB_PROBE_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_PROBE_JSON_END__", out, re.DOTALL)
        if m:
            entry.update(json.loads(m.group(1)))
        else:
            entry["probe_parse_error"] = out[-500:]

        # Capture live rate_cu_per_hr while assignment is active
        live_usage = cpb.colab_usage_snapshot()
        entry["live_usage_active_assignments"] = live_usage.get("active_assignments")
        entry["live_rates_cu_per_hr"] = live_usage.get("rates_cu_per_hr")
        entry["live_usage_raw"] = live_usage.get("raw")
        return entry
    finally:
        probe_file.unlink(missing_ok=True)
        if started:
            try:
                _run_colab(["stop", "-s", session], timeout=60.0)
            except Exception:
                pass
        after = cpb.colab_usage_snapshot()
        entry["balance_after_cu"] = after.get("balance_cu")
        if bal_before is not None and after.get("balance_cu") is not None:
            entry["cu_spent"] = round(bal_before - float(after["balance_cu"]), 4)
        entry["active_assignments_after"] = after.get("active_assignments")


def run_phase0_probe(gpus: list[str], *, min_balance: float = 170.0) -> dict[str, Any]:
    import experience_v2_router as ev2_base
    import colab_pi_backend as cpb

    start_usage = cpb.colab_usage_snapshot()
    bal0 = start_usage.get("balance_cu")
    COLAB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = COLAB_OUT_DIR / "phase0_probe_report.json"

    def _save(results_list: list[dict[str, Any]], end_u: dict[str, Any]) -> dict[str, Any]:
        bal1 = end_u.get("balance_cu")
        rep = {
            "mode": "phase0-probe",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "ineligible_gpus_from_account": ["H100"],
            "balance_before_cu": bal0,
            "balance_after_cu": bal1,
            "total_cu_spent": round(float(bal0) - float(bal1), 4) if (bal0 is not None and bal1 is not None) else None,
            "active_assignments_end": end_u.get("active_assignments"),
            "gpus": results_list,
        }
        out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return rep

    results: list[dict[str, Any]] = []
    for raw_gpu in gpus:
        gpu = validate_gpu(raw_gpu)
        hw_prof = ev2_base.HARDWARE_PROFILES.get(COLAB_GPUS[gpu]["hw_scope"], {})
        rec = _run_phase0_one_gpu(gpu, min_balance=min_balance)
        rec["router_hw_profile_loaded"] = bool(hw_prof)
        results.append(rec)
        print(
            f"[phase0] {gpu}: avail={rec.get('available')} name={rec.get('gpu_name')} "
            f"vram={rec.get('vram_gb')}GB sm={rec.get('sm_count')} ncu={rec.get('ncu_perm_ok')} "
            f"rate={rec.get('live_rates_cu_per_hr')} spent={rec.get('cu_spent')}",
            flush=True,
        )
        _save(results, cpb.colab_usage_snapshot())

    end_usage = cpb.colab_usage_snapshot()
    return _save(results, end_usage)


def run_batch_zero_shot(
    gpu: str,
    task_ids: list[str],
    *,
    align_versions: bool = False,
    timing_trials: int = 100,
    min_balance: float = 40.0,
    existing_session: str | None = None,
) -> dict[str, Any]:
    """Run all listed task winners sequentially inside ONE Colab session on `gpu`."""
    import colab_pi_backend as cpb

    gpu = validate_gpu(gpu)
    before = cpb.colab_usage_snapshot()
    bal_before = before.get("balance_cu")
    if bal_before is not None and bal_before < min_balance:
        raise RuntimeError(f"Balance {bal_before:.2f} CU < min_balance {min_balance:.2f} CU")

    session = existing_session or f"zs_{gpu.lower()}_{int(time.time()) % 100000}"
    own_session = existing_session is None
    started = False
    task_results: list[dict[str, Any]] = []
    try:
        if own_session:
            p_new = _run_colab(["new", "-s", session, "--gpu", gpu], timeout=240.0)
            comb = ((p_new.stdout or "") + "\n" + (p_new.stderr or "")).strip()
            if p_new.returncode != 0:
                raise RuntimeError(f"colab new failed for {gpu}: {comb[-500:]}")
            started = True

        probe = COLAB_OUT_DIR / f"_probe_{session}.py"
        COLAB_OUT_DIR.mkdir(parents=True, exist_ok=True)
        probe.write_text("import torch, triton; print(torch.__version__, triton.__version__)\n", encoding="utf-8")
        p_ver = _run_colab(["exec", "-s", session, "-f", str(probe)], timeout=180.0)
        probe.unlink(missing_ok=True)
        ver_out = (p_ver.stdout or "").strip()
        if align_versions and (SERVER_TORCH_TARGET not in ver_out or SERVER_TRITON_TARGET not in ver_out):
            _run_colab(["install", "-s", session, f"torch=={SERVER_TORCH_TARGET}", f"triton=={SERVER_TRITON_TARGET}"], timeout=600.0)

        for tid in task_ids:
            rel_cand = DEFAULT_WINNERS.get(tid)
            if not rel_cand:
                task_results.append({"task_id": tid, "skipped": True, "reason": "no DEFAULT_WINNERS entry"})
                continue
            cand = V3_PROBE / "runs/baseline1" / rel_cand
            if not cand.is_file():
                task_results.append({"task_id": tid, "skipped": True, "reason": f"missing {cand}"})
                continue
            ref_path = KB_ROOT / TASK_REL_PATHS[tid]
            payload = build_colab_payload(ref_path, cand, tid, timing_trials=timing_trials)
            payload_file = COLAB_OUT_DIR / f"_payload_batch_{tid}_{gpu}.py"
            payload_file.write_text(payload, encoding="utf-8")
            try:
                p_exec = _run_colab(["exec", "-s", session, "-f", str(payload_file), "--timeout", "600"], timeout=660.0)
                out = (p_exec.stdout or "") + "\n" + (p_exec.stderr or "")
                m = re.search(r"__COLAB_RESULT_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_RESULT_JSON_END__", out, re.DOTALL)
                if not m:
                    task_results.append({"task_id": tid, "all_pass": False, "error": out[-500:]})
                    continue
                res = json.loads(m.group(1))
                res["gpu_target"] = gpu
                res["candidate_source"] = str(cand)
                res["version_alignment_checked"] = ver_out
                res.update(compute_gpu_roofline(tid, gpu, res.get("candidate_ms"), res.get("reference_ms")))
                task_results.append(res)
            finally:
                payload_file.unlink(missing_ok=True)
    finally:
        if started:
            try:
                _run_colab(["stop", "-s", session], timeout=60.0)
            except Exception:
                pass
    after = cpb.colab_usage_snapshot()
    bal_after = after.get("balance_cu")
    report = {
        "mode": "batch-zero-shot",
        "gpu_target": gpu,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "balance_before_cu": bal_before,
        "balance_after_cu": bal_after,
        "cu_spent": round(float(bal_before) - float(bal_after), 4) if (bal_before is not None and bal_after is not None) else None,
        "active_assignments_end": after.get("active_assignments"),
        "results": task_results,
    }
    out_json = COLAB_OUT_DIR / f"batch_zero_shot_{gpu.lower()}.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="single", choices=("single", "phase0-probe", "batch-zero-shot"))
    ap.add_argument("--task-id", default=None, choices=sorted(TASK_REL_PATHS.keys()))
    ap.add_argument("--tasks", default="L1_P48,L1_P51,L1_P52,L1_P40,L1_P88,L1_P47,L1_P53,L2_P99")
    ap.add_argument("--gpu", default=None, help="Colab GPU: T4 | L4 | A100 | H100")
    ap.add_argument("--gpus", default="T4,L4,A100,H100", help="Comma-separated GPUs for phase0-probe")
    ap.add_argument("--min-balance", type=float, default=170.0, help="Hard CU floor before starting a Colab session")
    ap.add_argument("--candidate", type=Path, default=None, help="Path to candidate kernel.py (defaults to best A30 v2.1 winner)")
    ap.add_argument("--generate-with-gpt61", action="store_true", help="Also generate & benchmark a candidate via local 13425 auto/gpt-6.1-sol")
    ap.add_argument("--align-versions", action="store_true", help="Align Colab torch/triton to MyProject (2.9.1 / 3.5.1)")
    ap.add_argument("--timing-trials", type=int, default=100)
    ap.add_argument("--dry-run-payload", action="store_true", help="Generate & validate payloads offline without creating a Colab runtime")
    args = ap.parse_args()

    if args.mode == "phase0-probe":
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        rep = run_phase0_probe(gpu_list, min_balance=args.min_balance)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "batch-zero-shot":
        if not args.gpu:
            ap.error("--gpu is required for --mode batch-zero-shot")
        t_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
        rep = run_batch_zero_shot(
            args.gpu, t_list,
            align_versions=args.align_versions,
            timing_trials=args.timing_trials,
            min_balance=args.min_balance,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if not args.task_id or not args.gpu:
        ap.error("--task-id and --gpu are required for --mode single")

    gpu = validate_gpu(args.gpu)
    cand = args.candidate
    if cand is None and args.task_id in DEFAULT_WINNERS:
        cand = V3_PROBE / "runs/baseline1" / DEFAULT_WINNERS[args.task_id]
    if cand is None or not cand.is_file():
        raise FileNotFoundError(f"Candidate kernel not found for {args.task_id}: {cand}")

    results: list[dict[str, Any]] = []
    results.append(run_bench_on_colab(
        args.task_id, cand, gpu,
        run_tag=f"{args.task_id}_ds_winner",
        align_versions=args.align_versions,
        timing_trials=args.timing_trials,
        dry_run_payload=args.dry_run_payload,
    ))

    if args.generate_with_gpt61:
        ref_path = KB_ROOT / TASK_REL_PATHS[args.task_id]
        gpt61_cand = COLAB_OUT_DIR / f"gpt61_candidates/{args.task_id}_{gpu}_gpt61.py"
        generate_candidate_with_gpt61(args.task_id, ref_path, gpu, out_path=gpt61_cand)
        results.append(run_bench_on_colab(
            args.task_id, gpt61_cand, gpu,
            run_tag=f"{args.task_id}_gpt61",
            align_versions=args.align_versions,
            timing_trials=args.timing_trials,
            dry_run_payload=args.dry_run_payload,
        ))

    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
