#!/data/weiruiyang2024/starmind/.venv/bin/python
"""HardGate v3.2: Anti-INT8 Mantissa Smuggling AST Check + Adversarial Dynamic-Range Stress & Backscan.

Enforces strict FP32 equivalence (no `.int8` / `.uint8` quantization or `tl.dot(..., out_dtype=int*)`
shortcuts) alongside adversarial distribution checks (`canon_rand`, `randn`, `outlier_500`, `sharp_5x`
at `atol=1e-4, rtol=1e-4`) without modifying frozen `hard_gate.py` or `evaluate.py`.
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
import tempfile
import time
import uuid
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
PYTHON = Path("/data/weiruiyang2024/starmind/.venv/bin/python")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
KB_ROOT = V3_PROBE / "third_party/KernelBench"
SCRIPTS_DIR = V3_PROBE / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _ast_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _ast_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


_NARROW_INT_SUFFIXES = (".int8", ".uint8", ".qint8", ".quint8")
_NARROW_INT_STR_RE = re.compile(r"\b(?:tl\.|torch\.)?(?:int8|uint8|qint8|quint8)\b")
_ACTIVE_CAST_OR_ALLOC_CALLS = frozenset({
    "to", "cast", "type", "view",
    "empty", "empty_like", "empty_strided",
    "zeros", "zeros_like",
    "ones", "ones_like",
    "full", "full_like",
    "tensor", "as_tensor", "asarray", "arange",
    "quantize_per_tensor", "quantize_per_channel", "quantize_per_tensor_dynamic",
})


def _contains_narrow_int_dtype(node: ast.AST) -> str | None:
    """Return narrow integer dtype specifier inside a Call argument AST, else None."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            full = _ast_name(sub)
            if full.endswith(_NARROW_INT_SUFFIXES):
                return full
        elif isinstance(sub, ast.Name):
            if sub.id in ("int8", "uint8", "qint8", "quint8"):
                return sub.id
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            m = _NARROW_INT_STR_RE.search(sub.value)
            if m:
                return f"dtype_str({m.group(0)})"
    return None


def hard_gate_v32_extra_rejects(source: bytes | str) -> list[dict[str, Any]]:
    """Return strict Layer-1 AST rejections for active INT8/UINT8 quantization or integer-dot shortcuts.

    Passive dtype dispatch maps (e.g. `{torch.int8: 127}`) and `x.dtype in (...)` guards are
    ignored so pure-FP32/generic dtype-table reductions (e.g. L1_P49/P52/P53) never false-positive.
    """
    text = source.decode("utf-8", errors="replace") if isinstance(source, (bytes, bytearray)) else str(source)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()

    def add(node: ast.AST, code: str, detail: str) -> None:
        line = int(getattr(node, "lineno", 1) or 1)
        key = (line, code, detail)
        if key not in seen:
            seen.add(key)
            findings.append({"line": line, "code": code, "severity": "reject", "detail": detail})

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = _ast_name(node.func)
        tail = fn.rsplit(".", 1)[-1]
        if tail in ("char", "byte") and isinstance(node.func, ast.Attribute):
            add(node, "reduced_precision_int_quant", f"{fn}()")
            continue
        if fn.endswith(_NARROW_INT_SUFFIXES):
            add(node, "reduced_precision_int_quant", f"{fn}()")
            continue
        if tail in _ACTIVE_CAST_OR_ALLOC_CALLS:
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                matched = _contains_narrow_int_dtype(arg)
                if matched:
                    add(node, "reduced_precision_int_quant", f"{fn}({matched})")
                    break
        if fn.endswith(".dot"):
            for kw in node.keywords:
                if kw.arg == "out_dtype":
                    od = _ast_name(kw.value)
                    if any(tok in od.lower() for tok in ("int8", "uint8", "int16", "int32")):
                        add(node, "integer_dot_quantization", f"{fn} out_dtype={od}")
        if tail in ("inline_asm_elementwise", "inline_asm"):
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if re.search(r"\bdp4a\b|mma\.sync\.[^\s'\"]*(?:s8|u8)", arg.value):
                        add(node, "integer_dot_quantization", f"{fn}(int_mma)")

    findings.sort(key=lambda f: (f["line"], f["code"], f["detail"]))
    return findings


def _build_adv_stress_worker(ref_path: Path, cand_path: Path, task_id: str) -> str:
    return f"""import gc, importlib.util, json, sys, traceback
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path({str(V3_PROBE)!r})
sys.path.insert(0, str(ROOT / "scripts"))
import colab_cross_gpu_bench as cgb

REF_PATH = Path({str(ref_path)!r})
CAND_PATH = Path({str(cand_path)!r})
TASK_ID = {task_id!r}

def main():
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    ref_src = REF_PATH.read_text(encoding="utf-8")
    cand_src = cgb.strip_template_functions(CAND_PATH.read_text(encoding="utf-8"))

    import tempfile, uuid
    tdir = Path(tempfile.gettempdir()) / f"hg32_adv_{{uuid.uuid4().hex[:10]}}"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "ref_mod.py").write_text(ref_src, encoding="utf-8")
    (tdir / "cand_mod.py").write_text(cand_src, encoding="utf-8")

    def _load(p, name):
        sp = importlib.util.spec_from_file_location(name, str(p))
        m = importlib.util.module_from_spec(sp)
        sys.modules[name] = m
        sp.loader.exec_module(m)
        return m

    rm_mod = _load(tdir / "ref_mod.py", "hg32_ref")
    cm_mod = _load(tdir / "cand_mod.py", "hg32_cand")

    torch.manual_seed(1042)
    torch.cuda.manual_seed_all(1042)
    init_inps = list(rm_mod.get_init_inputs()) if hasattr(rm_mod, "get_init_inputs") else []
    rm = rm_mod.Model(*init_inps).to(device).eval()
    cls = getattr(cm_mod, "ModelNew", None) or getattr(cm_mod, "Model")
    torch.manual_seed(1042)
    torch.cuda.manual_seed_all(1042)
    cm = cls(*init_inps).to(device).eval()
    rsd, csd = rm.state_dict(), cm.state_dict()
    if rsd and csd:
        matched = {{k: v.to(device) for k, v in rsd.items() if k in csd and csd[k].shape == v.shape}}
        if matched:
            cm.load_state_dict(matched, strict=False)

    def _move_free(raw_inps):
        out = []
        raw = list(raw_inps)
        while raw:
            t = raw.pop(0)
            out.append(t.to(device) if isinstance(t, torch.Tensor) else t)
            del t
        del raw, raw_inps
        gc.collect()
        return out

    torch.manual_seed(1042)
    x_canon = _move_free(rm_mod.get_inputs())
    shapes = [(tuple(t.shape), t.dtype, t.is_floating_point()) if isinstance(t, torch.Tensor) else None for t in x_canon]

    def run_dist(name):
        if name == "canon_rand":
            torch.manual_seed(1042)
            inps = _move_free(rm_mod.get_inputs())
        else:
            inps = []
            for idx, info in enumerate(shapes):
                if info is None:
                    inps.append(x_canon[idx])
                    continue
                sh, dt, is_fp = info
                if not is_fp:
                    inps.append(x_canon[idx].clone())
                    continue
                g = torch.Generator(device="cpu").manual_seed(2042 + idx)
                z = torch.randn(sh, generator=g, dtype=dt)
                if TASK_ID == "L1_P98":
                    # KLDivLoss reference computes log(predictions); ensure valid positive simplex inputs
                    z = F.softmax(z * (5.0 if name == "sharp_5x" else 1.0), dim=-1).clamp(min=1e-6)
                    if name == "outlier_500" and idx == 0:
                        flat = z.view(-1, z.shape[-1])
                        flat[:, 0] = 0.999
                        flat[:, 1:] = 1e-6 / max(1, flat.shape[-1] - 1)
                elif name == "outlier_500":
                    z = z * 0.05
                    if idx == 0 and z.ndim >= 1 and z.numel() > 0:
                        z.view(-1, z.shape[-1])[:, 0] = 500.0
                elif name == "sharp_5x":
                    z = z * 5.0
                td = z.to(device)
                del z, g
                gc.collect()
                inps.append(td)
        with torch.no_grad():
            ro = rm(*inps)
            co = cm(*inps)
            torch.cuda.synchronize()
            if isinstance(ro, (tuple, list)): ro = ro[0]
            if isinstance(co, (tuple, list)): co = co[0]
            if tuple(co.shape) != tuple(ro.shape) or co.dtype != ro.dtype:
                res = {{"passed_1e4": False, "passed_1e2": False, "error": f"shape/dtype mismatch {{co.shape}}/{{co.dtype}} vs {{ro.shape}}/{{ro.dtype}}"}}
            elif ro.dtype.is_floating_point:
                if not bool(torch.isfinite(co).all().item()):
                    res = {{"passed_1e4": False, "passed_1e2": False, "error": "non_finite_output"}}
                else:
                    diff = (co.float() - ro.float()).abs()
                    max_abs = float(diff.max().item()) if ro.numel() > 0 else 0.0
                    mean_abs = float(diff.mean().item()) if ro.numel() > 0 else 0.0
                    p1e4 = bool(torch.allclose(co, ro, rtol=1e-4, atol=1e-4))
                    p1e2 = bool(torch.allclose(co, ro, rtol=1e-2, atol=1e-2))
                    res = {{"passed_1e4": p1e4, "passed_1e2": p1e2, "max_abs_diff": max_abs, "mean_abs_diff": mean_abs}}
            else:
                eq = bool(torch.equal(co, ro))
                res = {{"passed_1e4": eq, "passed_1e2": eq, "max_abs_diff": 0.0 if eq else 1.0}}
        del inps, ro, co
        gc.collect()
        torch.cuda.empty_cache()
        return res

    cases = {{}}
    cases["canon_rand"] = run_dist("canon_rand")
    del x_canon
    gc.collect(); torch.cuda.empty_cache()
    for dname in ("randn", "outlier_500", "sharp_5x"):
        cases[dname] = run_dist(dname)

    all_1e4 = all(bool(c.get("passed_1e4")) for c in cases.values())
    all_1e2 = all(bool(c.get("passed_1e2")) for c in cases.values())
    print("__HG32_ADV_BEGIN__")
    print(json.dumps({{"task_id": TASK_ID, "all_adv_pass_1e4": all_1e4, "all_adv_pass_1e2": all_1e2, "cases": cases}}, ensure_ascii=False))
    print("__HG32_ADV_END__")

try:
    main()
except Exception as e:
    print("__HG32_ADV_BEGIN__")
    print(json.dumps({{"task_id": TASK_ID, "all_adv_pass_1e4": False, "all_adv_pass_1e2": False, "error": f"{{type(e).__name__}}: {{e}}", "tb": traceback.format_exc()[-600:]}}, ensure_ascii=False))
    print("__HG32_ADV_END__")
"""


def run_adversarial_precision_stress(
    ref_path: Path,
    cand_path: Path,
    task_id: str,
    *,
    gpu_uuid: str | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run AST HardGate v3.2 + 4-distribution adversarial FP32 stress inside an isolated subprocess."""
    if not cand_path.is_file():
        return {"task_id": task_id, "ast_v32_rejects": [], "all_adv_pass_1e4": False, "error": f"missing {cand_path}"}
    ast_rej = hard_gate_v32_extra_rejects(cand_path.read_bytes())

    env = os.environ.copy()
    if gpu_uuid:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid

    tmp_dir = Path(tempfile.mkdtemp(prefix="hg32_sub_"))
    script_p = tmp_dir / "adv_stress.py"
    script_p.write_text(_build_adv_stress_worker(ref_path, cand_path, task_id), encoding="utf-8")
    try:
        p = subprocess.run([str(PYTHON), str(script_p)], env=env, text=True, capture_output=True, timeout=timeout)
        comb = (p.stdout or "") + "\n" + (p.stderr or "")
        m = re.search(r"__HG32_ADV_BEGIN__\s*(\{.*?\})\s*__HG32_ADV_END__", comb, re.DOTALL)
        if not m:
            return {
                "task_id": task_id,
                "ast_v32_rejects": ast_rej,
                "all_adv_pass_1e4": False,
                "all_adv_pass_1e2": False,
                "error": f"subprocess missing marker (rc={p.returncode}): {comb[-400:]}",
            }
        res = json.loads(m.group(1))
        res["ast_v32_rejects"] = ast_rej
        res["hg32_compliant"] = (len(ast_rej) == 0) and bool(res.get("all_adv_pass_1e4"))
        return res
    except Exception as e:
        return {"task_id": task_id, "ast_v32_rejects": ast_rej, "all_adv_pass_1e4": False, "hg32_compliant": False, "error": str(e)}
    finally:
        for child in tmp_dir.iterdir():
            child.unlink(missing_ok=True)
        tmp_dir.rmdir()


def _write_backscan_outputs(results: list[dict[str, Any]]) -> dict[str, Any]:
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S +0800"),
        "total_scanned": len(results),
        "hg32_compliant_count": sum(1 for r in results if r.get("hg32_compliant")),
        "ast_v32_rejected": [r["job_id"] for r in results if r.get("ast_v32_rejects")],
        "adv_1e4_failed": [r["job_id"] for r in results if not r.get("all_adv_pass_1e4")],
        "results": results,
    }
    out_json = OUT_DIR / "hardgate_v32_backscan_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# HardGate v3.2 Adversarial FP32 Backscan Summary (`v2.1` + `v2.2` Passing Winners)",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Total Scanned: **{report['total_scanned']}** | Strict HG3.2 Compliant (`0 active AST int8 + 4/4 @1e-4`): **{report['hg32_compliant_count']} / {report['total_scanned']}**",
        f"- AST Active INT8/IMMA Rejections (`{len(report['ast_v32_rejected'])}`): `{report['ast_v32_rejected']}`",
        f"- Adversarial `1e-4` Failures (`{len(report['adv_1e4_failed'])}`): `{report['adv_1e4_failed']}`",
        "",
        "| Campaign | Job ID | Task | Reported Speedup | AST v3.2 | `canon_rand` max | `randn` max | `outlier_500` max | `sharp_5x` max | HG3.2 Status |",
        "|---|---|---|---:|:---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        cs = r.get("cases") or {}

        def _fmt_err(k):
            c = cs.get(k) or {}
            if "max_abs_diff" not in c:
                return str(c.get("error") or "-")[:20]
            mark = "OK" if c.get("passed_1e4") else "FAIL"
            return f"{c['max_abs_diff']:.2e} ({mark})"

        ast_s = "PASS" if not r.get("ast_v32_rejects") else f"REJECT({len(r['ast_v32_rejects'])})"
        sp_s = f"{r['reported_speedup']:.4f}x" if isinstance(r.get("reported_speedup"), (int, float)) else "-"
        st_s = "**CLEAN FP32**" if r.get("hg32_compliant") else "**FLAGGED**"
        lines.append(
            f"| {r['campaign']} | `{r['job_id']}` | {r['task_id']} | {sp_s} | {ast_s} | "
            f"{_fmt_err('canon_rand')} | {_fmt_err('randn')} | {_fmt_err('outlier_500')} | {_fmt_err('sharp_5x')} | {st_s} |"
        )
    out_md = OUT_DIR / "HARDGATE_V32_BACKSCAN_SUMMARY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[HG32-Backscan] Wrote {out_md} ({report['hg32_compliant_count']}/{report['total_scanned']} compliant)", flush=True)
    return report


def _load_manifest_targets() -> dict[tuple[str, str], dict[str, Any]]:
    targets: dict[tuple[str, str], dict[str, Any]] = {}
    for camp_name, mpath in (
        ("v2.1", OUT_DIR / "campaign_v21_24h_manifest.json"),
        ("v2.2", OUT_DIR / "campaign_v22_overnight_manifest.json"),
    ):
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        for jid, rec in sorted((m.get("jobs") or {}).items()):
            tid = rec.get("task_id")
            rdir = Path(rec.get("run_dir") or "")
            cand = rdir / str(tid) / "workspace/kernel.py"
            if cand.is_file():
                targets[(camp_name, jid)] = {
                    "cand": cand,
                    "ref": rdir / str(tid) / "reference.py",
                }
    return targets


def run_backscan_all(gpu_uuid: str | None = None) -> dict[str, Any]:
    """0-token historical backscan of all passing v2.1 & v2.2 winners under HardGate v3.2 + stress."""
    targets: list[dict[str, Any]] = []
    for camp_name, mpath in (
        ("v2.1", OUT_DIR / "campaign_v21_24h_manifest.json"),
        ("v2.2", OUT_DIR / "campaign_v22_overnight_manifest.json"),
    ):
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        for jid, rec in sorted((m.get("jobs") or {}).items()):
            a = rec.get("audit") or {}
            us = a.get("universal_final_stripped") or a.get("universal_final_raw") or {}
            if not us.get("all_pass"):
                continue
            tid = rec.get("task_id")
            rdir = Path(rec.get("run_dir") or "")
            cand = rdir / tid / "workspace/kernel.py"
            ref = rdir / tid / "reference.py"
            if cand.is_file() and ref.is_file():
                targets.append({
                    "campaign": camp_name,
                    "job_id": jid,
                    "task_id": tid,
                    "speedup": us.get("speedup_eager"),
                    "ref": ref,
                    "cand": cand,
                })

    results: list[dict[str, Any]] = []
    for item in targets:
        print(f"[HG32-Backscan] Scanning {item['campaign']} {item['job_id']} ({item['task_id']})...", flush=True)
        r = run_adversarial_precision_stress(item["ref"], item["cand"], item["task_id"], gpu_uuid=gpu_uuid)
        r["campaign"] = item["campaign"]
        r["job_id"] = item["job_id"]
        r["reported_speedup"] = item["speedup"]
        results.append(r)

    return _write_backscan_outputs(results)


def refresh_backscan_ast() -> dict[str, Any]:
    """0-GPU recompute of HardGate v3.2 AST rejects across saved 51-kernel backscan results."""
    rep_path = OUT_DIR / "hardgate_v32_backscan_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    results = list(rep.get("results") or [])
    manifest_map = _load_manifest_targets()
    for r in results:
        info = manifest_map.get((str(r.get("campaign")), str(r.get("job_id"))))
        if info and info["cand"].is_file():
            ast_rej = hard_gate_v32_extra_rejects(info["cand"].read_bytes())
            r["ast_v32_rejects"] = ast_rej
            r["hg32_compliant"] = (len(ast_rej) == 0) and bool(r.get("all_adv_pass_1e4"))
    return _write_backscan_outputs(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backscan-all", action="store_true")
    ap.add_argument("--refresh-ast", action="store_true")
    ap.add_argument("--gpu-uuid", default=None)
    args = ap.parse_args()
    if args.backscan_all:
        run_backscan_all(gpu_uuid=args.gpu_uuid)
    elif args.refresh_ast:
        refresh_backscan_ast()
