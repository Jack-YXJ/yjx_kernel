#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Autonomous 2-Stage 4x A30 Pipeline (Zero edits to teammate repos or frozen files):

Stage A (0 LLM tokens, ~5-10 min across 4 idle A30s):
  - Strictly read-only reads Ryan's 50 deduplicated promoted candidates & 120 offline rows
    from `/data/weiruiyang2024/starmind/runs/ryan-alignment-20261207/`.
  - Fixes all 4 known defects in our own isolated copy under
    `/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/ryan_readonly_alignment_20261208/`:
      1) Adds `--ro-bind` for `V3_PROBE` so `colab_cross_gpu_bench` imports cleanly (`OK 13`).
      2) Runs all 4 idle A30 GPUs in parallel with per-GPU locking & interference requeue.
      3) Preserves `eager_ref_latency_us`, `final_cand_latency_us`, `speedup_vs_eager`,
         and `a30_roofline_pct` even when `strict` passes and `hg32` 4-dist fails
         (`passed_strict_failed_hg32` with diagnostic notes).
      4) Emits final 120-row `ryan_main12_holdout_aligned_metrics.csv` + `STAGE_A_SUMMARY.md`.

Stage B (Auto-starts immediately after Stage A completes, across up to 4 idle A30s):
  - Runs the formal Wave A 3-arm controlled ablation matrix (6 tasks x 3 arms x rep1 = 18 runs):
      Tasks : L1_P47, L1_P48, L1_P44, L1_P40, L1_P88, L2_P99
      Arms  : EXP_OFF, FLAT_LOTO (passive list/load_notes on same 64-card FP32 clean LOTO bank),
              V22_LOTO (full v2.2 hw-parametric + Ep1 Abstain + 4-bucket dynamic playbook)
      Frozen: deepseek-flash (high) via 127.0.0.1:18724, 3 ep / 10M tokens / seed 42,
              HardGate v3 + v3.2 anti-INT8 + OOD smoke, read-only bank (`STARMIND_SKIP_POST_EXTRACTION=1`).
  - After every promoted run, extracts exact `last_promotion["promotion_commit"]` via `git show`
    and executes `strict_universal_final_eval.py` (seed=1042, 100 trials, --strip-template)
    + `hard_gate_v32` static AST & 4-dist precision stress on the same leased A30.
  - Continuously writes `waveA_3arm_manifest.json`, `waveA_3arm_aligned_metrics.csv`, and
    `WAVE_A_3ARM_SUMMARY.md` under
    `/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/waveA_3arm_ablation_20261208/`.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
RYAN_SRC_OUT = Path("/data/weiruiyang2024/starmind/runs/ryan-alignment-20261207")
PYTHON = Path("/data/weiruiyang2024/starmind/.venv/bin/python")
KB_ROOT = V3_PROBE / "third_party/KernelBench"
LOG_DIR = V3_PROBE / "logs"

STAGE_A_DIR = V3_PROBE / "audits/ryan_readonly_alignment_20261208"
STAGE_A_FROZEN = STAGE_A_DIR / "protocol"
STAGE_A_EVALS = STAGE_A_DIR / "evaluations"

STAGE_B_DIR = V3_PROBE / "audits/waveA_3arm_ablation_20261208"
STAGE_B_ROUTED = STAGE_B_DIR / "routed_snapshots"
STAGE_B_MANIFEST = STAGE_B_DIR / "waveA_3arm_manifest.json"
STAGE_B_LOCK = STAGE_B_DIR / ".waveA_queue.lock"
STAGE_B_CSV = STAGE_B_DIR / "waveA_3arm_aligned_metrics.csv"
STAGE_B_SUMMARY = STAGE_B_DIR / "WAVE_A_3ARM_SUMMARY.md"

PIPELINE_STATE = V3_PROBE / "audits/pipeline_stageA_stageB_20261208_state.json"

EXPECTED_HG_SHA256 = "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f"
EXPECTED_EVAL_SHA256 = "4f299c5db60a7e6009c4989d7789a0275b6313a6899dc6d1520d67255e264b5f"

BANK_FP32_CLEAN = V3_PROBE / "audits/experience_v2_20261125/task2_libraries/experience_v22_bank_fp32_clean.json"

sys.path.insert(0, str(V3_PROBE / "scripts"))
if str(V3_PROBE) not in sys.path:
    sys.path.insert(0, str(V3_PROBE))

import run_starmind_gpt_queue as qlib
import run_48h_campaign as camp
import run_task2_ds_ablations as t2
import run_v22_overnight_multigpu as v22w
import experience_v2_v22 as ev22
import hard_gate_v32 as hg32

BLAS = ("aten.mm.default", "aten.bmm.default", "aten.addmm.default")
STAGE_A_CORE = (
    "L1_P88", "L2_P99", "L1_P47", "L1_P48", "L1_P49", "L1_P40",
    "L1_P36", "L2_P63", "L2_P76", "L2_P86",
)
STAGE_A_FIELDS = (
    "batch_name arm_raw task_id budget_slice episodes_used total_confirmed_tokens usage_status "
    "promotions_count first_promotion_episode first_promotion_tokens final_promotion_commit "
    "final_candidate_sha256 uses_aten_blas strict_pure_triton_pass hg_v32_static_pass "
    "hg_v32_4dist_pass ood_noncontig_pass eager_ref_latency_us final_cand_latency_us "
    "speedup_vs_eager a30_roofline_pct list_notes_calls load_notes_calls loaded_card_count "
    "loaded_card_ids notes source_run source_usage_status prefix_budget_status "
    "prefix_stop_reason prefix_stop_at_utc first_over_cap_confirmed_total unknown_receipt_count "
    "unknown_receipt_reasons budget_retry_exhausted first_promotion_token_status "
    "final_promotion_episode final_promotion_tokens final_promotion_token_status "
    "original_outcome strict_eval_status strict_eval_id strict_eval_json experience_usage_status"
).split()

STAGE_B_CSV_FIELDS = (
    "batch_name arm rep task_id episodes_used total_confirmed_tokens usage_status "
    "promotions_count first_promotion_episode first_promotion_tokens final_promotion_commit "
    "final_candidate_sha256 uses_aten_blas strict_pure_triton_pass hg_v32_static_pass "
    "hg_v32_4dist_pass ood_noncontig_pass eager_ref_latency_us final_cand_latency_us "
    "speedup_vs_eager a30_roofline_pct list_notes_calls load_notes_calls loaded_card_count "
    "loaded_card_ids dynamic_inject_triggers notes"
).split()

STRESS_WORKER = """from pathlib import Path
import json
import sys
from hard_gate_v32 import run_adversarial_precision_stress

ref, candidate, task, output = sys.argv[1:]
result = run_adversarial_precision_stress(Path(ref), Path(candidate), task, timeout=300)
Path(output).write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
"""

STAGE_B_TASK_CFG: dict[str, dict[str, Any]] = {
    "L1_P47": {
        "rel": "KernelBench/level1/47_Sum_reduction_over_a_dimension.py",
        "shield_mib": 4000,
        "audit_shield_mib": 4000,
        "roofline_ms": 9.2068,
        "bound": "MEM",
        "dynamic_demand": False,
    },
    "L1_P48": {
        "rel": "KernelBench/level1/48_Mean_reduction_over_a_dimension.py",
        "shield_mib": 4000,
        "audit_shield_mib": 4000,
        "roofline_ms": 9.2068,
        "bound": "MEM",
        "dynamic_demand": False,
    },
    "L1_P44": {
        "rel": "KernelBench/level1/44_Average_Pooling_1D.py",
        "shield_mib": 2000,
        "audit_shield_mib": 2000,
        "roofline_ms": 4.6034,
        "bound": "MEM",
        "dynamic_demand": False,
    },
    "L1_P40": {
        "rel": "KernelBench/level1/40_LayerNorm.py",
        "shield_mib": 15500,
        "audit_shield_mib": 15000,
        "roofline_ms": 0.5754,
        "bound": "MEM",
        "dynamic_demand": False,
    },
    "L1_P88": {
        "rel": "KernelBench/level1/88_MinGPTNewGelu.py",
        "shield_mib": 14000,
        "audit_shield_mib": 14000,
        "roofline_ms": 0.5754,
        "bound": "MEM",
        "dynamic_demand": False,
    },
    "L2_P99": {
        "rel": "KernelBench/level2/99_Matmul_GELU_Softmax.py",
        "shield_mib": 14000,
        "audit_shield_mib": 14000,
        "roofline_ms": 13.3177,
        "bound": "COMPUTE",
        "dynamic_demand": True,
    },
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def csv_val(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    return str(v)


def verify_frozen_integrity() -> None:
    hg_sha = sha_bytes((V3_PROBE / "baseline/kernelbench/hard_gate.py").read_bytes())
    ev_sha = sha_bytes((V3_PROBE / "baseline/kernelbench/evaluate.py").read_bytes())
    assert hg_sha == EXPECTED_HG_SHA256, f"hard_gate.py SHA mismatch: {hg_sha}"
    assert ev_sha == EXPECTED_EVAL_SHA256, f"evaluate.py SHA mismatch: {ev_sha}"
    assert BANK_FP32_CLEAN.is_file(), f"Missing clean bank: {BANK_FP32_CLEAN}"
    assert (RYAN_SRC_OUT / "evaluation_jobs.json").is_file(), "Missing Ryan evaluation_jobs.json"
    assert (RYAN_SRC_OUT / "offline_rows.json").is_file(), "Missing Ryan offline_rows.json"


# ==============================================================================
# STAGE A: 0-LLM 4x A30 Read-Only Re-Eval of Ryan's 50 Deduplicated Candidates
# ==============================================================================
def _replace_one(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Unexpected evaluator text near {old!r}")
    return source.replace(old, new, 1)


def freeze_stage_a_protocol() -> None:
    STAGE_A_FROZEN.mkdir(parents=True, exist_ok=True)
    scripts = V3_PROBE / "scripts"
    strict_bytes = (scripts / "strict_universal_final_eval.py").read_bytes()
    hg_bytes = (scripts / "hard_gate_v32.py").read_bytes()
    (STAGE_A_FROZEN / "strict_original.py").write_bytes(strict_bytes)
    (STAGE_A_FROZEN / "hard_gate_v32.py").write_bytes(hg_bytes)
    text = strict_bytes.decode("utf-8")
    text = _replace_one(
        text,
        "    disallowed_ops: list[str] = []",
        f"    observed_blas: set[str] = set()\n    blas = frozenset({BLAS!r})\n"
        "    allowed_ops = ALLOWED_ATEN_OPS\n"
        "    if os.environ.get('RYAN_ALLOW_L2_BLAS') == '1' and task_id.startswith('L2_'):\n"
        "        allowed_ops = allowed_ops | blas\n    disallowed_ops: list[str] = []",
    )
    text = _replace_one(
        text,
        "            if name not in ALLOWED_ATEN_OPS:",
        "            if name in blas:\n                observed_blas.add(name)\n"
        "            if name not in allowed_ops:",
    )
    text = _replace_one(
        text,
        '            "cases_passed": sum(1 for c in case_results if c["passed"]),',
        '            "cases": case_results,\n            "observed_blas": sorted(observed_blas),\n'
        '            "cases_passed": sum(1 for c in case_results if c["passed"]),',
    )
    text = _replace_one(
        text,
        '        "cases_passed": len(case_results),',
        '        "cases": case_results,\n        "observed_blas": sorted(observed_blas),\n'
        '        "cases_passed": len(case_results),',
    )
    derived = text.encode("utf-8")
    (STAGE_A_FROZEN / "strict_evaluation.py").write_bytes(derived)
    (STAGE_A_FROZEN / "stress_worker.py").write_bytes(STRESS_WORKER.encode("utf-8"))
    for p in STAGE_A_FROZEN.glob("*.py"):
        compile(p.read_bytes(), str(p), "exec")
    write_json_atomic(STAGE_A_FROZEN / "protocol.json", {
        "strict_probe_sha256": sha_bytes(strict_bytes),
        "strict_with_case_reporting_sha256": sha_bytes(derived),
        "hardgate_v32_sha256": sha_bytes(hg_bytes),
        "python": str(PYTHON),
        "seed": 1042,
        "timing_trials": 100,
        "hybrid_extra_allowed_ops": list(BLAS),
        "readonly_source": str(RYAN_SRC_OUT),
        "output_dir": str(STAGE_A_DIR),
    })


def stage_a_isolation(python_base: str, work: Path, source: Path | None = None, index: int | None = None) -> list[str]:
    cmd = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", "/sys", "/sys",
    ]
    for path in (
        "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ld.so.cache",
        "/etc/alternatives", str(PYTHON.parent.parent), python_base,
        str(STAGE_A_FROZEN), str(V3_PROBE),
    ):
        if Path(path).exists():
            cmd += ["--ro-bind", path, path]
    if source is not None:
        cmd += ["--ro-bind", str(source), str(source)]
    if index is not None:
        for node in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", f"/dev/nvidia{index}"):
            if Path(node).exists():
                cmd += ["--dev-bind", node, node]
    return cmd + ["--bind", str(work), str(work), "--chdir", str(work)]


def smi_query(*args: str) -> str:
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=10
    )


def gpu_compute_pids(uuid: str) -> set[str]:
    pids: set[str] = set()
    for row in smi_query("--query-compute-apps=gpu_uuid,pid").splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) >= 2 and parts[0] == uuid and parts[1]:
            pids.add(parts[1])
    return pids


def gpu_inventory() -> list[tuple[int, str, str, int, int]]:
    rows = []
    for ln in smi_query("--query-gpu=index,uuid,name,memory.used,utilization.gpu").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 5:
            rows.append((int(parts[0]), parts[1], parts[2], int(parts[3]), int(parts[4])))
    return rows


def run_stage_a_candidate(key: str, job: dict[str, Any], gpu_idx: int, gpu_uuid: str, python_base: str) -> bool:
    output = STAGE_A_EVALS / key
    output.mkdir(parents=True, exist_ok=True)
    candidate = Path(job["candidate"])
    ref = Path(job["reference"])
    assert sha_bytes(candidate.read_bytes()) == job["candidate_sha256"]
    assert sha_bytes(ref.read_bytes()) == job["reference_sha256"]

    sandbox = stage_a_isolation(python_base, output, candidate.parent, gpu_idx)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(output),
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    started = stamp_utc()

    def _eval(name: str, program: str, args: list[Any], timeout_s: int, extra: dict[str, str] | None = None) -> dict[str, Any]:
        dest = output / f"{name}.json"
        tmp = output / f"{name}.in_progress"
        if tmp.exists():
            tmp.unlink()
        cmd = sandbox + [str(PYTHON), str(STAGE_A_FROZEN / program), *map(str, args), str(tmp)]
        with (output / f"{name}.log").open("w", encoding="utf-8") as logf:
            try:
                p = subprocess.run(cmd, env=env | (extra or {}), stdout=logf, stderr=logf, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return {"worker_error": "timeout"}
        if not tmp.is_file():
            return {"worker_error": f"missing result, exit {p.returncode}"}
        res = json.loads(tmp.read_text(encoding="utf-8"))
        tmp.replace(dest)
        return res

    common = [
        "--reference", ref, "--candidate", candidate, "--task-id", job["task_id"],
        "--mode", "final", "--seed", "1042", "--timing-trials", "100", "--strip-template", "--output",
    ]
    strict = _eval("strict", "strict_evaluation.py", common, 600)
    hybrid = None
    if not strict.get("all_pass") and strict.get("observed_blas") and job["task_id"].startswith("L2_"):
        hybrid = _eval("hybrid", "strict_evaluation.py", common, 600, {"RYAN_ALLOW_L2_BLAS": "1"})
    stress = _eval("hardgate_v32", "stress_worker.py", [ref, candidate, job["task_id"]], 320)
    interrupted = bool(gpu_compute_pids(gpu_uuid))
    write_json_atomic(output / "result.json", {
        "candidate_sha256": job["candidate_sha256"],
        "reference_sha256": job["reference_sha256"],
        "gpu_index": gpu_idx,
        "gpu_uuid": gpu_uuid,
        "started_at_utc": started,
        "finished_at_utc": stamp_utc(),
        "gpu_has_other_process_after_worker_exit": interrupted,
        "strict": strict,
        "hybrid": hybrid,
        "hardgate_v32": stress,
    })
    return interrupted


_STAGE_A_ASSEMBLE_LOCK = threading.Lock()


def assemble_stage_a() -> tuple[list[dict[str, Any]], Counter]:
    with _STAGE_A_ASSEMBLE_LOCK:
        rows = json.loads((RYAN_SRC_OUT / "offline_rows.json").read_text(encoding="utf-8"))
        for row in rows:
            key = row.get("strict_eval_id")
            if not key:
                continue
            p = STAGE_A_EVALS / key
            static_p = p / "static.json"
            if static_p.is_file():
                row["hg_v32_static_pass"] = not json.loads(static_p.read_text(encoding="utf-8"))["rejects"]
            res_p = p / "result.json"
            if not res_p.is_file():
                continue
            result = json.loads(res_p.read_text(encoding="utf-8"))
            assert row["final_candidate_sha256"] == result["candidate_sha256"]
            row["strict_eval_json"] = str(res_p)
            if result.get("gpu_has_other_process_after_worker_exit"):
                row["strict_eval_status"] = "gpu_interference_possible"
                continue
            pure = result.get("strict") or {}
            hybrid = result.get("hybrid")
            stress = result.get("hardgate_v32") or {}
            if "observed_blas" in pure:
                row["uses_aten_blas"] = bool(pure["observed_blas"])
            if not pure.get("worker_error") and pure.get("valid"):
                row["strict_pure_triton_pass"] = bool(pure.get("all_pass"))
            if stress.get("cases"):
                row["hg_v32_4dist_pass"] = bool(stress.get("all_adv_pass_1e4"))
            selected = hybrid if hybrid is not None else pure
            cases = selected.get("cases") or []
            ood = [c for c in cases if str(c.get("case", "")).startswith("ood_")]
            noncontig = [c for c in ood if "noncontig" in str(c.get("case", ""))]
            if noncontig:
                row["ood_noncontig_pass"] = all(bool(c.get("passed")) for c in ood)
            elif any(not bool(c.get("passed")) for c in ood):
                row["ood_noncontig_pass"] = False

            # Preserve measured latencies / speedup / roofline whenever valid numbers exist
            if selected.get("reference_ms") is not None and selected.get("candidate_ms") is not None:
                row["eager_ref_latency_us"] = round(float(selected["reference_ms"]) * 1000.0, 6)
                row["final_cand_latency_us"] = round(float(selected["candidate_ms"]) * 1000.0, 6)
                row["speedup_vs_eager"] = selected.get("speedup_eager")
                row["a30_roofline_pct"] = selected.get("cand_roofline_pct")

            if (
                pure.get("worker_error")
                or selected.get("worker_error")
                or stress.get("worker_error")
                or stress.get("error")
            ):
                row["strict_eval_status"] = "evaluation_error"
            elif selected.get("all_pass") and stress.get("hg32_compliant"):
                row["strict_eval_status"] = "passed_hybrid" if hybrid is not None else "passed_pure_triton"
            elif selected.get("all_pass") and not stress.get("hg32_compliant"):
                row["strict_eval_status"] = "passed_strict_failed_hg32"
                extra_note = []
                if stress.get("ast_v32_rejects"):
                    extra_note.append(f"ast_v32_rejects={stress['ast_v32_rejects']}")
                failed_cases = [
                    f"{c.get('case')}:diff={c.get('max_abs_diff')}"
                    for c in (stress.get("cases") or [])
                    if not c.get("pass_1e4", c.get("passed", True))
                ]
                if failed_cases:
                    extra_note.append("hg32_fail=" + ",".join(failed_cases[:4]))
                if extra_note:
                    prev_n = str(row.get("notes") or "").strip()
                    add = "; ".join(extra_note)
                    row["notes"] = f"{prev_n} | {add}" if prev_n else add
            else:
                row["strict_eval_status"] = "terminal_eval_failed"

        def _write_csv(fname: str) -> None:
            tmp = STAGE_A_DIR / f"{fname}.tmp"
            with tmp.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, STAGE_A_FIELDS, lineterminator="\n")
                w.writeheader()
                for r in rows:
                    w.writerow({k: csv_val(r.get(k)) for k in STAGE_A_FIELDS})
            tmp.replace(STAGE_A_DIR / fname)

        _write_csv("ryan_main12_holdout_aligned_metrics_draft.csv")
        unresolved = {"pending_gpu", "reference_mismatch", "gpu_interference_possible", "evaluation_error"}
        counts = Counter(r.get("strict_eval_status") for r in rows)
        if all(r.get("strict_eval_status") not in unresolved for r in rows):
            _write_csv("ryan_main12_holdout_aligned_metrics.csv")
        return rows, counts


def run_stage_a(preflight_only: bool = False) -> bool:
    STAGE_A_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_A_EVALS.mkdir(parents=True, exist_ok=True)
    freeze_stage_a_protocol()
    jobs = json.loads((RYAN_SRC_OUT / "evaluation_jobs.json").read_text(encoding="utf-8"))

    # 1. Static HG32 check on all 50 candidates (0 GPU)
    for key, job in jobs.items():
        raw = Path(job["candidate"]).read_bytes()
        assert sha_bytes(raw) == job["candidate_sha256"]
        write_json_atomic(STAGE_A_EVALS / key / "static.json", {"rejects": hg32.hard_gate_v32_extra_rejects(raw)})

    # 2. Sandbox preflight (verifying V3_PROBE ro-bind & colab_cross_gpu_bench import -> OK 13)
    python_base = subprocess.check_output([str(PYTHON), "-c", "import sys; print(sys.base_prefix)"], text=True).strip()
    probe_code = (
        "import sys; sys.path.insert(0, '/data/weiruiyang2024/starmind_hardgate_v3_probe/scripts'); "
        "import colab_cross_gpu_bench as c, torch, triton; print('OK', len(c.TASK_REL_PATHS))"
    )
    out = subprocess.check_output(
        stage_a_isolation(python_base, STAGE_A_FROZEN) + [str(PYTHON), "-c", probe_code],
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        timeout=60,
    ).strip()
    assert out.startswith("OK "), f"Stage A sandbox preflight failed: {out}"
    print(f"[Stage A] Preflight passed: {out} | static checked {len(jobs)} candidates", flush=True)
    assemble_stage_a()
    if preflight_only:
        return True

    # 3. Build pending queue (skip cleanly completed non-interfered results)
    order = {t: i for i, t in enumerate(STAGE_A_CORE)}
    todo_keys: list[str] = []
    for key, job in sorted(jobs.items(), key=lambda kv: (order.get(kv[1]["task_id"], len(order)), kv[0])):
        if not job.get("reference_agrees"):
            continue
        rp = STAGE_A_EVALS / key / "result.json"
        if rp.is_file():
            d = json.loads(rp.read_text(encoding="utf-8"))
            if (
                not d.get("gpu_has_other_process_after_worker_exit")
                and not (d.get("hardgate_v32") or {}).get("error")
                and not (d.get("strict") or {}).get("worker_error")
            ):
                continue
        todo_keys.append(key)

    if not todo_keys:
        rows, counts = assemble_stage_a()
        print(f"[Stage A] Already 50/50 complete! Status counts={dict(counts)}", flush=True)
        return True

    queue = deque(todo_keys)
    q_lock = threading.Lock()
    attempts: dict[str, int] = {}
    in_flight: dict[int, str] = {}
    completed_count = len(jobs) - len(todo_keys)

    def _update_status(st: str) -> None:
        with q_lock:
            write_json_atomic(STAGE_A_DIR / "gpu_status.json", {
                "status": st,
                "pid": os.getpid(),
                "total_candidates": len(jobs),
                "completed_candidates": completed_count,
                "pending_candidates": len(queue) + len(in_flight),
                "in_flight": {str(k): v for k, v in in_flight.items()},
                "updated_at_utc": stamp_utc(),
            })
            write_json_atomic(PIPELINE_STATE, {
                "stage": "stage_a_ryan50_readonly",
                "status": st,
                "pid": os.getpid(),
                "stage_a_completed": f"{completed_count}/{len(jobs)}",
                "stage_a_in_flight": {str(k): v for k, v in in_flight.items()},
                "updated_at_utc": stamp_utc(),
            })

    _update_status("running")

    def _worker(gpu_idx: int, gpu_uuid: str) -> None:
        nonlocal completed_count
        while True:
            # Verify GPU is clean before pulling next candidate
            inv = {r[0]: r for r in gpu_inventory()}
            if gpu_idx not in inv or inv[gpu_idx][3] > 512 or inv[gpu_idx][4] > 15 or gpu_compute_pids(gpu_uuid):
                with q_lock:
                    if not queue:
                        return
                time.sleep(15.0)
                continue

            with q_lock:
                if not queue:
                    return
                key = queue.popleft()
                in_flight[gpu_idx] = key
            _update_status("running")

            print(f"[Stage A | GPU {gpu_idx}] START {key} ({jobs[key]['task_id']})", flush=True)
            t0 = time.monotonic()
            interrupted = run_stage_a_candidate(key, jobs[key], gpu_idx, gpu_uuid, python_base)
            dt = round(time.monotonic() - t0, 1)

            with q_lock:
                in_flight.pop(gpu_idx, None)
                if interrupted:
                    attempts[key] = attempts.get(key, 0) + 1
                    if attempts[key] < 6:
                        queue.append(key)
                        print(f"[Stage A | GPU {gpu_idx}] INTERFERENCE on {key}, requeued (attempt {attempts[key]}/6)", flush=True)
                    else:
                        print(f"[Stage A | GPU {gpu_idx}] INTERFERENCE exhausted for {key}", flush=True)
                else:
                    completed_count += 1
                    print(f"[Stage A | GPU {gpu_idx}] DONE {key} in {dt}s ({completed_count}/{len(jobs)})", flush=True)
            assemble_stage_a()
            _update_status("running")
            if interrupted:
                time.sleep(20.0)

    a30s = [(r[0], r[1]) for r in gpu_inventory() if "A30" in r[2]]
    threads = [threading.Thread(target=_worker, args=(gidx, guuid), daemon=False) for gidx, guuid in a30s]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    rows, counts = assemble_stage_a()
    final_csv = STAGE_A_DIR / "ryan_main12_holdout_aligned_metrics.csv"
    ok = final_csv.is_file()
    _update_status("completed" if ok else "finished_with_unresolved")

    # Write concise Stage A Markdown Summary
    lines = [
        "# Stage A Read-Only Alignment Re-Eval Summary (Ryan 50 Candidates / 120 Rows)",
        "",
        f"- Completed UTC: `{stamp_utc()}` | Source (read-only): `{RYAN_SRC_OUT}`",
        f"- Final CSV: `{final_csv}` (exists=`{ok}`, rows=`{len(rows)}`)",
        f"- Status breakdown: `{dict(counts)}`",
        "",
        "| Batch | Slice | Task | Arm | Prom | Status | PureTriton | BLAS | HG32_4Dist | Speedup vs Eager | A30 Roofline % |",
        "|---|---|---|---|---:|---|:---:|:---:|:---:|---:|---:|",
    ]
    for r in rows:
        if int(r.get("promotions_count") or 0) > 0:
            sp = f"{float(r['speedup_vs_eager']):.4f}x" if r.get("speedup_vs_eager") not in (None, "") else "-"
            rf = f"{float(r['a30_roofline_pct']):.2f}%" if r.get("a30_roofline_pct") not in (None, "") else "-"
            lines.append(
                f"| `{r['batch_name']}` | `{r['budget_slice']}` | `{r['task_id']}` | `{r['arm_raw']}` | "
                f"{r['promotions_count']} | `{r['strict_eval_status']}` | {r.get('strict_pure_triton_pass')} | "
                f"{r.get('uses_aten_blas')} | {r.get('hg_v32_4dist_pass')} | {sp} | {rf} |"
            )
    (STAGE_A_DIR / "STAGE_A_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Stage A] FINISHED! ok={ok} counts={dict(counts)}", flush=True)
    return ok


# ==============================================================================
# STAGE B: 4x A30 Wave A Formal 3-Arm Ablation (18 Runs: EXP_OFF / FLAT_LOTO / V22_LOTO)
# ==============================================================================
def build_stage_b_jobs() -> list[dict[str, Any]]:
    # 6 tasks x 3 arms x rep1 = 18 runs; interleaved so paired 3-arm results accumulate early
    task_order = ["L1_P47", "L1_P48", "L2_P99", "L1_P44", "L1_P40", "L1_P88"]
    arm_specs = [
        ("V22_LOTO",  "on",  "v22_adaptive", "advisory"),
        ("FLAT_LOTO", "on",  "flat",         "stop"),
        ("EXP_OFF",   "off", "none",         "advisory"),
    ]
    jobs: list[dict[str, Any]] = []
    prio = 10
    for tid in task_order:
        for arm, exp_mode, routing, guardrail in arm_specs:
            jid = f"waveA_{arm.lower()}_{tid}_rep1"
            jobs.append({
                "id": jid,
                "priority": prio,
                "task_id": tid,
                "arm": arm,
                "rep": 1,
                "exp_mode": exp_mode,
                "routing": routing,
                "guardrail": guardrail,
                "loto": True if exp_mode == "on" else False,
            })
            prio += 1
    return jobs


def _stage_b_manifest_op(fn):
    STAGE_B_DIR.mkdir(parents=True, exist_ok=True)
    with STAGE_B_LOCK.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if STAGE_B_MANIFEST.is_file():
            m = qlib.read_json(STAGE_B_MANIFEST)
        else:
            m = {
                "campaign": "waveA_3arm_ablation_20261208",
                "batch_prefix": "waveA_20261208",
                "total_planned": len(build_stage_b_jobs()),
                "jobs": {},
                "in_progress": {},
                "failed_attempts": [],
            }
        ip = m.setdefault("in_progress", {})
        for k in list(ip.keys()):
            pid = int((ip[k] or {}).get("pid") or -1)
            if not qlib.pid_alive(pid):
                ip.pop(k, None)
        res = fn(m)
        m["updated_at"] = camp.iso_now()
        qlib.write_json(STAGE_B_MANIFEST, m)
        return res


def stage_b_claim_next(worker_id: str, gpu_idx: int, gpu_uuid: str) -> dict[str, Any] | None:
    jobs = build_stage_b_jobs()

    def _op(m: dict) -> dict[str, Any] | None:
        done = m.setdefault("jobs", {})
        ip = m.setdefault("in_progress", {})
        for job in sorted(jobs, key=lambda x: x["priority"]):
            jid = job["id"]
            if jid in done and (done[jid].get("status") == "completed" or int(done[jid].get("attempts_exhausted") or 0) >= 1):
                continue
            if jid in ip:
                continue
            ip[jid] = {
                "worker_id": worker_id,
                "pid": os.getpid(),
                "gpu_index": gpu_idx,
                "gpu_uuid": gpu_uuid,
                "task_id": job["task_id"],
                "arm": job["arm"],
                "started_at": camp.iso_now(),
            }
            return job
        return None

    return _stage_b_manifest_op(_op)


def stage_b_counts() -> tuple[int, int, int, int]:
    jobs = build_stage_b_jobs()

    def _op(m: dict) -> tuple[int, int, int, int]:
        done = m.setdefault("jobs", {})
        ip = m.setdefault("in_progress", {})
        completed = sum(1 for j in jobs if (done.get(j["id"]) or {}).get("status") == "completed")
        runnable = sum(
            1 for j in jobs
            if not (
                (j["id"] in done and (done[j["id"]].get("status") == "completed" or int(done[j["id"]].get("attempts_exhausted") or 0) >= 1))
                or j["id"] in ip
            )
        )
        return runnable, len(ip), completed, len(jobs)

    return _stage_b_manifest_op(_op)


def build_flat_loto_snapshot(task_id: str, out_path: Path) -> Path:
    bank = json.loads(BANK_FP32_CLEAN.read_text(encoding="utf-8"))
    loto_cards = {
        cid: c
        for cid, c in (bank.get("cards") or {}).items()
        if not cid.startswith("hw-profile-")
        and task_id not in set((c.get("v2_meta") or {}).get("source_tasks") or [])
    }
    snap = {"schema": 1, "round": 0, "cards": loto_cards, "sources": {}, "materials": {}}
    write_json_atomic(out_path, snap)
    return out_path


def extract_promoted_kernel(tdir: Path, out_py: Path) -> tuple[str, str] | None:
    rf = tdir / "result.json"
    if not rf.is_file():
        return None
    r = qlib.read_json(rf)
    if int(r.get("promotions") or 0) <= 0:
        return None
    lp = r.get("last_promotion") or {}
    commit = str(lp.get("promotion_commit") or "").strip()
    ws = tdir / "workspace"
    if commit and ws.is_dir():
        try:
            blob = subprocess.check_output(["git", "-C", str(ws), "show", f"{commit}:kernel.py"], timeout=30)
            out_py.write_bytes(blob)
            return commit, sha_bytes(blob)
        except Exception:
            pass
    fallback = ws / "kernel.py"
    if fallback.is_file():
        blob = fallback.read_bytes()
        out_py.write_bytes(blob)
        return commit or "HEAD_FALLBACK", sha_bytes(blob)
    return None


def export_stage_b_summary_and_csv() -> None:
    def _read_only(m: dict) -> dict:
        return m

    m = _stage_b_manifest_op(_read_only)
    jobs_map = m.get("jobs") or {}
    rows: list[dict[str, Any]] = []
    md_lines = [
        "# Wave A Formal 3-Arm Ablation Summary (`EXP_OFF` vs `FLAT_LOTO` vs `V22_LOTO`, `rep1`)",
        "",
        f"- Updated: `{camp.iso_now()}` | Bank: `experience_v22_bank_fp32_clean.json` (read-only) | HardGate: `v3 + v3.2`",
        "",
        "| Job | Task | Arm | Status | Prom | Tokens | 1st-Prom Tok | PureTriton | HG32_4Dist | Speedup | Roofline % | DynInj | List/Load |",
        "|---|---|---|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---|",
    ]
    for job in build_stage_b_jobs():
        jid = job["id"]
        rec = jobs_map.get(jid)
        if not rec:
            continue
        aud = rec.get("audit") or {}
        sr = aud.get("starmind_result") or {}
        eu = rec.get("experience_usage") or {}
        pt = rec.get("promotion_trajectory") or {}
        uf = aud.get("universal_final_stripped") or {}
        hg = aud.get("hg32_stress") or {}
        prom = int(sr.get("promotions") or 0)
        tok = int(aud.get("starmind_tokens") or 0)
        sp_val = uf.get("speedup_eager")
        rf_val = uf.get("cand_roofline_pct")
        ref_ms = uf.get("reference_ms")
        cand_ms = uf.get("candidate_ms")
        list_c = int(eu.get("list_notes_calls") or 0)
        load_c = int(eu.get("load_notes_calls") or 0)
        dyn_c = int(eu.get("v22_dynamic_inject_calls") or 0)
        loaded_ids = eu.get("loaded_card_ids") or []
        ood_cases = [c for c in (uf.get("cases") or []) if str(c.get("case", "")).startswith("ood_")]
        ood_pass = all(bool(c.get("passed")) for c in ood_cases) if ood_cases else (bool(uf.get("all_pass")) if uf else None)

        rows.append({
            "batch_name": rec.get("batch_name"),
            "arm": rec.get("arm"),
            "rep": rec.get("rep", 1),
            "task_id": rec.get("task_id"),
            "episodes_used": sr.get("episodes"),
            "total_confirmed_tokens": tok,
            "usage_status": sr.get("status"),
            "promotions_count": prom,
            "first_promotion_episode": pt.get("first_promotion_episode"),
            "first_promotion_tokens": pt.get("first_promotion_tokens"),
            "final_promotion_commit": aud.get("final_promotion_commit"),
            "final_candidate_sha256": aud.get("final_candidate_sha256"),
            "uses_aten_blas": False if uf.get("all_pass") else None,
            "strict_pure_triton_pass": bool(uf.get("all_pass")) if uf else (False if prom == 0 else None),
            "hg_v32_static_pass": aud.get("hg_v32_static_pass"),
            "hg_v32_4dist_pass": bool(hg.get("all_adv_pass_1e4")) if hg.get("cases") else None,
            "ood_noncontig_pass": ood_pass,
            "eager_ref_latency_us": round(float(ref_ms) * 1000.0, 6) if ref_ms is not None else None,
            "final_cand_latency_us": round(float(cand_ms) * 1000.0, 6) if cand_ms is not None else None,
            "speedup_vs_eager": sp_val,
            "a30_roofline_pct": rf_val,
            "list_notes_calls": list_c,
            "load_notes_calls": load_c,
            "loaded_card_count": len(loaded_ids),
            "loaded_card_ids": loaded_ids,
            "dynamic_inject_triggers": dyn_c,
            "notes": sr.get("stop_reason") or "",
        })
        sp_s = f"{float(sp_val):.4f}x" if sp_val is not None else "-"
        rf_s = f"{float(rf_val):.2f}%" if rf_val is not None else "-"
        fp_tok = pt.get("first_promotion_tokens")
        fp_s = f"{int(fp_tok)/1e6:.2f}M" if isinstance(fp_tok, (int, float)) else "-"
        md_lines.append(
            f"| `{jid}` | `{rec['task_id']}` | `{rec['arm']}` | `{rec['status']}` | {prom} | "
            f"{tok/1e6:.2f}M | {fp_s} | {uf.get('all_pass') if uf else '-'} | "
            f"{hg.get('all_adv_pass_1e4') if hg.get('cases') else '-'} | {sp_s} | {rf_s} | {dyn_c} | {list_c}/{load_c} |"
        )

    tmp_csv = STAGE_B_CSV.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, STAGE_B_CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: csv_val(r.get(k)) for k in STAGE_B_CSV_FIELDS})
    tmp_csv.replace(STAGE_B_CSV)
    STAGE_B_SUMMARY.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def execute_stage_b_job(job: dict[str, Any], worker_id: str, gpu_idx: int, gpu_uuid: str, lease_dir: Path) -> None:
    jid = job["id"]
    tid = job["task_id"]
    sp = STAGE_B_TASK_CFG[tid]
    batch_name = f"waveA_20261208_{jid}"
    run_dir = V3_PROBE / "runs/baseline1" / batch_name
    cfg_path = V3_PROBE / f"configs/baseline1/experiment_waveA_{worker_id}.json"

    base_cfg = qlib.read_json(V3_PROBE / "configs/baseline1/experiment.json")
    cfg = dict(base_cfg)
    cfg["tasks"] = [sp["rel"]]
    cfg["token_budget"] = 10_000_000
    cfg["episodes"] = 3
    cfg["seed"] = 42
    cfg["gpu_index"] = gpu_idx
    cfg["gpu_wait_timeout"] = 3600
    cfg["gpu_poll_interval"] = 0.2
    cfg["model_request_timeout"] = 600
    cfg["model_retries"] = 3
    cfg["provider"] = "opencode_go"
    cfg["model"] = "deepseek-flash"
    cfg["thinking"] = "high"
    cfg["api_key_file"] = ""
    qlib.write_json(cfg_path, cfg)

    run_env = os.environ.copy()
    run_env["STARMIND_EXPERIMENT_CONFIG"] = str(cfg_path)
    run_env["OPENCODE_PROXY_KEY"] = "local-proxy"
    run_env["YJX_BRIDGE_KEY"] = "local-proxy"
    run_env["STARMIND_GPU_LEASE_DIR"] = str(lease_dir)
    run_env["STARMIND_GPU_LEASE_UUID"] = gpu_uuid
    run_env["STARMIND_GPU_LEASE_SHIELD_MIB"] = str(sp["shield_mib"])
    run_env["STARMIND_LEASE_DYNAMIC_DEMAND"] = "1" if sp["dynamic_demand"] else "0"
    run_env["STARMIND_EXTRACTION_MODEL"] = "deepseek-flash"
    run_env["STARMIND_SKIP_POST_EXTRACTION"] = "1"
    run_env["STARMIND_HG_GATE_MODE"] = "v3"
    run_env["STARMIND_HG_V32_ANTI_QUANT"] = "1"
    run_env["STARMIND_HG_PROMPT_MODE"] = "general"
    run_env["STARMIND_HG_L3_MODE"] = "on"
    run_env["STARMIND_PROMO_OOD_SMOKE"] = "1"
    run_env["STARMIND_EXP_GUARDRAIL_STYLE"] = job["guardrail"]

    STAGE_B_ROUTED.mkdir(parents=True, exist_ok=True)
    eff_exp = job["exp_mode"]
    route_receipt = None
    active_cards: list[str] = []

    if eff_exp == "on" and job["routing"] == "v22_adaptive":
        routed = ev22.prepare_v22_routed_run(
            BANK_FP32_CLEAN, tid, batch_name,
            hw_scope="nvidia/ampere/a30", loto=True, top_k=3, advisory=True,
            out_dir=STAGE_B_ROUTED,
        )
        route_receipt = routed["receipt"]
        run_env["STARMIND_SEED_EXPERIENCE_SNAPSHOT"] = str(routed["snapshot_path"])
        run_env["STARMIND_EXP_ROUTING_MODE"] = "v22_adaptive"
        run_env["STARMIND_EXP_V22_PLAYBOOK_JSON"] = routed["playbook_json"]
        if routed["inject_ids"]:
            run_env["STARMIND_EXP_ACTIVE_INJECT_IDS"] = ",".join(routed["inject_ids"])
            active_cards = list(routed["inject_ids"])
        else:
            run_env.pop("STARMIND_EXP_ACTIVE_INJECT_IDS", None)
        pb_dir = run_dir / tid / "pi-state"
        pb_dir.mkdir(parents=True, exist_ok=True)
        (pb_dir / "v22_playbook.json").write_text(routed["playbook_json"], encoding="utf-8")
    elif eff_exp == "on" and job["routing"] == "flat":
        flat_snap = build_flat_loto_snapshot(tid, STAGE_B_ROUTED / f"flat_loto_{batch_name}.json")
        run_env["STARMIND_SEED_EXPERIENCE_SNAPSHOT"] = str(flat_snap)
        run_env["STARMIND_EXP_ROUTING_MODE"] = "flat"
        run_env.pop("STARMIND_EXP_ACTIVE_INJECT_IDS", None)
        run_env.pop("STARMIND_EXP_V22_PLAYBOOK_JSON", None)
    else:
        eff_exp = "off"
        for k in (
            "STARMIND_SEED_EXPERIENCE_SNAPSHOT", "STARMIND_EXP_ROUTING_MODE",
            "STARMIND_EXP_ACTIVE_INJECT_IDS", "STARMIND_EXP_V22_PLAYBOOK_JSON",
        ):
            run_env.pop(k, None)

    completed = False
    proc_rc = None
    elapsed_s = 0.0
    for attempt in range(1, 5):
        if run_dir.exists():
            rf_ex = run_dir / tid / "result.json"
            if rf_ex.is_file() and qlib.read_json(rf_ex).get("status") == "completed":
                completed = True
                break
            if (run_dir / "manifest.json").exists():
                arch = run_dir.parent / f"{batch_name}__failed_attempt{attempt - 1}_{int(time.time())}"
                run_dir.rename(arch)
                if job["routing"] == "v22_adaptive" and "STARMIND_EXP_V22_PLAYBOOK_JSON" in run_env:
                    pb_dir = run_dir / tid / "pi-state"
                    pb_dir.mkdir(parents=True, exist_ok=True)
                    (pb_dir / "v22_playbook.json").write_text(run_env["STARMIND_EXP_V22_PLAYBOOK_JSON"], encoding="utf-8")

        if not t2.wait_for_clean_gpu_before_launch(gpu_uuid, lease_dir, max_wait_s=1800.0):
            break
        print(f"[Stage B | {worker_id}] LAUNCH {jid} ({tid} {job['arm']} eff_exp={eff_exp} shield={sp['shield_mib']} cards={active_cards}) on GPU {gpu_idx}", flush=True)
        t0 = time.monotonic()
        proc = subprocess.run(
            [str(PYTHON), "-u", "-m", "baseline.run", "--batch", batch_name, "--experience", eff_exp],
            cwd=str(V3_PROBE),
            env=run_env,
        )
        proc_rc = proc.returncode
        elapsed_s = round(time.monotonic() - t0, 1)
        rf = run_dir / tid / "result.json"
        completed = rf.is_file() and qlib.read_json(rf).get("status") == "completed"
        if completed:
            break
        bf = run_dir / tid / "pi-state/budget.json"
        used_tok = int(qlib.read_json(bf).get("total") or 0) if bf.is_file() else 0
        _stage_b_manifest_op(lambda mm: mm.setdefault("failed_attempts", []).append({
            "job_id": jid, "worker_id": worker_id, "attempt": attempt,
            "rc": proc_rc, "used_tokens": used_tok, "ts": camp.iso_now(),
        }))
        if used_tok > 300_000:
            break
        time.sleep(15.0)

    tdir = run_dir / tid
    audit: dict[str, Any] = {"gate_telemetry": camp.summarize_gate_telemetry(tdir)}
    rf = tdir / "result.json"
    if rf.is_file():
        r = qlib.read_json(rf)
        audit["starmind_result"] = {k: r.get(k) for k in ("status", "stop_reason", "promotions", "episodes", "optimization_outcome")}
        if isinstance(r.get("budget"), dict):
            audit["starmind_tokens"] = int(r["budget"].get("total") or 0)

    # Immediate strict final evaluation & HG v3.2 4-dist stress on exact promoted commit
    out_audit = tdir / "strict_waveA_audit"
    out_audit.mkdir(parents=True, exist_ok=True)
    promoted_py = out_audit / "promoted_kernel.py"
    extracted = extract_promoted_kernel(tdir, promoted_py)
    if extracted is not None:
        commit_sha, cand_sha = extracted
        audit["final_promotion_commit"] = commit_sha
        audit["final_candidate_sha256"] = cand_sha
        static_rej = hg32.hard_gate_v32_extra_rejects(promoted_py.read_bytes())
        audit["hg_v32_static_pass"] = not bool(static_rej)
        audit["hg_v32_static_rejects"] = static_rej
        ref_path = KB_ROOT / sp["rel"]
        t2.shield_persistent_lease(lease_dir, sp["audit_shield_mib"])
        try:
            ev_env = os.environ.copy()
            ev_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            ev_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            oj = out_audit / "universal_final_stripped.json"
            cmd = [
                str(PYTHON), str(V3_PROBE / "scripts/strict_universal_final_eval.py"),
                "--reference", str(ref_path), "--candidate", str(promoted_py),
                "--task-id", tid, "--mode", "final", "--seed", "1042",
                "--timing-trials", "100", "--strip-template", "--output", str(oj),
            ]
            subprocess.run(cmd, env=ev_env, text=True, capture_output=True, timeout=600)
            if oj.is_file():
                audit["universal_final_stripped"] = qlib.read_json(oj)
            audit["hg32_stress"] = hg32.run_adversarial_precision_stress(ref_path, promoted_py, tid, gpu_uuid=gpu_uuid)
        finally:
            t2.resume_persistent_lease(lease_dir)

    exp_usage = v22w.summarize_v22_experience_usage(tdir)
    prom_traj = t2.summarize_promotion_trajectory(tdir)
    rec = {
        **job,
        "effective_exp_mode": eff_exp,
        "batch_name": batch_name,
        "run_dir": str(run_dir),
        "worker_id": worker_id,
        "gpu_index": gpu_idx,
        "gpu_uuid": gpu_uuid,
        "returncode": proc_rc,
        "elapsed_s": elapsed_s,
        "status": "completed" if completed else "failed",
        "attempts_exhausted": 0 if completed else 1,
        "experience_usage": exp_usage,
        "promotion_trajectory": prom_traj,
        "active_inject_cards": active_cards,
        "route_receipt": route_receipt,
        "audit": audit,
        "finished_at": camp.iso_now(),
    }

    def _finish(mm: dict) -> None:
        mm.setdefault("jobs", {})[jid] = rec
        mm.setdefault("in_progress", {}).pop(jid, None)

    _stage_b_manifest_op(_finish)
    export_stage_b_summary_and_csv()
    print(
        f"[Stage B | {worker_id}] DONE {jid} status={rec['status']} "
        f"prom={(audit.get('starmind_result') or {}).get('promotions')} "
        f"sp={(audit.get('universal_final_stripped') or {}).get('speedup_eager')} "
        f"dyn={exp_usage.get('v22_dynamic_inject_calls')}",
        flush=True,
    )


def run_stage_b_worker(worker_id: str, gpu_idx: int, vram_mib: int) -> int:
    vram_mib = max(int(vram_mib), 23500)
    uuid_map = qlib.gpu_index_to_uuid()
    gpu_uuid = uuid_map[gpu_idx]
    claimed = False
    with qlib.CLAIM_LOCK.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        claims = qlib.read_json(qlib.CLAIM_FILE) if qlib.CLAIM_FILE.is_file() else {}
        claims = {k: v for k, v in claims.items() if qlib.pid_alive(int((v or {}).get("pid") or -1))}
        if str(gpu_idx) not in claims:
            claims[str(gpu_idx)] = {"owner": worker_id, "pid": os.getpid(), "ts": time.time()}
            qlib.write_json(qlib.CLAIM_FILE, claims)
            claimed = True
    if not claimed:
        return 0

    lease = qlib.GpuLease(gpu_idx, gpu_uuid, vram_mib=vram_mib)
    if not lease.start():
        qlib.release_gpu(gpu_idx)
        return 1
    assert lease.lease_dir is not None
    (lease.lease_dir / "gpu_uuid").write_text(gpu_uuid + "\n", encoding="utf-8")
    try:
        while True:
            job = stage_b_claim_next(worker_id, gpu_idx, gpu_uuid)
            if job is None:
                break
            execute_stage_b_job(job, worker_id, gpu_idx, gpu_uuid, lease.lease_dir)
        return 0
    finally:
        lease.stop()
        qlib.release_gpu(gpu_idx)


def run_stage_b_supervisor(preflight_only: bool = False) -> int:
    STAGE_B_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_B_ROUTED.mkdir(parents=True, exist_ok=True)
    # Dry-check routing & snapshot generation for all 6 tasks (0 GPU, 0 LLM)
    for tid in STAGE_B_TASK_CFG:
        build_flat_loto_snapshot(tid, STAGE_B_ROUTED / f"_preflight_flat_{tid}.json")
        r = ev22.prepare_v22_routed_run(
            BANK_FP32_CLEAN, tid, f"_preflight_v22_{tid}",
            hw_scope="nvidia/ampere/a30", loto=True, top_k=3, advisory=True,
            out_dir=STAGE_B_ROUTED,
        )
        assert Path(r["snapshot_path"]).is_file(), f"Missing v22 snapshot for {tid}"
    print(f"[Stage B] Preflight passed: all 6 tasks FLAT_LOTO & V22_LOTO snapshots validated", flush=True)
    if preflight_only:
        return 0

    workers: dict[str, dict[str, Any]] = {}
    seq = 0
    uuid_map = qlib.gpu_index_to_uuid()
    while True:
        for wid in list(workers.keys()):
            if workers[wid]["proc"].poll() is not None:
                workers.pop(wid, None)

        runnable, n_ip, n_done, n_tot = stage_b_counts()
        write_json_atomic(PIPELINE_STATE, {
            "stage": "stage_b_waveA_3arm",
            "status": "running_workers" if (runnable > 0 or workers) else "completed",
            "pid": os.getpid(),
            "stage_b_done": f"{n_done}/{n_tot}",
            "stage_b_in_progress": n_ip,
            "stage_b_runnable": runnable,
            "live_workers": {w: {"pid": info["pid"], "gpu": info["gpu"]} for w, info in workers.items()},
            "updated_at_utc": stamp_utc(),
        })
        if runnable == 0 and n_ip == 0 and not workers:
            break
        if runnable > 0 and len(workers) < 4:
            claims = qlib.read_json(qlib.CLAIM_FILE) if qlib.CLAIM_FILE.is_file() else {}
            live_claims = {k for k, v in claims.items() if qlib.pid_alive(int((v or {}).get("pid") or -1))}
            clean = []
            for gidx, guuid, gname, mem, util in gpu_inventory():
                if "A30" in gname and str(gidx) not in live_claims and mem < 1000 and util < 15:
                    if camp.safe_compute_processes(guuid) == set():
                        clean.append(gidx)
            for gidx in clean[: min(runnable, 4 - len(workers))]:
                seq += 1
                wid = f"waveA_w{seq}_g{gidx}"
                lf = (LOG_DIR / f"waveA_worker_{wid}.log").open("ab")
                pr = subprocess.Popen(
                    [
                        str(PYTHON), "-u", str(Path(__file__)),
                        "--stage-b-worker", "--worker-id", wid,
                        "--gpu-index", str(gidx), "--vram-mib", "23500",
                    ],
                    cwd=str(V3_PROBE),
                    stdin=subprocess.DEVNULL,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                lf.close()
                workers[wid] = {"proc": pr, "pid": pr.pid, "gpu": gidx}
                print(f"[Stage B] Spawned {wid} (PID={pr.pid}) on GPU {gidx}", flush=True)
                time.sleep(2.0)
        time.sleep(10.0)

    export_stage_b_summary_and_csv()
    write_json_atomic(PIPELINE_STATE, {
        "stage": "all_completed",
        "status": "completed",
        "pid": os.getpid(),
        "stage_a_csv": str(STAGE_A_DIR / "ryan_main12_holdout_aligned_metrics.csv"),
        "stage_b_csv": str(STAGE_B_CSV),
        "updated_at_utc": stamp_utc(),
    })
    print("[Pipeline] Stage A + Stage B ALL COMPLETED!", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--stage-b-worker", action="store_true")
    ap.add_argument("--worker-id", default="")
    ap.add_argument("--gpu-index", type=int, default=-1)
    ap.add_argument("--vram-mib", type=int, default=23500)
    ap.add_argument("--skip-stage-a", action="store_true")
    args = ap.parse_args()

    verify_frozen_integrity()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage_b_worker:
        return run_stage_b_worker(args.worker_id, args.gpu_index, args.vram_mib)

    if args.preflight_only:
        run_stage_a(preflight_only=True)
        run_stage_b_supervisor(preflight_only=True)
        print("[Pipeline] FULL PREFLIGHT PASSED (0 GPU, 0 LLM)!", flush=True)
        return 0

    if not args.skip_stage_a:
        run_stage_a(preflight_only=False)
    return run_stage_b_supervisor(preflight_only=False)


if __name__ == "__main__":
    raise SystemExit(main())
