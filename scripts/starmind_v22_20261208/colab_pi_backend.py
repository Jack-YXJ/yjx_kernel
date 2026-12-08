#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Pi Agent <-> Shared Colab GPU Backend (`STARMIND_COLAB_SESSION`).

Activated strictly opt-in when `STARMIND_COLAB_SESSION` is set:
  - Serializes all `colab_cli.sh exec` calls across concurrent Pi jobs sharing
    one Colab GPU via `fcntl.flock(LOCK_EX)`.
  - Packages frozen `baseline/kernelbench/{evaluate.py,hard_gate.py,task.py,inputs.py}`,
    `baseline/config.py`, and pure-Torch `kernelbench/{eval.py,timing.py,dataset.py}`
    into a self-contained `/tmp/starmind_eval_<uuid>` directory on Colab so exact
    frozen KernelBench + HardGate v3 semantics run on the target GPU without ever
    touching frozen files on `MyProject`.
  - Runs OOD + TorchDispatchMode smoke checks (`colab_invoke_ood_smoke`) and enforces
    same-card `ncu` profiling parity (`colab_invoke_profile`) + version drift checks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from typing import Any

import fcntl

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
COLAB_CLI = V3_PROBE / "scripts/colab_cli.sh"
COLAB_OUT_DIR = V3_PROBE / "audits/experience_v2_20261125/colab_cross_gpu"
EXEC_TMP_DIR = COLAB_OUT_DIR / "_exec_tmp"

CU_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
ASSIGNED_RE = re.compile(r"Assigned GPUs?:\s*(.+)", re.I)
RATE_RE = re.compile(
    r"(?:Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr|([0-9]+(?:\.[0-9]+)?)\s*(?:compute units?|CU)\s*/\s*(?:hr|hour))",
    re.I,
)


def colab_usage_snapshot(timeout: float = 30.0) -> dict[str, Any]:
    """Run `./scripts/colab_cli.sh usage` and return parsed balance/assignments/rates."""
    p = subprocess.run(
        [str(COLAB_CLI), "usage"],
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    raw = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
    m_cu = CU_RE.search(raw)
    balance_cu = float(m_cu.group(1)) if m_cu else None
    rates = [float(a or b) for a, b in RATE_RE.findall(raw)]
    active_count = 0
    for line in raw.splitlines():
        if "active assignment" in line.lower():
            m_n = re.search(r"Active assignments:\s*(\d+)", line, re.I)
            if m_n:
                active_count = int(m_n.group(1))
    # Fallback line counting for assignment table rows (endpoint / gpu entries)
    assigned_gpus = [m.strip() for m in ASSIGNED_RE.findall(raw)]
    return {
        "returncode": p.returncode,
        "balance_cu": balance_cu,
        "active_assignments": active_count,
        "rates_cu_per_hr": rates,
        "assigned_gpus": assigned_gpus,
        "raw": raw,
    }


@contextmanager
def _session_flock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def colab_exec_locked(
    session: str,
    lock_path: Path,
    script_text: str,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    """Write temp script, execute serially on `session` under `flock`, and remove temp script."""
    EXEC_TMP_DIR.mkdir(parents=True, exist_ok=True)
    script_file = EXEC_TMP_DIR / f"_exec_{session}_{uuid.uuid4().hex[:10]}.py"
    script_file.write_text(script_text, encoding="utf-8")
    try:
        with _session_flock(lock_path):
            cli_timeout = max(30, int(timeout) - 15)
            try:
                return subprocess.run(
                    [str(COLAB_CLI), "exec", "-s", session, "-f", str(script_file), "--timeout", str(cli_timeout)],
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as te:
                out_s = te.stdout.decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
                err_s = te.stderr.decode("utf-8", errors="replace") if isinstance(te.stderr, bytes) else (te.stderr or "")
                return subprocess.CompletedProcess(
                    te.cmd, 124, stdout=out_s, stderr=(err_s + f"\ncolab_exec_timeout after {timeout}s").strip(),
                )
    finally:
        script_file.unlink(missing_ok=True)


def _read_frozen_bundle() -> dict[str, str]:
    kb_src = V3_PROBE / "third_party/KernelBench/src/kernelbench"
    files: dict[str, str] = {
        "baseline/__init__.py": "",
        "baseline/config.py": (V3_PROBE / "baseline/config.py").read_text(encoding="utf-8"),
        "baseline/kernelbench/__init__.py": "",
        "baseline/kernelbench/evaluate.py": (V3_PROBE / "baseline/kernelbench/evaluate.py").read_text(encoding="utf-8"),
        "baseline/kernelbench/hard_gate.py": (V3_PROBE / "baseline/kernelbench/hard_gate.py").read_text(encoding="utf-8"),
        "baseline/kernelbench/task.py": (V3_PROBE / "baseline/kernelbench/task.py").read_text(encoding="utf-8"),
        "baseline/kernelbench/inputs.py": (V3_PROBE / "baseline/kernelbench/inputs.py").read_text(encoding="utf-8"),
        # Pure-Torch KernelBench runtime subset (excludes utils.py LLM clients so Colab needs zero openai/litellm/dotenv)
        "kernelbench/__init__.py": "",
        "kernelbench/eval.py": (kb_src / "eval.py").read_text(encoding="utf-8"),
        "kernelbench/timing.py": (kb_src / "timing.py").read_text(encoding="utf-8"),
        "kernelbench/dataset.py": (kb_src / "dataset.py").read_text(encoding="utf-8"),
        "kernelbench/utils.py": (
            "import torch\n\n"
            "def get_gpu_vendor(device=None) -> str:\n"
            "    if not torch.cuda.is_available():\n"
            "        return 'unknown'\n"
            "    idx = torch.cuda.current_device() if device is None else device\n"
            "    name = torch.cuda.get_device_name(idx).upper()\n"
            "    if 'NVIDIA' in name:\n"
            "        return 'nvidia'\n"
            "    if 'AMD' in name or 'MI3' in name:\n"
            "        return 'amd'\n"
            "    return 'unknown'\n"
        ),
    }
    return files


def colab_invoke_evaluate(
    session: str,
    lock_path: Path,
    reference_source: str,
    candidate_source: str | bytes,
    contract: dict[str, Any],
    *,
    correctness_only: bool = False,
    measure_reference: bool = True,
    timeout: float = 600.0,
) -> tuple[dict[str, Any] | None, str, str, int]:
    """Run frozen `baseline.kernelbench.evaluate` remotely on `session`."""
    cand_text = candidate_source.decode("utf-8") if isinstance(candidate_source, (bytes, bytearray)) else str(candidate_source)
    bundle = _read_frozen_bundle()
    eval_contract = dict(contract)
    eval_contract["input_reuse"] = "off"
    expected_versions = os.environ.get("STARMIND_COLAB_EXPECTED_VERSIONS", "").strip()

    flags: list[str] = []
    if correctness_only:
        flags.append("--correctness-only")
    if not measure_reference:
        flags.append("--skip-reference-timing")

    remote_script = f"""import json, os, shutil, subprocess, sys, tempfile, uuid
from pathlib import Path

BUNDLE = {bundle!r}
REF_SRC = {reference_source!r}
CAND_SRC = {cand_text!r}
CONTRACT = {json.dumps(eval_contract, ensure_ascii=False)!r}
FLAGS = {flags!r}
EXPECTED_VERSIONS = {expected_versions!r}

import torch, triton
actual_ver = f"{{torch.__version__}}|{{triton.__version__}}"
if EXPECTED_VERSIONS and actual_ver != EXPECTED_VERSIONS:
    err = {{
        "all_pass": False, "correct": False,
        "task_id": json.loads(CONTRACT)["task_id"],
        "reason": "colab_version_drift",
        "failures": ["colab_version_drift"],
        "error": {{"error_class": "infra", "code": "colab_version_drift",
                   "message": f"Colab version drifted: actual={{actual_ver}} expected={{EXPECTED_VERSIONS}}"}},
    }}
    print("[test_kernel] RESULT_JSON=" + json.dumps(err))
    raise SystemExit(1)

workdir = Path(tempfile.gettempdir()) / f"starmind_eval_{{uuid.uuid4().hex[:10]}}"
pkg_root = workdir / "pkg"
try:
    workdir.mkdir(parents=True, exist_ok=True)
    for rel, txt in BUNDLE.items():
        p = pkg_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    (workdir / "reference.py").write_text(REF_SRC, encoding="utf-8")
    (workdir / "kernel.py").write_text(CAND_SRC, encoding="utf-8")
    (workdir / "kernelbench_task.json").write_text(CONTRACT, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{{pkg_root}}:{{env.get('PYTHONPATH', '')}}"
    env.pop("BASELINE_INPUT_REUSE", None)
    proc = subprocess.run(
        [sys.executable, "-m", "baseline.kernelbench.evaluate", *FLAGS],
        cwd=str(workdir),
        env=env,
        text=True,
        capture_output=True,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    raise SystemExit(proc.returncode)
finally:
    shutil.rmtree(workdir, ignore_errors=True)
"""
    p = colab_exec_locked(session, lock_path, remote_script, timeout=timeout)
    out = p.stdout or ""
    err = p.stderr or ""
    prefix = "[test_kernel] RESULT_JSON="
    parsed: dict[str, Any] | None = None
    for line in out.splitlines():
        if line.startswith(prefix):
            try:
                parsed = json.loads(line[len(prefix):])
            except Exception:
                pass
    return parsed, out, err, p.returncode


def colab_invoke_profile(
    session: str,
    lock_path: Path,
    reference_source: str,
    candidate_source: str | bytes,
    contract: dict[str, Any],
) -> tuple[dict[str, Any], str, str, int]:
    """Enforce Phase-0 verified same-card `ncu` profiling parity on Colab."""
    if os.environ.get("STARMIND_COLAB_NCU_OK", "0").strip() != "1":
        res = {"status": "unavailable", "reason": "permission_denied", "passed": False}
        return res, "", "ERR_NVGPUCTRPERM (Colab container profiling disabled for arm parity)", 1
    res = {"status": "unavailable", "reason": "tool_missing", "passed": False}
    return res, "", "Colab ncu profile driver not enabled", 1


def colab_invoke_ood_smoke(
    session: str,
    lock_path: Path,
    reference_source: str,
    candidate_source: str | bytes,
    task_id: str,
    timeout: float = 240.0,
) -> tuple[bool, str]:
    """Execute strict `TorchDispatchMode` + OOD-smoke check on the shared Colab GPU."""
    cand_text = candidate_source.decode("utf-8") if isinstance(candidate_source, (bytes, bytearray)) else str(candidate_source)
    sufe_src = (V3_PROBE / "scripts/strict_universal_final_eval.py").read_text(encoding="utf-8")
    remote_script = f"""import os, shutil, subprocess, sys, tempfile, uuid
from pathlib import Path

SUFE_SRC = {sufe_src!r}
REF_SRC = {reference_source!r}
CAND_SRC = {cand_text!r}
TASK_ID = {task_id!r}

workdir = Path(tempfile.gettempdir()) / f"starmind_ood_{{uuid.uuid4().hex[:10]}}"
try:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "sufe.py").write_text(SUFE_SRC, encoding="utf-8")
    (workdir / "ref.py").write_text(REF_SRC, encoding="utf-8")
    (workdir / "cand.py").write_text(CAND_SRC, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(workdir / "sufe.py"),
         "--reference", str(workdir / "ref.py"),
         "--candidate", str(workdir / "cand.py"),
         "--task-id", TASK_ID, "--mode", "ood-smoke", "--strip-template"],
        text=True, capture_output=True,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    raise SystemExit(proc.returncode)
finally:
    shutil.rmtree(workdir, ignore_errors=True)
"""
    p = colab_exec_locked(session, lock_path, remote_script, timeout=timeout)
    detail = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()[-800:]
    return p.returncode == 0, detail
