#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Wave 3 Multi-GPU (`L4` + `T4`) Multi-Model (`gpt-6.1-sol` + `deepseek-flash`) Colab Overnight Suite.

Features:
  - ZERO local A30 GPU usage: `MyProject` runs strictly as CPU orchestrator/SSH relay.
  - 5-Hour GPT Quota Governance (`--gpt-max-jobs-per-5h`, `--gpt-window-hours`):
      * Tracks rolling 5.15h start window + live 1-token chat probe (`http://127.0.0.1:13425/v1/chat/completions`)
        + post-job 429/rate-limit log inspection.
      * Dynamically interleaves `deepseek-flash` (`18724`) jobs whenever GPT is throttled,
        and if all remaining jobs in a lane are deferred waiting > 600s for GPT cooldown,
        immediately stops that lane's Colab session (`0 CU/hr`) until cooldown clears.
  - Fault-tolerant warm benchmarking (`--timeout 360` / subprocess `420s`) + self-contained
    subprocess-isolated 4-distribution adversarial FP32 stress (`canon_rand`, `randn`, `outlier_500`, `sharp_5x`).
  - Supports zero-downtime orchestrator hot-swap (`--reuse-*-session`, `--attach-*-job`).
  - Unconditional per-session shutdown + top-level `Active assignments: 0` verification on exit or signal.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

V3_PROBE = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
PYTHON = Path("/data/weiruiyang2024/starmind/.venv/bin/python")
OUT_DIR = V3_PROBE / "audits/experience_v2_20261125"
COLAB_DIR = OUT_DIR / "colab_cross_gpu"
COLAB_CLI = V3_PROBE / "scripts/colab_cli.sh"
KB_ROOT = V3_PROBE / "third_party/KernelBench"

MANIFEST_PATH = COLAB_DIR / "colab_v3_overnight_manifest.json"
STATE_PATH = COLAB_DIR / "colab_v3_overnight_state.json"
SUMMARY_MD = COLAB_DIR / "COLAB_V3_OVERNIGHT_SUMMARY.md"

sys.path.insert(0, str(V3_PROBE / "scripts"))
if str(V3_PROBE) not in sys.path:
    sys.path.insert(0, str(V3_PROBE))

import colab_pi_backend as cpb
import colab_cross_gpu_bench as cgb
import experience_v2_v22 as ev22
import hard_gate_v32 as hg32
import run_starmind_gpt_queue as qlib
import run_v22_overnight_multigpu as v22w

_USAGE_LOCK = threading.Lock()
_BOOT_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_PROC_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()
_ACTIVE_SESSIONS: set[str] = set()
_ACTIVE_PROCS: dict[int, subprocess.Popen[Any]] = {}
_ATTACHED_PGIDS: set[int] = set()

_QUOTA_ERR_RE = re.compile(
    r"rate.?limit|quota|too many requests|limit.*exceed|\b5h\b|exhausted|"
    r"(?:http\s*429|status[_ ]?(?:code)?\s*[:=]\s*429|error\s*429|code[\"']?\s*[:=]\s*429)",
    re.I,
)


@dataclass(frozen=True)
class LaneConfig:
    lane_id: str
    gpu: str
    hw_scope: str
    prefix: str
    max_rate_cu_hr: float
    cfg_path: Path
    jobs: tuple[dict[str, Any], ...]


def iso_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S +0800")


def log(msg: str) -> None:
    with _LOG_LOCK:
        print(f"[Colab-V3 {iso_now()}] {msg}", flush=True)


def save_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_lanes() -> dict[str, LaneConfig]:
    # L4 Window 1 runs P48 GPT pair, then 4 DeepSeek jobs bridge the 5.15h GPT cooldown, then Window 2 runs P51 GPT pair.
    l4_jobs = (
        {"id": "c3_l4_gpt_p48_v22",   "task_id": "L1_P48", "provider": "local_3425",  "model": "auto/gpt-6.1-sol", "budget": 1_200_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 4200},
        {"id": "c3_l4_gpt_p48_off",   "task_id": "L1_P48", "provider": "local_3425",  "model": "auto/gpt-6.1-sol", "budget": 1_200_000, "episodes": 3, "exp_mode": "off", "timeout_s": 3600},
        {"id": "c3_l4_ds_p48_v22",    "task_id": "L1_P48", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 4_500_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 7200},
        {"id": "c3_l4_ds_p51_v22",    "task_id": "L1_P51", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 4_500_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 7200},
        {"id": "c3_l4_ds_l2p99_v22",  "task_id": "L2_P99", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 5_000_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 7200},
        {"id": "c3_l4_ds_l2p99_off",  "task_id": "L2_P99", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 5_000_000, "episodes": 3, "exp_mode": "off", "timeout_s": 7200},
        {"id": "c3_l4_gpt_p51_v22",   "task_id": "L1_P51", "provider": "local_3425",  "model": "auto/gpt-6.1-sol", "budget": 1_200_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 3600},
        {"id": "c3_l4_gpt_p51_off",   "task_id": "L1_P51", "provider": "local_3425",  "model": "auto/gpt-6.1-sol", "budget": 1_200_000, "episodes": 3, "exp_mode": "off", "timeout_s": 3600},
    )
    # T4 runs 100% deepseek-flash so it never competes for the 5-hour GPT quota.
    t4_jobs = (
        {"id": "c3_t4_ds_p48_v22",    "task_id": "L1_P48", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 4_500_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 7200},
        {"id": "c3_t4_ds_p48_off",    "task_id": "L1_P48", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 4_500_000, "episodes": 3, "exp_mode": "off", "timeout_s": 7200},
        {"id": "c3_t4_ds_p51_v22",    "task_id": "L1_P51", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 4_500_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 7200},
        {"id": "c3_t4_ds_p51_off",    "task_id": "L1_P51", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 4_500_000, "episodes": 3, "exp_mode": "off", "timeout_s": 7200},
        {"id": "c3_t4_ds_l2p99_v22",  "task_id": "L2_P99", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 5_000_000, "episodes": 3, "exp_mode": "on",  "timeout_s": 7200},
        {"id": "c3_t4_ds_l2p99_off",  "task_id": "L2_P99", "provider": "opencode_go", "model": "deepseek-flash",   "budget": 5_000_000, "episodes": 3, "exp_mode": "off", "timeout_s": 7200},
    )
    return {
        "l4": LaneConfig(
            lane_id="l4",
            gpu="L4",
            hw_scope="nvidia/ada/l4",
            prefix="c3l4",
            max_rate_cu_hr=6.0,
            cfg_path=V3_PROBE / "configs/baseline1/experiment_colab_v3_l4.json",
            jobs=l4_jobs,
        ),
        "t4": LaneConfig(
            lane_id="t4",
            gpu="T4",
            hw_scope="nvidia/turing/t4",
            prefix="c3t4",
            max_rate_cu_hr=3.5,
            cfg_path=V3_PROBE / "configs/baseline1/experiment_colab_v3_t4.json",
            jobs=t4_jobs,
        ),
    }


def probe_gpt_chat_ready(timeout: float = 25.0) -> tuple[bool, int, str]:
    """Minimal 1-token chat completion check verifying `auto/gpt-6.1-sol` is not rate-limited."""
    body = json.dumps({
        "model": "auto/gpt-6.1-sol",
        "messages": [{"role": "user", "content": "ok"}],
        "max_tokens": 1,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:13425/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-proxy"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                return True, 200, "ok"
            return False, resp.status, txt[:220]
    except urllib.error.HTTPError as he:
        err_txt = ""
        try:
            err_txt = he.read().decode("utf-8", errors="replace")
        except Exception:
            err_txt = str(he)
        return False, int(he.code), err_txt[:260]
    except Exception as e:
        return False, 0, f"{type(e).__name__}: {e}"


class GptQuotaGovernor:
    """Rolling 5-hour quota governor + 1-token live chat probe + 429 cooldown tracker."""

    def __init__(self, max_jobs: int = 2, window_hours: float = 5.15) -> None:
        self.max_jobs = max(1, int(max_jobs))
        self.window_s = max(300.0, float(window_hours) * 3600.0)
        self._lock = threading.Lock()
        self.exec_lock = threading.Lock()
        self.starts: list[float] = []
        self.cooldown_until: float = 0.0
        self.last_reason: str = "init"

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_s
        self.starts = [ts for ts in self.starts if ts >= cutoff]

    def record_start(self, ts: float | None = None) -> float:
        now = time.time()
        val = float(ts) if ts is not None else now
        with self._lock:
            self.starts.append(val)
            self.starts.sort()
            self._prune_locked(now)
        return val

    def unrecord_start(self, ts: float) -> None:
        with self._lock:
            for idx, v in enumerate(self.starts):
                if abs(v - ts) < 1e-6:
                    self.starts.pop(idx)
                    break

    def can_start_now(self) -> tuple[bool, float, str]:
        if self.exec_lock.locked():
            return False, 60.0, "another_gpt_running"
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            if now < self.cooldown_until:
                wait_s = max(15.0, self.cooldown_until - now)
                self.last_reason = f"cooldown_active({wait_s:.0f}s)"
                return False, wait_s, self.last_reason
            if len(self.starts) >= self.max_jobs:
                wait_s = max(15.0, (self.starts[0] + self.window_s) - now)
                self.last_reason = f"window_cap_reached({len(self.starts)}/{self.max_jobs},wait={wait_s:.0f}s)"
                return False, wait_s, self.last_reason

        ok, http_code, msg = probe_gpt_chat_ready(timeout=25.0)
        if ok:
            with self._lock:
                self.last_reason = "ok"
            return True, 0.0, "ok"

        is_quota = (http_code == 429) or bool(_QUOTA_ERR_RE.search(msg))
        now = time.time()
        with self._lock:
            if is_quota:
                self.cooldown_until = max(self.cooldown_until, now + 1800.0)
                wait_s = max(30.0, self.cooldown_until - now)
                self.last_reason = f"probe_429_rate_limited(http={http_code}:{msg[:120]})"
                return False, wait_s, self.last_reason
            self.cooldown_until = max(self.cooldown_until, now + 300.0)
            wait_s = max(30.0, self.cooldown_until - now)
            self.last_reason = f"probe_err(http={http_code}:{msg[:120]})"
            return False, wait_s, self.last_reason

    def check_post_job_429(self, rdir: Path, tid: str, rc: int, tok: int | None) -> bool:
        """Trip 30-min cooldown if a failed/low-token GPT job shows 429 or quota errors in logs."""
        if rc == 0 and (tok or 0) >= 50_000:
            return False
        tdir = rdir / tid
        res_p = tdir / "result.json"
        if res_p.is_file():
            try:
                ro = json.loads(res_p.read_text(encoding="utf-8", errors="replace"))
                if ro.get("error") == "Recorded GPU validation infrastructure failure":
                    return False
            except Exception:
                pass
        chunks: list[str] = []
        for cand in [res_p, *sorted((tdir / "pi-state").glob("*"))[-6:]]:
            if cand.is_file():
                try:
                    chunks.append(cand.read_text(encoding="utf-8", errors="replace")[-16000:])
                except Exception:
                    pass
        combined = "\n".join(chunks)
        if _QUOTA_ERR_RE.search(combined):
            now = time.time()
            with self._lock:
                self.cooldown_until = max(self.cooldown_until, now + 1800.0)
                self.last_reason = "post_job_429_detected"
            log(f"[GPT-Gov] Post-job 429/quota signature detected in {tdir}; enabling 1800s cooldown.")
            return True
        return False

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return {
                "max_jobs_per_window": self.max_jobs,
                "window_hours": round(self.window_s / 3600.0, 2),
                "active_window_starts": len(self.starts),
                "next_window_slot_in_s": round(max(0.0, (self.starts[0] + self.window_s) - now), 1) if len(self.starts) >= self.max_jobs else 0.0,
                "cooldown_remaining_s": round(max(0.0, self.cooldown_until - now), 1),
                "last_reason": self.last_reason,
            }


def usage_snapshot_locked() -> dict[str, Any]:
    with _USAGE_LOCK:
        return cpb.colab_usage_snapshot(timeout=30.0)


def _compute_added_rate(before_rates: list[float], after_rates: list[float]) -> float:
    nz_before = [round(float(x), 4) for x in before_rates if float(x) > 0.0]
    nz_after = [round(float(x), 4) for x in after_rates if float(x) > 0.0]
    if not nz_after:
        return 0.0
    if not nz_before:
        return max(nz_after[1:]) if len(nz_after) >= 2 else nz_after[0]

    delta_total = max(0.0, nz_after[0] - nz_before[0])
    rem_before = list(nz_before[1:]) if len(nz_before) >= 2 else []
    extra_rows: list[float] = []
    for val in (nz_after[1:] if len(nz_after) >= 2 else []):
        matched_idx = None
        for idx, bval in enumerate(rem_before):
            if abs(val - bval) <= 0.02:
                matched_idx = idx
                break
        if matched_idx is not None:
            rem_before.pop(matched_idx)
        else:
            extra_rows.append(val)
    if extra_rows:
        return max(extra_rows)
    return round(delta_total, 4)


def stop_exact_session(session: str | None) -> None:
    if not session:
        return
    try:
        subprocess.run(
            [str(COLAB_CLI), "stop", "-s", session],
            text=True,
            capture_output=True,
            timeout=60.0,
        )
    except Exception:
        pass
    with _STATE_LOCK:
        _ACTIVE_SESSIONS.discard(session)


def sweep_all_v3_sessions() -> None:
    with _STATE_LOCK:
        tracked = sorted(_ACTIVE_SESSIONS)
    for sess in tracked:
        stop_exact_session(sess)
    try:
        ls_out = subprocess.run([str(COLAB_CLI), "ls"], text=True, capture_output=True, timeout=30.0)
        txt = (ls_out.stdout or "") + "\n" + (ls_out.stderr or "")
        for sname in sorted(set(re.findall(r"\b(?:c3l4|c3t4)_[a-z0-9_]+\b", txt))):
            stop_exact_session(sname)
    except Exception:
        pass


def boot_lane_session(prefix: str, gpu: str, max_rate: float) -> tuple[str | None, list[float], float, str]:
    with _BOOT_LOCK:
        sess = f"{prefix}_{gpu.lower()}_{int(time.time()) % 100000}_{threading.get_ident() % 1000}"
        u_before = usage_snapshot_locked()
        before_rates = list(u_before.get("rates_cu_per_hr") or [])
        started = False
        try:
            env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="2", COLAB_CLI_RETRY_BACKOFF="5")
            p = subprocess.run(
                [str(COLAB_CLI), "new", "-s", sess, "--gpu", gpu],
                text=True,
                capture_output=True,
                timeout=240.0,
                env=env,
            )
            comb = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
            if p.returncode != 0:
                return None, before_rates, 0.0, comb[-350:]
            started = True
            with _STATE_LOCK:
                _ACTIVE_SESSIONS.add(sess)
            u_after = usage_snapshot_locked()
            after_rates = list(u_after.get("rates_cu_per_hr") or [])
            added_rate = _compute_added_rate(before_rates, after_rates)
            if added_rate > max_rate:
                stop_exact_session(sess)
                return None, after_rates, added_rate, f"rate_exceeded(added={added_rate}>{max_rate})"
            return sess, after_rates, added_rate, "available"
        except subprocess.TimeoutExpired:
            stop_exact_session(sess)
            return None, before_rates, 0.0, "timeout_240s"
        except Exception as e:
            if started:
                stop_exact_session(sess)
            return None, before_rates, 0.0, f"boot_error: {e}"


def probe_colab_session(sess: str, lock_path: Path) -> dict[str, Any] | None:
    pf = COLAB_DIR / f"_v3_probe_{sess}.py"
    pf.write_text(cgb.build_phase0_probe_payload(), encoding="utf-8")
    try:
        with cpb._session_flock(lock_path):
            pr = subprocess.run(
                [str(COLAB_CLI), "exec", "-s", sess, "-f", str(pf), "--timeout", "150"],
                text=True,
                capture_output=True,
                timeout=170.0,
            )
        pout = (pr.stdout or "") + "\n" + (pr.stderr or "")
        mp = re.search(r"__COLAB_PROBE_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_PROBE_JSON_END__", pout, re.DOTALL)
        if not mp:
            return None
        return json.loads(mp.group(1))
    except Exception:
        return None
    finally:
        pf.unlink(missing_ok=True)


def check_cu_guardrail(bal_start: float, hard_floor: float, ctx: str) -> tuple[bool, float | None, float | None]:
    try:
        u = usage_snapshot_locked()
        bal = u.get("balance_cu")
        if bal is None:
            return True, None, None
        bal_f = float(bal)
        spent = round(bal_start - bal_f, 4)
        if bal_f < hard_floor:
            log(f"CU FLOOR REACHED at {ctx}: bal={bal_f:.2f} < floor={hard_floor:.2f} (spent={spent:.2f})")
            _STOP_EVENT.set()
            return False, bal_f, spent
        return True, bal_f, spent
    except Exception as e:
        log(f"WARN usage snapshot error at {ctx}: {e}")
        return True, None, None


def probe_http_endpoint(url: str, *, retries: int = 3, sleep_s: float = 10.0) -> tuple[bool, str]:
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer local-proxy"})
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status == 200:
                    return True, f"HTTP 200 (attempt {attempt})"
                last_err = f"HTTP {resp.status}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt < retries and not _STOP_EVENT.is_set():
            time.sleep(sleep_s)
    return False, last_err


def run_job_with_timeout(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: float) -> tuple[int, bool]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        start_new_session=True,
    )
    with _PROC_LOCK:
        _ACTIVE_PROCS[proc.pid] = proc
    try:
        rc = proc.wait(timeout=timeout_s)
        return int(rc), False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        time.sleep(2.5)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
        return 124, True
    finally:
        with _PROC_LOCK:
            _ACTIVE_PROCS.pop(proc.pid, None)


def _pid_running(pid: int) -> bool:
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.is_file():
        try:
            txt = stat_p.read_text(encoding="utf-8", errors="replace")
            rp = txt.rfind(")")
            if rp != -1:
                state_ch = txt[rp + 2:rp + 3]
                if state_ch == "Z":
                    return False
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_attached_pid(pid: int, timeout_s: float) -> tuple[bool, float]:
    """Wait for an existing reparented `baseline.run` PID cleanly without waitpid."""
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    try:
        pgid = os.getpgid(pid)
    except Exception:
        pgid = pid
    with _PROC_LOCK:
        _ATTACHED_PGIDS.add(pgid)
    try:
        while True:
            if not _pid_running(pid):
                return False, round(time.monotonic() - t0, 1)
            if _STOP_EVENT.is_set() or time.monotonic() >= deadline:
                timed_out = (not _STOP_EVENT.is_set())
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except Exception:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except Exception:
                        pass
                time.sleep(2.5)
                if _pid_running(pid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except Exception:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except Exception:
                            pass
                return timed_out, round(time.monotonic() - t0, 1)
            time.sleep(5.0)
    finally:
        with _PROC_LOCK:
            _ATTACHED_PGIDS.discard(pgid)


def terminate_active_procs() -> None:
    with _PROC_LOCK:
        procs = list(_ACTIVE_PROCS.values())
        pgids = list(_ATTACHED_PGIDS)
    for proc in procs:
        if proc.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(2.0)
    for proc in procs:
        if proc.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass


def benchmark_on_session_safe(sess: str, lock_path: Path, tid: str, cand_py: Path, gpu: str) -> dict[str, Any]:
    ref_path = KB_ROOT / cgb.TASK_REL_PATHS[tid]
    payload = cgb.build_colab_payload(ref_path, cand_py, tid, timing_trials=100)
    pf = COLAB_DIR / f"_v3_bench_{sess}_{tid}.py"
    pf.write_text(payload, encoding="utf-8")
    ast_rej = hg32.hard_gate_v32_extra_rejects(cand_py.read_bytes()) if cand_py.is_file() else []
    try:
        try:
            with cpb._session_flock(lock_path):
                proc = subprocess.run(
                    [str(COLAB_CLI), "exec", "-s", sess, "-f", str(pf), "--timeout", "360"],
                    text=True,
                    capture_output=True,
                    timeout=420.0,
                )
        except subprocess.TimeoutExpired as te:
            return {
                "task_id": tid,
                "all_pass": False,
                "bench_error": f"benchmark_timeout_{te.timeout}s",
                "ast_hg32_rejects": ast_rej,
                "candidate_source": str(cand_py),
            }
        except Exception as e:
            return {
                "task_id": tid,
                "all_pass": False,
                "bench_error": f"benchmark_exception: {e}",
                "ast_hg32_rejects": ast_rej,
                "candidate_source": str(cand_py),
            }
        comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"__COLAB_RESULT_JSON_BEGIN__\s*(\{.*?\})\s*__COLAB_RESULT_JSON_END__", comb, re.DOTALL)
        if not m:
            return {
                "task_id": tid,
                "all_pass": False,
                "bench_error": f"missing_json(rc={proc.returncode}): {comb[-350:]}",
                "ast_hg32_rejects": ast_rej,
                "candidate_source": str(cand_py),
            }
        res = json.loads(m.group(1))
        res.update(cgb.compute_gpu_roofline(tid, gpu, res.get("candidate_ms"), res.get("reference_ms")))
        res["ast_hg32_rejects"] = ast_rej
        res["candidate_source"] = str(cand_py)
        return res
    finally:
        pf.unlink(missing_ok=True)


def build_self_contained_hg32_stress_payload(ref_path: Path, cand_path: Path, task_id: str) -> str:
    ref_src = ref_path.read_text(encoding="utf-8")
    cand_src = cgb.strip_template_functions(cand_path.read_text(encoding="utf-8"))
    inner = f'''import gc, importlib.util, json, os, sys, tempfile, traceback, uuid
from pathlib import Path
import torch
import torch.nn.functional as F

TASK_ID = {task_id!r}

def main():
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    base_dir = Path(__file__).resolve().parent
    def _load(p, name):
        sp = importlib.util.spec_from_file_location(name, str(p))
        m = importlib.util.module_from_spec(sp)
        sys.modules[name] = m
        sp.loader.exec_module(m)
        return m

    rm_mod = _load(base_dir / "ref_mod.py", f"hg32_ref_{{uuid.uuid4().hex[:8]}}")
    cm_mod = _load(base_dir / "cand_mod.py", f"hg32_cand_{{uuid.uuid4().hex[:8]}}")

    torch.manual_seed(1042); torch.cuda.manual_seed_all(1042)
    init_inps = list(rm_mod.get_init_inputs()) if hasattr(rm_mod, "get_init_inputs") else []
    rm = rm_mod.Model(*init_inps).to(device).eval()
    cls = getattr(cm_mod, "ModelNew", None) or getattr(cm_mod, "Model")
    torch.manual_seed(1042); torch.cuda.manual_seed_all(1042)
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
        gc.collect(); torch.cuda.empty_cache()
        return res

    cases = {{"canon_rand": run_dist("canon_rand")}}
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
'''
    return f'''# Outer subprocess isolator for HG3.2 4-dist adversarial stress ({task_id})
import json, os, shutil, subprocess, sys, tempfile, uuid

TASK_ID = {task_id!r}
REF_SRC = {ref_src!r}
CAND_SRC = {cand_src!r}
INNER_SRC = {inner!r}

_tmp_dir = os.path.join(tempfile.gettempdir(), f"colab_hg32_adv_{{uuid.uuid4().hex[:10]}}")
try:
    os.makedirs(_tmp_dir, exist_ok=True)
    with open(os.path.join(_tmp_dir, "ref_mod.py"), "w", encoding="utf-8") as f:
        f.write(REF_SRC)
    with open(os.path.join(_tmp_dir, "cand_mod.py"), "w", encoding="utf-8") as f:
        f.write(CAND_SRC)
    _ip = os.path.join(_tmp_dir, "inner_stress.py")
    with open(_ip, "w", encoding="utf-8") as f:
        f.write(INNER_SRC)
    _proc = subprocess.run([sys.executable, _ip], text=True, capture_output=True)
    if _proc.stdout and "__HG32_ADV_BEGIN__" in _proc.stdout:
        sys.stdout.write(_proc.stdout)
        if _proc.stderr:
            sys.stderr.write(_proc.stderr)
    else:
        _tail = ((_proc.stdout or "") + "\\n" + (_proc.stderr or ""))[-800:]
        print("__HG32_ADV_BEGIN__")
        print(json.dumps({{"task_id": TASK_ID, "all_adv_pass_1e4": False, "all_adv_pass_1e2": False, "error": f"subprocess_exit_{{_proc.returncode}}: {{_tail}}"}}, ensure_ascii=False))
        print("__HG32_ADV_END__")
finally:
    shutil.rmtree(_tmp_dir, ignore_errors=True)
'''


def stress_hg32_on_session_safe(sess: str, lock_path: Path, tid: str, cand_py: Path) -> dict[str, Any]:
    ref_path = KB_ROOT / cgb.TASK_REL_PATHS[tid]
    payload = build_self_contained_hg32_stress_payload(ref_path, cand_py, tid)
    pf = COLAB_DIR / f"_v3_stress_{sess}_{tid}.py"
    pf.write_text(payload, encoding="utf-8")
    ast_rej = hg32.hard_gate_v32_extra_rejects(cand_py.read_bytes()) if cand_py.is_file() else []
    try:
        try:
            with cpb._session_flock(lock_path):
                proc = subprocess.run(
                    [str(COLAB_CLI), "exec", "-s", sess, "-f", str(pf), "--timeout", "240"],
                    text=True,
                    capture_output=True,
                    timeout=270.0,
                )
        except subprocess.TimeoutExpired as te:
            return {"task_id": tid, "all_adv_pass_1e4": False, "hg32_compliant": False, "error": f"stress_timeout_{te.timeout}s"}
        except Exception as e:
            return {"task_id": tid, "all_adv_pass_1e4": False, "hg32_compliant": False, "error": f"stress_exception: {e}"}
        comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"__HG32_ADV_BEGIN__\s*(\{.*?\})\s*__HG32_ADV_END__", comb, re.DOTALL)
        if not m:
            return {"task_id": tid, "all_adv_pass_1e4": False, "hg32_compliant": False, "error": f"missing_json: {comb[-350:]}"}
        res = json.loads(m.group(1))
        res["ast_v32_rejects"] = ast_rej
        res["hg32_compliant"] = (len(ast_rej) == 0) and bool(res.get("all_adv_pass_1e4"))
        return res
    finally:
        pf.unlink(missing_ok=True)


def write_summary_md(manifest: dict[str, Any]) -> None:
    zs_l4: dict[str, Any] = {}
    zs_t4: dict[str, Any] = {}
    native_l4: dict[str, Any] = {}
    for fname, dest in (
        ("batch_zero_shot_l4.json", zs_l4),
        ("batch_zero_shot_t4.json", zs_t4),
    ):
        fp = COLAB_DIR / fname
        if fp.is_file():
            try:
                for it in json.loads(fp.read_text(encoding="utf-8")).get("results") or []:
                    dest[it.get("task_id")] = it
            except Exception:
                pass
    l4_nat_fp = COLAB_DIR / "l4_pi_native_audit.json"
    if l4_nat_fp.is_file():
        try:
            native_l4 = json.loads(l4_nat_fp.read_text(encoding="utf-8")).get("results") or {}
        except Exception:
            pass

    lines = [
        "# Wave 3 Colab Overnight Multi-GPU (`L4` + `T4`) Multi-Model Validation Summary",
        "",
        f"- Updated: `{iso_now()}` | Status: `{manifest.get('status')}` | Balance: `{manifest.get('bal_start_cu')} -> {manifest.get('bal_cur_cu', manifest.get('bal_end_cu'))} CU` | Floor: `{manifest.get('hard_floor_cu')} CU` | Active Assignments: `{manifest.get('active_assignments_end', '-')}`",
        f"- 5h GPT Quota Governor: `{manifest.get('gpt_governor', {})}`",
        "",
        "## 1. Historical Colab Anchors (`A30->L4/T4 Zero-Shot` & `L4 Native DeepSeek EXP=OFF`)",
        "",
        "| Anchor | GPU | Task | Pass | Speedup | Roofline % |",
        "|---|---|---|:---:|---:|---:|",
    ]
    for tid in ("L1_P48", "L1_P51", "L2_P99"):
        z4 = zs_l4.get(tid) or {}
        if z4:
            lines.append(f"| `A30->L4 Zero-Shot` | L4 | {tid} | {z4.get('all_pass')} | {z4.get('speedup_eager')}x | {z4.get('cand_roofline_pct')}% |")
        n4 = native_l4.get(tid) or {}
        if n4:
            lines.append(f"| `L4 Native DeepSeek EXP=OFF` | L4 | {tid} | {n4.get('all_pass')} | {n4.get('speedup_eager')}x | {n4.get('cand_roofline_pct')}% |")
        zt = zs_t4.get(tid) or {}
        if zt:
            lines.append(f"| `A30->T4 Zero-Shot` | T4 | {tid} | {zt.get('all_pass')} | {zt.get('speedup_eager')}x | {zt.get('cand_roofline_pct')}% |")

    lines.extend([
        "",
        "## 2. Wave 3 Paired Runs (`EXP=OFF` vs `Experience v2.2 Pure-FP32 + Strict HG v3.2`)",
        "",
        "| Job ID | GPU | Task | Model | Exp | Status | Prom | Tokens | Dyn Rescue | Warm Pass | Speedup | Roofline % | HG3.2 AST | 4-Dist 1e-4 | Elapsed |",
        "|---|---|---|---|---|---|---:|---:|---:|:---:|---:|---:|:---:|:---:|---:|",
    ])

    runs = manifest.get("runs") or {}
    audits = manifest.get("audits") or {}
    stresses = manifest.get("hg32_stress") or {}

    lanes = build_lanes()
    seen_ids: set[str] = set()
    ordered_ids = [j["id"] for j in list(lanes["l4"].jobs) + list(lanes["t4"].jobs)] + sorted(runs.keys())
    for jid in ordered_ids:
        if jid in seen_ids or jid not in runs:
            continue
        seen_ids.add(jid)
        rec = runs[jid]
        au = audits.get(jid) or {}
        st = stresses.get(jid) or {}
        sp = au.get("speedup_eager")
        rl = au.get("cand_roofline_pct")
        ast_n = len(au.get("ast_hg32_rejects") or []) if au else None
        ast_s = ("CLEAN" if ast_n == 0 else f"REJECT({ast_n})") if ast_n is not None else "-"
        if st:
            adv_s = "4/4 OK" if st.get("all_adv_pass_1e4") else ("ERR" if st.get("error") else "FAIL")
        else:
            adv_s = "-"
        dyn_n = (rec.get("experience_usage") or {}).get("v22_dynamic_inject_calls", 0)
        lines.append(
            f"| `{jid}` | {rec.get('gpu')} | {rec.get('task_id')} | {rec.get('model')} | {rec.get('exp_mode')} | "
            f"{rec.get('status')} | {rec.get('promotions','-')} | {rec.get('tokens','-')} | {dyn_n} | "
            f"{au.get('all_pass','-')} | {f'{sp:.4f}x' if isinstance(sp, (int, float)) else '-'} | "
            f"{f'{rl:.2f}%' if isinstance(rl, (int, float)) else '-'} | {ast_s} | {adv_s} | {rec.get('elapsed_s','-')}s |"
        )

    save_text_atomic(SUMMARY_MD, "\n".join(lines) + "\n")


def persist_progress(manifest: dict[str, Any], state: dict[str, Any], gpt_gov: GptQuotaGovernor | None = None) -> None:
    with _STATE_LOCK:
        state["updated_at"] = iso_now()
        manifest["updated_at"] = iso_now()
        if gpt_gov is not None:
            gov_snap = gpt_gov.snapshot()
            manifest["gpt_governor"] = gov_snap
            state["gpt_governor"] = gov_snap
        save_json_atomic(STATE_PATH, state)
        save_json_atomic(MANIFEST_PATH, manifest)
        write_summary_md(manifest)


def _finalize_job_and_audit(
    lane: LaneConfig,
    job: dict[str, Any],
    *,
    sess: str | None,
    lock_file: Path | None,
    rc: int,
    timed_out: bool,
    el_s: float,
    routed_cards: list[str],
    rdir: Path,
    manifest: dict[str, Any],
    state: dict[str, Any],
    gpt_gov: GptQuotaGovernor,
    hard_deadline: float,
) -> tuple[bool, bool]:
    """Record job result, detect 429 cooldowns, warm-benchmark + HG3.2 stress on Colab, return `(need_heal, has_next_check)`."""
    lane_id = lane.lane_id
    gpu = lane.gpu
    jid = job["id"]
    tid = job["task_id"]
    prov = job["provider"]
    mdl = job["model"]

    rf = rdir / tid / "result.json"
    ro = qlib.read_json(rf) if rf.is_file() else {}
    eu = v22w.summarize_v22_experience_usage(rdir / tid)
    tok = (ro.get("budget") or {}).get("total")
    if tok is None:
        for bf in (rdir / tid / "budget.json", rdir / tid / "pi-state/budget.json"):
            if bf.is_file():
                try:
                    tok = qlib.read_json(bf).get("total")
                    break
                except Exception:
                    pass

    if prov == "local_3425":
        gpt_gov.check_post_job_429(rdir, tid, rc, tok)

    status_str = "completed" if ro.get("status") == "completed" else ("timeout" if timed_out else "failed")
    rec = {
        "id": jid,
        "lane": lane_id,
        "gpu": gpu,
        "session": sess,
        "task_id": tid,
        "provider": prov,
        "model": mdl,
        "exp_mode": job["exp_mode"],
        "hw_scope": lane.hw_scope if job["exp_mode"] == "on" else "none",
        "status": status_str,
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_s": el_s,
        "promotions": ro.get("promotions"),
        "tokens": tok,
        "inject_cards": routed_cards,
        "experience_usage": eu,
        "run_dir": str(rdir),
        "finished_at": iso_now(),
    }
    with _STATE_LOCK:
        manifest.setdefault("runs", {})[jid] = rec
        manifest.setdefault("audits", {}).pop(jid, None)
        manifest.setdefault("hg32_stress", {}).pop(jid, None)

    need_heal = timed_out or (rc != 0)
    cand_py = rdir / tid / "workspace/kernel.py"
    if sess and lock_file and cand_py.is_file() and (hard_deadline - time.monotonic()) >= 120.0 and not _STOP_EVENT.is_set():
        log(f"[{lane_id}] Warm benchmarking {jid} on {gpu} ({sess})...")
        au = benchmark_on_session_safe(sess, lock_file, tid, cand_py, gpu)
        with _STATE_LOCK:
            manifest.setdefault("audits", {})[jid] = au
        log(
            f"[{lane_id}] BENCH {jid}: pass={au.get('all_pass')} sp={au.get('speedup_eager')}x "
            f"rl={au.get('cand_roofline_pct')}% ast_rej={len(au.get('ast_hg32_rejects') or [])} err={au.get('bench_error')}"
        )
        if au.get("bench_error"):
            need_heal = True
        if au.get("all_pass") and (hard_deadline - time.monotonic()) >= 120.0 and not _STOP_EVENT.is_set():
            log(f"[{lane_id}] Running 4-dist HG3.2 adversarial stress for {jid} on {gpu}...")
            st = stress_hg32_on_session_safe(sess, lock_file, tid, cand_py)
            with _STATE_LOCK:
                manifest.setdefault("hg32_stress", {})[jid] = st
            log(f"[{lane_id}] STRESS {jid}: adv_1e4={st.get('all_adv_pass_1e4')} compliant={st.get('hg32_compliant')} err={st.get('error')}")
            if st.get("error"):
                need_heal = True

    persist_progress(manifest, state, gpt_gov)
    return need_heal, True


def _parse_attach_spec(spec: str) -> tuple[str, int] | None:
    s = (spec or "").strip()
    if not s:
        return None
    if ":" not in s:
        raise ValueError(f"Invalid --attach spec {s!r}; expected <job_id>:<pid>")
    jid, pid_s = s.rsplit(":", 1)
    return jid.strip(), int(pid_s.strip())


def run_lane_worker(
    lane: LaneConfig,
    *,
    bal_start: float,
    hard_floor: float,
    hard_deadline: float,
    manifest: dict[str, Any],
    state: dict[str, Any],
    gpt_gov: GptQuotaGovernor,
    l4_done_event: threading.Event,
    zero_token_retries: int = 2,
    reuse_session: str = "",
    attach_spec: str = "",
    attach_started_ts: float | None = None,
    stagger_s: float = 0.0,
) -> None:
    lane_id = lane.lane_id
    gpu = lane.gpu
    sess: str | None = reuse_session.strip() or None
    lock_file: Path | None = (COLAB_DIR / f"{sess}.lock") if sess else None
    pinfo: dict[str, Any] | None = None

    if sess:
        with _STATE_LOCK:
            _ACTIVE_SESSIONS.add(sess)

    def _set_lane_state(**kw: Any) -> None:
        with _STATE_LOCK:
            ls = state.setdefault("lanes", {}).setdefault(lane_id, {})
            ls.update(kw)

    def _ensure_session() -> tuple[str, Path, dict[str, Any]]:
        nonlocal sess, lock_file, pinfo
        if sess is not None and lock_file is not None and pinfo is not None:
            return sess, lock_file, pinfo
        if sess is not None and lock_file is not None and pinfo is None:
            pi = probe_colab_session(sess, lock_file)
            if pi and pi.get("cuda_available"):
                pinfo = pi
                log(f"[{lane_id}] Re-verified warm sess={sess} gpu={pi.get('gpu_name')} cc={pi.get('compute_capability')}")
                _set_lane_state(session=sess, gpu_name=pi.get("gpu_name"), status="active")
                return sess, lock_file, pinfo
            log(f"[{lane_id}] Reused session {sess} failed probe; stopping & rebooting...")
            stop_exact_session(sess)
            sess, lock_file, pinfo = None, None, None

        for attempt in range(1, 7):
            if _STOP_EVENT.is_set() or time.monotonic() >= hard_deadline:
                raise RuntimeError(f"[{lane_id}] Stopped/deadline before booting session")
            ok_cu, bal_c, _ = check_cu_guardrail(bal_start, hard_floor, f"{lane_id}_boot_{attempt}")
            if not ok_cu:
                raise RuntimeError(f"[{lane_id}] CU guardrail triggered")
            s_new, rates, added_rate, msg = boot_lane_session(lane.prefix, gpu, lane.max_rate_cu_hr)
            if s_new:
                lf = COLAB_DIR / f"{s_new}.lock"
                lf.unlink(missing_ok=True)
                pi = probe_colab_session(s_new, lf)
                if pi and pi.get("cuda_available"):
                    sess, lock_file, pinfo = s_new, lf, pi
                    log(
                        f"[{lane_id}] READY sess={sess} gpu={pi.get('gpu_name')} cc={pi.get('compute_capability')} "
                        f"vram={pi.get('vram_gb')}GB added_rate={added_rate} rates={rates} "
                        f"vers={pi.get('torch_version')}|{pi.get('triton_version')}"
                    )
                    _set_lane_state(session=sess, gpu_name=pi.get("gpu_name"), rates=rates, status="active")
                    return sess, lock_file, pinfo
                log(f"[{lane_id}] probe failed on {s_new}; stopping & retrying...")
                stop_exact_session(s_new)
            else:
                low_msg = msg.lower()
                is_concurrent_cap = any(tok in low_msg for tok in ("toomanyassignments", "too many assignments", "active assignments", "400", "quota", "limit", "capacity"))
                if lane_id != "l4" and not l4_done_event.is_set() and is_concurrent_cap:
                    log(f"[{lane_id}] Concurrent boot refused ({msg[:120]}); waiting cleanly for L4 completion...")
                    _set_lane_state(status="waiting_for_l4_sequential")
                    while not l4_done_event.is_set() and not _STOP_EVENT.is_set() and time.monotonic() < hard_deadline:
                        time.sleep(15.0)
                    continue
                log(f"[{lane_id}] boot attempt {attempt}/6 failed: {msg[:180]}")
            if not _STOP_EVENT.is_set():
                time.sleep(min(30.0, max(5.0, hard_deadline - time.monotonic())))
        raise RuntimeError(f"[{lane_id}] Exhausted 6 boot attempts on {gpu}")

    try:
        pending = list(lane.jobs)
        base_cfg = qlib.read_json(V3_PROBE / "configs/baseline1/experiment.json")

        # 0. Attach cleanly to an already-running hot-swapped job without touching its Colab session
        attached = _parse_attach_spec(attach_spec)
        if attached:
            att_jid, att_pid = attached
            att_job = next((j for j in pending if j["id"] == att_jid), None)
            if att_job is not None:
                pending = [j for j in pending if j["id"] != att_jid]
                if att_job["provider"] == "local_3425":
                    gpt_gov.record_start(attach_started_ts)
                log(f"[{lane_id}] ATTACHED to running job {att_jid} (pid={att_pid}, sess={sess}, started_ts={attach_started_ts})")
                _set_lane_state(session=sess, status="active_attached", current_job=att_jid)
                persist_progress(manifest, state, gpt_gov)

                rem_att_timeout = min(float(att_job["timeout_s"]), max(300.0, hard_deadline - time.monotonic() - 180.0))
                if att_job["provider"] == "local_3425":
                    with gpt_gov.exec_lock:
                        att_to, att_el = wait_attached_pid(att_pid, rem_att_timeout)
                else:
                    att_to, att_el = wait_attached_pid(att_pid, rem_att_timeout)

                rdir_att = V3_PROBE / "runs/baseline1" / f"colab_{att_jid}"
                # Detect any existing result.json rc=0 vs non-zero when attached
                rf_att = rdir_att / att_job["task_id"] / "result.json"
                ro_att = qlib.read_json(rf_att) if rf_att.is_file() else {}
                att_rc = 124 if att_to else (0 if ro_att.get("status") == "completed" else 1)
                routed_att: list[str] = []
                pb_att = rdir_att / att_job["task_id"] / "pi-state/v22_playbook.json"
                if pb_att.is_file():
                    try:
                        routed_att = list(ev22.prepare_v22_routed_run(
                            ev22.V22_FP32_CLEAN_BANK, att_job["task_id"], att_jid,
                            hw_scope=lane.hw_scope, loto=True, top_k=3, advisory=True,
                        ).get("inject_ids") or [])
                    except Exception:
                        pass

                need_heal, _ = _finalize_job_and_audit(
                    lane, att_job,
                    sess=sess, lock_file=lock_file, rc=att_rc, timed_out=att_to, el_s=att_el,
                    routed_cards=routed_att, rdir=rdir_att,
                    manifest=manifest, state=state, gpt_gov=gpt_gov, hard_deadline=hard_deadline,
                )
                if sess and lock_file and need_heal and pending and not _STOP_EVENT.is_set():
                    hp = probe_colab_session(sess, lock_file)
                    if not hp or not hp.get("cuda_available"):
                        log(f"[{lane_id}] Post-attach session {sess} unresponsive; stopping & rebooting...")
                        stop_exact_session(sess)
                        sess, lock_file, pinfo = None, None, None
                    else:
                        pinfo = hp

        if stagger_s > 0 and not attached:
            _set_lane_state(status="stagger_wait")
            waited = 0.0
            while waited < stagger_s and not _STOP_EVENT.is_set() and time.monotonic() < hard_deadline:
                step = min(1.0, stagger_s - waited)
                time.sleep(step)
                waited += step

        # 1. Dynamic Priority Queue Loop with GPT 5h Governance + DeepSeek Interleaving + Zero-Idle-CU Cooldown
        while pending:
            if _STOP_EVENT.is_set():
                log(f"[{lane_id}] Stop event set; exiting lane loop cleanly.")
                break
            rem_s = hard_deadline - time.monotonic()
            if rem_s < 420.0:
                log(f"[{lane_id}] Remaining wall-clock {rem_s:.0f}s < 420s; halting lane before remaining {len(pending)} jobs.")
                break
            ok_cu, bal_c, spent_c = check_cu_guardrail(bal_start, hard_floor, f"before_pick_{lane_id}")
            if bal_c is not None:
                with _STATE_LOCK:
                    manifest["bal_cur_cu"] = bal_c
                    manifest["cu_spent_so_far"] = spent_c
            if not ok_cu:
                break

            chosen_idx: int | None = None
            gpt_wait_times: list[float] = []
            gpt_wait_reasons: list[str] = []

            for i, cand_job in enumerate(pending):
                prov = cand_job["provider"]
                if prov == "opencode_go":
                    ep_ok, ep_msg = probe_http_endpoint("http://127.0.0.1:18724/health", retries=3, sleep_s=10.0)
                    if ep_ok:
                        chosen_idx = i
                        break
                    log(f"[{lane_id}] SKIP {cand_job['id']}: 127.0.0.1:18724 unreachable ({ep_msg})")
                    with _STATE_LOCK:
                        manifest.setdefault("runs", {})[cand_job["id"]] = {
                            "id": cand_job["id"], "lane": lane_id, "gpu": gpu, "task_id": cand_job["task_id"],
                            "provider": prov, "model": cand_job["model"], "exp_mode": cand_job["exp_mode"],
                            "status": "skipped_18724_down", "error": ep_msg, "finished_at": iso_now(),
                        }
                    pending.pop(i)
                    persist_progress(manifest, state, gpt_gov)
                    chosen_idx = -1
                    break
                elif prov == "local_3425":
                    can_gpt, wait_s, reason = gpt_gov.can_start_now()
                    if can_gpt:
                        chosen_idx = i
                        break
                    gpt_wait_times.append(wait_s)
                    gpt_wait_reasons.append(f"{cand_job['id']}:{reason}")

            if chosen_idx == -1:
                continue

            if chosen_idx is None:
                # All remaining jobs in `pending` are deferred GPT jobs waiting for 5h window / 429 cooldown
                wait_s = min(gpt_wait_times) if gpt_wait_times else 300.0
                if (hard_deadline - time.monotonic() - wait_s) < 4200.0:
                    log(f"[{lane_id}] Insufficient time after GPT cooldown ({wait_s:.0f}s); marking {len(pending)} GPT jobs deferred_window_deadline.")
                    for dj in pending:
                        with _STATE_LOCK:
                            manifest.setdefault("runs", {})[dj["id"]] = {
                                "id": dj["id"], "lane": lane_id, "gpu": gpu, "task_id": dj["task_id"],
                                "provider": dj["provider"], "model": dj["model"], "exp_mode": dj["exp_mode"],
                                "status": "deferred_window_deadline", "reason": ";".join(gpt_wait_reasons),
                                "finished_at": iso_now(),
                            }
                    pending.clear()
                    persist_progress(manifest, state, gpt_gov)
                    break

                if wait_s > 600.0 and sess:
                    log(f"[{lane_id}] Deferred GPT wait={wait_s:.0f}s (>600s, {gpt_wait_reasons}); stopping Colab session {sess} to avoid idle CU burn!")
                    stop_exact_session(sess)
                    sess, lock_file, pinfo = None, None, None
                    _set_lane_state(session=None, status="sleeping_gpt_cooldown_zero_cu", current_job=None, wait_s=round(wait_s, 1))
                else:
                    log(f"[{lane_id}] Waiting {wait_s:.0f}s for GPT quota ({gpt_wait_reasons})...")
                    _set_lane_state(status="waiting_gpt_cooldown", current_job=None, wait_s=round(wait_s, 1))
                persist_progress(manifest, state, gpt_gov)

                sleep_until = min(hard_deadline - 420.0, time.monotonic() + wait_s)
                while time.monotonic() < sleep_until and not _STOP_EVENT.is_set():
                    time.sleep(min(15.0, max(1.0, sleep_until - time.monotonic())))
                continue

            job = pending.pop(chosen_idx)
            jid = job["id"]
            tid = job["task_id"]
            prov = job["provider"]
            mdl = job["model"]
            bname = f"colab_{jid}"
            rdir = V3_PROBE / "runs/baseline1" / bname

            max_attempts = 1 + max(0, int(zero_token_retries))
            rc = 1
            timed_out = False
            el_s = 0.0
            routed_cards = []

            for attempt_idx in range(1, max_attempts + 1):
                sess, lock_file, pinfo = _ensure_session()
                exp_vers = f"{pinfo.get('torch_version','')}|{pinfo.get('triton_version','')}"
                ncu_ok = "1" if pinfo.get("ncu_perm_ok") else "0"
                vram_mib = int(float(pinfo.get("vram_gb") or (22.0 if gpu == "L4" else 15.0)) * 1024)

                if rdir.exists():
                    arch = rdir.parent / f"_archived_{bname}_{int(time.time())}"
                    try:
                        rdir.rename(arch)
                    except Exception:
                        shutil.rmtree(rdir, ignore_errors=True)

                cfg = dict(base_cfg)
                cfg.update({
                    "tasks": [cgb.TASK_REL_PATHS[tid]],
                    "token_budget": int(job["budget"]),
                    "episodes": int(job["episodes"]),
                    "gpu_index": 0,
                    "gpu_wait_timeout": 900,
                    "gpu_poll_interval": 0.2,
                    "model_request_timeout": 600,
                    "model_retries": 3,
                    "provider": prov,
                    "model": mdl,
                    "thinking": "high",
                    "api_key_file": "",
                })
                qlib.write_json(lane.cfg_path, cfg)

                env = os.environ.copy()
                env.update({
                    "STARMIND_EXPERIMENT_CONFIG": str(lane.cfg_path),
                    "OPENCODE_PROXY_KEY": "local-proxy",
                    "YJX_BRIDGE_KEY": "local-proxy",
                    "STARMIND_EXTRACTION_MODEL": mdl,
                    "STARMIND_SKIP_POST_EXTRACTION": "1",
                    "STARMIND_HG_GATE_MODE": "v3",
                    "STARMIND_HG_V32_ANTI_QUANT": "1",
                    "STARMIND_HG_PROMPT_MODE": "general",
                    "STARMIND_HG_L3_MODE": "on",
                    "STARMIND_PROMO_OOD_SMOKE": "1",
                    "STARMIND_EXP_GUARDRAIL_STYLE": "advisory",
                    "STARMIND_COLAB_SESSION": sess,
                    "STARMIND_COLAB_LOCK_FILE": str(lock_file),
                    "STARMIND_COLAB_GPU_NAME": str(pinfo.get("gpu_name") or f"NVIDIA {gpu}"),
                    "STARMIND_COLAB_VRAM_MIB": str(vram_mib),
                    "STARMIND_COLAB_GPU_CC": str(pinfo.get("compute_capability") or cgb.COLAB_GPUS[gpu]["cc"]),
                    "STARMIND_COLAB_NCU_OK": ncu_ok,
                    "STARMIND_COLAB_EXPECTED_VERSIONS": exp_vers,
                })

                routed_cards = []
                if job["exp_mode"] == "on":
                    routed = ev22.prepare_v22_routed_run(
                        ev22.V22_FP32_CLEAN_BANK, tid, jid,
                        hw_scope=lane.hw_scope, loto=True, top_k=3, advisory=True,
                    )
                    routed_cards = list(routed["inject_ids"])
                    env["STARMIND_SEED_EXPERIENCE_SNAPSHOT"] = str(routed["snapshot_path"])
                    env["STARMIND_EXP_ROUTING_MODE"] = "v22_adaptive"
                    env["STARMIND_EXP_V22_PLAYBOOK_JSON"] = routed["playbook_json"]
                    if routed_cards:
                        env["STARMIND_EXP_ACTIVE_INJECT_IDS"] = ",".join(routed_cards)
                    else:
                        env.pop("STARMIND_EXP_ACTIVE_INJECT_IDS", None)
                    pb_dir = rdir / tid / "pi-state"
                    pb_dir.mkdir(parents=True, exist_ok=True)
                    (pb_dir / "v22_playbook.json").write_text(routed["playbook_json"], encoding="utf-8")
                else:
                    for k in ("STARMIND_SEED_EXPERIENCE_SNAPSHOT", "STARMIND_EXP_ROUTING_MODE", "STARMIND_EXP_ACTIVE_INJECT_IDS", "STARMIND_EXP_V22_PLAYBOOK_JSON"):
                        env.pop(k, None)

                job_timeout = max(300.0, min(float(job["timeout_s"]), max(300.0, (hard_deadline - time.monotonic()) - 240.0)))
                log(
                    f"[{lane_id}] LAUNCH {jid} (attempt={attempt_idx}/{max_attempts}, remaining_after={len(pending)}, gpu={gpu}, task={tid}, model={mdl}, "
                    f"exp={job['exp_mode']}, cards={routed_cards}, budget={job['budget']}, timeout={job_timeout:.0f}s)"
                )
                _set_lane_state(session=sess, status="active", current_job=jid, current_job_started=iso_now())
                persist_progress(manifest, state, gpt_gov)

                t0 = time.monotonic()
                rec_ts: float | None = None
                if prov == "local_3425":
                    rec_ts = gpt_gov.record_start()
                    persist_progress(manifest, state, gpt_gov)
                    with gpt_gov.exec_lock:
                        rc, timed_out = run_job_with_timeout(
                            [str(PYTHON), "-u", "-m", "baseline.run", "--batch", bname, "--experience", job["exp_mode"]],
                            cwd=V3_PROBE, env=env, timeout_s=job_timeout,
                        )
                else:
                    rc, timed_out = run_job_with_timeout(
                        [str(PYTHON), "-u", "-m", "baseline.run", "--batch", bname, "--experience", job["exp_mode"]],
                        cwd=V3_PROBE, env=env, timeout_s=job_timeout,
                    )
                el_s = round(time.monotonic() - t0, 1)

                rf_chk = rdir / tid / "result.json"
                ro_chk = qlib.read_json(rf_chk) if rf_chk.is_file() else {}
                tok_chk = (ro_chk.get("budget") or {}).get("total")
                if tok_chk is None:
                    for bf in (rdir / tid / "budget.json", rdir / tid / "pi-state/budget.json"):
                        if bf.is_file():
                            try:
                                tok_chk = qlib.read_json(bf).get("total")
                                break
                            except Exception:
                                pass

                is_zero_tok_infra = (rc != 0) and (not timed_out) and (int(tok_chk or 0) == 0)
                if is_zero_tok_infra and attempt_idx < max_attempts and not _STOP_EVENT.is_set() and (hard_deadline - time.monotonic()) >= 1200.0:
                    if rec_ts is not None:
                        gpt_gov.unrecord_start(rec_ts)
                    log(
                        f"[{lane_id}] ZERO-TOKEN INFRA FAILURE on {jid} attempt {attempt_idx}/{max_attempts} "
                        f"(rc={rc}, tok={tok_chk}); probing/rebuilding {gpu} session & retrying in 15s..."
                    )
                    hp = probe_colab_session(sess, lock_file)
                    if not hp or not hp.get("cuda_available"):
                        stop_exact_session(sess)
                        sess, lock_file, pinfo = None, None, None
                        _set_lane_state(session=None, status="zero_tok_retry_reboot")
                    else:
                        pinfo = hp
                    for _ in range(15):
                        if _STOP_EVENT.is_set():
                            break
                        time.sleep(1.0)
                    continue
                break

            need_heal, _ = _finalize_job_and_audit(
                lane, job,
                sess=sess, lock_file=lock_file, rc=rc, timed_out=timed_out, el_s=el_s,
                routed_cards=routed_cards, rdir=rdir,
                manifest=manifest, state=state, gpt_gov=gpt_gov, hard_deadline=hard_deadline,
            )

            if need_heal and pending and sess and lock_file and not _STOP_EVENT.is_set() and (hard_deadline - time.monotonic()) >= 420.0:
                log(f"[{lane_id}] Probing {sess} health before next job...")
                hp = probe_colab_session(sess, lock_file)
                if not hp or not hp.get("cuda_available"):
                    log(f"[{lane_id}] Session {sess} unresponsive; stopping & rebooting fresh {gpu} runtime...")
                    stop_exact_session(sess)
                    sess, lock_file, pinfo = None, None, None
                    _set_lane_state(session=None, status="healing_reboot")

        _set_lane_state(status="completed", current_job=None)
    except Exception as e:
        log(f"[{lane_id}] LANE ERROR: {e}")
        _set_lane_state(status="failed", error=str(e), current_job=None)
    finally:
        if sess:
            log(f"[{lane_id}] Stopping lane session {sess}...")
            stop_exact_session(sess)
        if lane_id == "l4":
            l4_done_event.set()


def run_dry_check(lanes: dict[str, LaneConfig]) -> int:
    clean_bank = ev22.build_fp32_clean_v22_bank()
    base_cfg_p = V3_PROBE / "configs/baseline1/experiment.json"
    assert base_cfg_p.is_file(), f"Missing {base_cfg_p}"
    assert ev22.V22_FP32_CLEAN_BANK.is_file(), f"Missing {ev22.V22_FP32_CLEAN_BANK}"
    total_jobs = 0
    gpt_cnt = 0
    ds_cnt = 0
    for lane_id, lane in lanes.items():
        for job in lane.jobs:
            total_jobs += 1
            if job["provider"] == "local_3425":
                gpt_cnt += 1
            else:
                ds_cnt += 1
            tid = job["task_id"]
            assert tid in cgb.TASK_REL_PATHS, f"Unknown task {tid}"
            ref_p = KB_ROOT / cgb.TASK_REL_PATHS[tid]
            assert ref_p.is_file(), f"Missing ref {ref_p}"
            assert job["provider"] in ("local_3425", "opencode_go"), f"Bad provider {job['provider']}"
            if job["exp_mode"] == "on":
                routed = ev22.prepare_v22_routed_run(
                    ev22.V22_FP32_CLEAN_BANK, tid, f"dry_{job['id']}",
                    hw_scope=lane.hw_scope, loto=True, top_k=3, advisory=True,
                )
                pb = json.loads(routed["playbook_json"])
                assert len(pb) >= 1
                print(f"[DRY-RUN] {lane_id:2s} | {job['id']:20s} | {tid:6s} | {job['model']:16s} | exp=on  | cards={routed['inject_ids']}")
            else:
                print(f"[DRY-RUN] {lane_id:2s} | {job['id']:20s} | {tid:6s} | {job['model']:16s} | exp=off | cards=[]")
    for tid in ("L1_P48", "L1_P51", "L2_P99"):
        ref_p = KB_ROOT / cgb.TASK_REL_PATHS[tid]
        stress_src = build_self_contained_hg32_stress_payload(ref_p, ref_p, tid)
        ast.parse(stress_src)
    print(f"[DRY-RUN] ALL CHECKS PASSED: {total_jobs} jobs ({gpt_cnt} GPT + {ds_cnt} DeepSeek) across {len(lanes)} lanes, clean_bank={len(clean_bank['cards'])} cards")
    return 0


def _parse_iso_epoch(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S %z").timestamp()
    except Exception:
        return None


def _filter_lanes_by_only_jobs(lanes_map: dict[str, LaneConfig], only_jobs: str) -> dict[str, LaneConfig]:
    raw = (only_jobs or "").strip()
    if not raw:
        return lanes_map
    wanted = [x.strip() for x in raw.split(",") if x.strip()]
    known = {j["id"] for lane in lanes_map.values() for j in lane.jobs}
    unknown = [x for x in wanted if x not in known]
    if unknown:
        raise ValueError(f"Unknown job id(s) in --only-jobs: {unknown}")
    wanted_set = set(wanted)
    out: dict[str, LaneConfig] = {}
    for k, lane in lanes_map.items():
        filtered = tuple(j for j in lane.jobs if j["id"] in wanted_set)
        out[k] = LaneConfig(
            lane_id=lane.lane_id,
            gpu=lane.gpu,
            hw_scope=lane.hw_scope,
            prefix=lane.prefix,
            max_rate_cu_hr=lane.max_rate_cu_hr,
            cfg_path=lane.cfg_path,
            jobs=filtered,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cu-spend", type=float, default=45.0)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--lanes", default="l4,t4")
    ap.add_argument("--only-jobs", default="", help="Comma-separated job IDs to run (preserving lane order)")
    ap.add_argument("--resume-manifest", action="store_true", help="Load existing manifest runs/audits/stress and overwrite only re-run job IDs")
    ap.add_argument("--zero-token-retries", type=int, default=2, help="Extra retries on rc!=0 zero-token Colab infra errors")
    ap.add_argument("--gpt-max-jobs-per-5h", type=int, default=2)
    ap.add_argument("--gpt-window-hours", type=float, default=5.15)
    ap.add_argument("--bal-start-cu", type=float, default=0.0)
    ap.add_argument("--reuse-l4-session", default="")
    ap.add_argument("--reuse-t4-session", default="")
    ap.add_argument("--attach-l4-job", default="")
    ap.add_argument("--attach-t4-job", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    lanes_map = _filter_lanes_by_only_jobs(build_lanes(), args.only_jobs)
    selected = [x.strip().lower() for x in args.lanes.split(",") if x.strip()]
    for name in selected:
        if name not in lanes_map:
            ap.error(f"Unknown lane {name!r}; expected one of {sorted(lanes_map.keys())}")
    active_lanes = {name: lanes_map[name] for name in selected if lanes_map[name].jobs}
    if args.dry_run:
        return run_dry_check(active_lanes)

    def _handle_signal(signum, frame):
        log(f"Received signal {signum}; initiating graceful shutdown...")
        _STOP_EVENT.set()
        terminate_active_procs()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    clean_bank = ev22.build_fp32_clean_v22_bank()
    init_u = usage_snapshot_locked()
    if init_u.get("returncode") != 0 or init_u.get("balance_cu") is None:
        log(f"ABORT: Colab usage check failed: {init_u.get('raw', '')[:300]}")
        return 2

    cur_bal = float(init_u["balance_cu"])
    bal_start = float(args.bal_start_cu) if args.bal_start_cu > 0 else cur_bal
    hard_floor = round(max(125.0, bal_start - float(args.max_cu_spend)), 2)
    hard_deadline = time.monotonic() + max(0.25, float(args.max_hours)) * 3600.0
    gpt_gov = GptQuotaGovernor(max_jobs=args.gpt_max_jobs_per_5h, window_hours=args.gpt_window_hours)

    # Preserve existing state/manifest entries when resuming manifest or hot-swapping sessions
    load_existing = bool(args.resume_manifest or args.reuse_l4_session or args.reuse_t4_session)
    prev_state: dict[str, Any] = {}
    if load_existing and STATE_PATH.is_file():
        try:
            prev_state = qlib.read_json(STATE_PATH)
        except Exception:
            prev_state = {}
    prev_manifest: dict[str, Any] = {}
    if load_existing and MANIFEST_PATH.is_file():
        try:
            prev_manifest = qlib.read_json(MANIFEST_PATH)
        except Exception:
            prev_manifest = {}

    l4_att_ts = _parse_iso_epoch(((prev_state.get("lanes") or {}).get("l4") or {}).get("current_job_started"))
    t4_att_ts = _parse_iso_epoch(((prev_state.get("lanes") or {}).get("t4") or {}).get("current_job_started"))

    log(
        f"Starting Wave 3 Colab Suite: lanes={list(active_lanes.keys())}, only_jobs={args.only_jobs or 'ALL'}, "
        f"resume_manifest={args.resume_manifest}, zero_tok_retries={args.zero_token_retries}, "
        f"bank={len(clean_bank['cards'])} cards, bal_start={bal_start:.2f} CU (cur={cur_bal:.2f}), "
        f"hard_floor={hard_floor:.2f} CU, max_hours={args.max_hours}, gpt_quota={args.gpt_max_jobs_per_5h}/{args.gpt_window_hours}h"
    )

    manifest: dict[str, Any] = {
        "campaign": "colab_v3_overnight_multimodel",
        "started_at": prev_manifest.get("started_at") or iso_now(),
        "lanes": list(active_lanes.keys()),
        "bal_start_cu": bal_start,
        "bal_cur_cu": cur_bal,
        "hard_floor_cu": hard_floor,
        "max_cu_spend": float(args.max_cu_spend),
        "max_hours": float(args.max_hours),
        "status": "running",
        "runs": dict(prev_manifest.get("runs") or {}),
        "audits": dict(prev_manifest.get("audits") or {}),
        "hg32_stress": dict(prev_manifest.get("hg32_stress") or {}),
        "stopped_cleanly": False,
    }
    state: dict[str, Any] = {
        "status": "running",
        "started_at": prev_state.get("started_at") or manifest["started_at"],
        "bal_start_cu": bal_start,
        "hard_floor_cu": hard_floor,
        "lanes": dict(prev_state.get("lanes") or {}),
    }
    persist_progress(manifest, state, gpt_gov)

    l4_done_event = threading.Event()
    if "l4" not in active_lanes:
        l4_done_event.set()

    try:
        with ThreadPoolExecutor(max_workers=max(1, len(active_lanes))) as pool:
            futs = []
            for name, lane_cfg in active_lanes.items():
                reuse_s = args.reuse_l4_session if name == "l4" else (args.reuse_t4_session if name == "t4" else "")
                attach_s = args.attach_l4_job if name == "l4" else (args.attach_t4_job if name == "t4" else "")
                att_ts = l4_att_ts if name == "l4" else (t4_att_ts if name == "t4" else None)
                stagger = 20.0 if (name == "t4" and "l4" in active_lanes and not attach_s and not reuse_s) else 0.0
                futs.append(
                    pool.submit(
                        run_lane_worker,
                        lane_cfg,
                        bal_start=bal_start,
                        hard_floor=hard_floor,
                        hard_deadline=hard_deadline,
                        manifest=manifest,
                        state=state,
                        gpt_gov=gpt_gov,
                        l4_done_event=l4_done_event,
                        zero_token_retries=args.zero_token_retries,
                        reuse_session=reuse_s,
                        attach_spec=attach_s,
                        attach_started_ts=att_ts,
                        stagger_s=stagger,
                    )
                )
            for fut in futs:
                fut.result()
        manifest["status"] = "interrupted" if _STOP_EVENT.is_set() else "completed"
        state["status"] = manifest["status"]
    except Exception as e:
        log(f"FATAL ORCHESTRATOR ERROR: {e}")
        manifest["status"] = "failed"
        manifest["error"] = str(e)
        state["status"] = "failed"
        state["error"] = str(e)
    finally:
        log("Top-level unconditional Colab cleanup starting...")
        terminate_active_procs()
        sweep_all_v3_sessions()
        end_u = usage_snapshot_locked()
        manifest["bal_end_cu"] = end_u.get("balance_cu")
        manifest["bal_cur_cu"] = end_u.get("balance_cu")
        if end_u.get("balance_cu") is not None:
            manifest["cu_spent_total"] = round(bal_start - float(end_u["balance_cu"]), 4)
        manifest["active_assignments_end"] = end_u.get("active_assignments")
        manifest["stopped_cleanly"] = (int(end_u.get("active_assignments") or 0) == 0)
        manifest["finished_at"] = iso_now()
        state["bal_end_cu"] = manifest["bal_end_cu"]
        state["cu_spent_total"] = manifest.get("cu_spent_total")
        state["active_assignments_end"] = manifest["active_assignments_end"]
        state["stopped_cleanly"] = manifest["stopped_cleanly"]
        state["finished_at"] = manifest["finished_at"]
        persist_progress(manifest, state, gpt_gov)
        log(
            f"Wave 3 Colab Suite FINISHED: status={manifest['status']} bal={manifest.get('bal_end_cu')} CU "
            f"spent={manifest.get('cu_spent_total')} active={manifest.get('active_assignments_end')} "
            f"stopped_cleanly={manifest['stopped_cleanly']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
