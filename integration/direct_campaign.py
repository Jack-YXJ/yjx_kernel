import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import re

from .common import (EPISODE_CHOICES, ROOT, bootstrap, confined, digest, model_route,
                     runtime_environment, write_json)


# Measured noise floor on this harness is 0.2-0.6% CV with up to 0.6% spread
# between candidate processes, so a bare >1.0 admits coin-flip wins.
MIN_SPEEDUP = float(os.environ.get("YJX_MIN_SPEEDUP", "1.02"))

# Transport-only failures are retried; budget/accounting verdicts never are.
TRANSPORT_ATTEMPTS = int(os.environ.get("YJX_TRANSPORT_ATTEMPTS", "3"))
TRANSPORT_BACKOFF = float(os.environ.get("YJX_TRANSPORT_BACKOFF", "15"))
TRANSPORT_ERRORS = frozenset({"TimeoutError", "URLError", "ConnectionResetError",
                              "RemoteDisconnected", "IncompleteRead", "upstream_read_deadline_exceeded",
                              "static_review_proxy_response_unavailable"})


def is_transport_failure(error):
    """Distinguish a lost response from a budget verdict the ledger will not forgive."""
    if error is None:
        return False
    text = str(error)
    if text in TRANSPORT_ERRORS or text.split(":")[0] in TRANSPORT_ERRORS:
        return True
    return text.startswith("static_review_proxy_response_unavailable")


def acceptance(measured, *, final):
    """Keep correctness and performance gates separate and explicit."""
    correct = bool(measured.get("all_pass") or measured.get("inner_pass"))
    speedup = (measured.get("speedup") or {}).get("eager")
    threshold = MIN_SPEEDUP
    performance_passed = type(speedup) in (int, float) and speedup >= threshold
    return {
        "correct": correct,
        "performance_passed": performance_passed,
        "accepted": correct and performance_passed,
        "final": final,
        "speedup_eager": speedup,
        "threshold_eager": threshold,
    }


def rejection_feedback(error):
    """Surface gate findings verbatim; the optimizer needs line numbers, not a slogan."""
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None
    detail = response.get("error") or {}
    findings = detail.get("findings") or []
    if not findings:
        return None
    lines = [f"line {item.get('line')}: {item.get('code')} -> {item.get('detail')}"
             for item in findings]
    return ("Static gate rejected the candidate. Fix exactly these findings and resubmit:\n"
            + "\n".join(lines))


# The raw NCU key-metrics dump is ~1.7k lines / 105 KB and is emitted in
# alphabetical order, so any prefix cut hides exactly the counters that matter
# (gpu__time_duration, the *_throughput percentages and every stall ratio live
# past the cut). Feed the optimizer a bounded, curated digest instead.
PROFILE_METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    "dram__bytes_write.sum",
    "dram__sectors_read.sum",
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sector_hit_rate.pct",
    "l1tex__m_xbar2l1tex_read_bytes.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__issue_active.avg.pct_of_peak_sustained_elapsed",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_warps",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_allocated",
    "launch__waves_per_multiprocessor",
)


def parse_key_metrics(text):
    """Parse `name: value` lines from the NCU key-metrics dump."""
    values = {}
    for line in text.splitlines():
        name, sep, raw = line.partition(":")
        if not sep:
            continue
        try:
            values[name.strip()] = float(raw.strip())
        except ValueError:
            continue
    return values


def profile_digest(profile, key_metrics_text, rule):
    """Compress a profile into the handful of numbers that explain a slow kernel."""
    lines = []
    kernels = (profile or {}).get("kernels") or []
    kernel = kernels[0] if kernels else {}
    if kernel:
        lines.append(f"kernel={kernel.get('name')} duration_us={kernel.get('duration_us')}")
        lines.append("compute_sol_pct=%s memory_sol_pct=%s dram_throughput_pct=%s occupancy_pct=%s "
                     "waves_per_sm=%s regs=%s smem_bytes=%s" % (
                         kernel.get("compute_sol_pct"), kernel.get("memory_sol_pct"),
                         kernel.get("dram_throughput_pct"), kernel.get("achieved_occupancy_pct"),
                         kernel.get("waves_per_sm"), kernel.get("registers_per_thread"),
                         kernel.get("shared_memory_bytes")))
        traffic = kernel.get("traffic") or {}
        if traffic:
            lines.append("traffic=" + json.dumps(traffic))
    values = parse_key_metrics(key_metrics_text or "")
    selected = {name: values[name] for name in PROFILE_METRICS if name in values}
    if selected:
        lines.append("counters=" + json.dumps(selected))
    # Bytes actually requested from DRAM versus the bytes the workload needs is
    # the single most actionable signal for a bandwidth-bound kernel: the gap is
    # sector/wavefront waste from misaligned or strided access.
    shape = rule.get("original_shape") or []
    if shape:
        payload = 1
        for dim in shape:
            payload *= int(dim)
        payload *= 4  # fixed FP32 contract
        read = selected.get("dram__bytes_read.sum")
        if read:
            lines.append("payload_bytes=%d dram_bytes_read=%d read_overhead_pct=%.2f"
                         % (payload, read, (read / payload - 1.0) * 100.0))
    stalls = {name: value for name, value in values.items()
              if name.startswith("smsp__average_warps_issue_stalled_")
              and name.endswith("_per_issue_active.ratio") and value > 0.0}
    if stalls:
        top = sorted(stalls.items(), key=lambda item: item[1], reverse=True)[:6]
        lines.append("top_stalls=" + json.dumps({name.replace('smsp__average_warps_issue_stalled_', '')
                                                 .replace('_per_issue_active.ratio', ''): value
                                                 for name, value in top}))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--condition", choices=("C0", "C1", "C2", "C3"), default="C0")
    parser.add_argument("--order", default="direct-pilot")
    parser.add_argument("--episodes", type=int, choices=EPISODE_CHOICES, default=3)
    parser.add_argument("--store-dir", type=Path)
    parser.add_argument("--freeze-store", action="store_true")
    parser.add_argument("--paired-c2-receipt", type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--token-budget-exp", default="auto")
    parser.add_argument("--experience-mode", choices=("fixed", "elastic"), default="fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-seed", type=int, default=None)
    args = parser.parse_args()
    final_seed = args.seed + 1000 if args.final_seed is None else args.final_seed
    if final_seed == args.seed:
        raise ValueError("final-seed must differ from search seed")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", args.run_id):
        raise ValueError("Invalid run identifier")
    route = model_route()
    credentials = {name: os.environ.pop(name, None) for name in ("YJX_BRIDGE_KEY", "YJX_DEEPSEEK_API_KEY")}
    key = credentials.get(route["credential_env"])
    if not key:
        raise RuntimeError(route["credential_env"] + " missing")
    token_limit = int(os.environ.get("YJX_TOKEN_LIMIT", "512000"))
    if token_limit < 100000:
        raise ValueError("YJX_TOKEN_LIMIT must be at least 100000")
    light = bootstrap()
    from .run_task import get_problem, task_configuration
    from harness.contract import canonical_hash, load_contract
    from harness.task_registry import build_contract, get_task_definition
    from harness.sandbox import gpu_binding
    from .budget_proxy import BudgetProxy, Ledger, AccountingError, unresolved_exhausted
    from .static_review import bind_reviewer, StaticGateRejected
    from .executor import executor_class
    from .experience import prepare_task_experience, extract_and_store_experience
    problem = get_problem(args.task)
    identity = digest(json.dumps([args.run_id, args.task, args.condition, args.order]).encode())[:24]
    root = confined(ROOT / "runs/integration" / identity)
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(runtime_environment(root))
    os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / ".cache/tiktoken")
    contract = build_contract(args.task, "final")
    contract_path = root / "contract.json"
    write_json(contract_path, contract)
    load_contract(contract_path)
    inner_contract = build_contract(args.task, "inner")
    inner_contract_path = root / "contract.inner.json"
    write_json(inner_contract_path, inner_contract)
    load_contract(inner_contract_path)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    metadata = {"git_commit": revision, "model": route["model"],
                "model_parameters": {"reasoning_effort": "high", "service_tier": "default"},
                "task_id": args.task, "run_id": args.run_id, "condition": args.condition, "order": args.order,
                "search_seed": args.seed, "final_seed": final_seed,
                "engine": "direct-measure-revise-v1",
                "budget_stratum": f"direct-episodes-{args.episodes}_tokens-{token_limit}"}
    config = task_configuration(args.task, metadata, episodes=args.episodes, contract_path=contract_path)
    config["seed"] = args.seed
    write_json(root / "manifest.json", {"metadata": metadata, "configuration": config,
               "command": [sys.executable, "-B", "-m", "integration.direct_campaign", *sys.argv[1:]],
               "source_sha256": {path.name: digest(path.read_bytes()) for path in Path(__file__).parent.glob("*.py")}})
    line = subprocess.check_output(["nvidia-smi", "-i", str(args.device),
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version", "--format=csv,noheader"], text=True)
    xml = subprocess.check_output(["nvidia-smi", "-i", str(args.device), "-q", "-x"], text=True)
    gpu = gpu_binding(line, args.device, xml)
    write_json(root / "gpu.json", gpu)
    injection = prepare_task_experience(condition=args.condition, task_id=args.task, order=args.order,
        store_dir=args.store_dir, task_root=root, freeze_store=args.freeze_store, top_k=args.top_k,
        token_budget_exp=args.token_budget_exp, paired_c2_receipt=args.paired_c2_receipt, experience_mode=args.experience_mode)
    rule = contract["input_rule"]
    instructions = (
        "Write a self-contained Triton GPU kernel module defining ModelNew, matching the reference forward exactly. "
        "Return ONLY Python source (no explanation, no markdown). Target NVIDIA A30 sm_80; torch2.9.1/Triton3.5.1. "
        "Do not retain reference Model or get_inputs. torch imports, nn.Module and torch.empty allocations allowed; "
        "no torch computational fallback, output cache, input mutation, reduced precision, test recognition or extra streams. "
        "Use explicit row and column masks. Use Triton for all computation. Fixed FP32 atol=rtol=1e-4. "
        "On sm_80, never combine cache_modifier ('.cg'/'.ca'/'.cs') with eviction_policy "
        "('evict_first'/'evict_last') in tl.load/tl.store: ptxas rejects the pair. Pick one. "
        "You cannot execute tools; measurements below are from the trusted GPU evaluator. "
        + "Workload=" + json.dumps({key: value for key, value in rule.items() if key != "references"})
    )
    memory = injection.text if injection is not None else ""
    context = "Reference:\n" + problem["source"] + "\nCross-task memory:\n" + memory
    ledger = Ledger(root / "budget.json", token_limit, cost_basis=route["cost_basis"])
    attempts, best = [], None
    profiled_shas = set()
    started = time.monotonic()
    result = {"task_id": args.task, "status": "running", "run_directory": str(root),
              "engine": metadata["engine"], "promotions": 0, "episode_limit": args.episodes}
    write_json(root / "result.json", result)
    with BudgetProxy(ledger, key, upstream=route["upstream"], model=route["model"], provider=route["provider"]) as proxy:
        proxy.injection = injection
        executor = executor_class(light, review_source=bind_reviewer(proxy, root, config))(problem, config, root, gpu)
        feedback = "Generate the initial implementation."
        for episode in range(args.episodes):
            request = {"model": route["model"], "reasoning_effort": "high", "stream": False,
                       "messages": [{"role": "system", "content": instructions},
                                    {"role": "user", "content": context + "\n" + feedback}]}
            # A dropped upstream response is a transport event, not a verdict on
            # the episode. Retry the same turn while the ledger still admits it;
            # only a budget or accounting stop ends the campaign.
            response, transport_error = None, None
            for attempt in range(TRANSPORT_ATTEMPTS):
                try:
                    response = proxy.call_model(request)
                    break
                except AccountingError as error:
                    if not is_transport_failure(error) or attempt == TRANSPORT_ATTEMPTS - 1:
                        transport_error = error
                        break
                    time.sleep(TRANSPORT_BACKOFF * (attempt + 1))
            if response is None:
                if is_transport_failure(transport_error):
                    record = {"episode": episode + 1, "failure": "transport_unavailable",
                              "diagnostic": str(transport_error)[:500]}
                    attempts.append(record)
                    write_json(root / f"episode-{episode + 1}.json", record)
                    continue
                result.update(status="budget_or_transport_stopped",
                              error_type=type(transport_error).__name__,
                              error=str(transport_error)[:300])
                break
            content = response["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                # An empty body means the provider spent the whole completion
                # budget before emitting source. That is a retryable episode
                # failure, not a crash: burning the run on one truncated turn
                # wastes the remaining episodes.
                record = {"episode": episode + 1, "failure": "empty_source",
                          "diagnostic": "model returned no source; completion budget likely exhausted",
                          "usage": response.get("usage")}
                attempts.append(record)
                write_json(root / f"episode-{episode + 1}.json", record)
                feedback = ("Your previous reply contained no code. Reply with ONLY the Python module. "
                            "Do not include reasoning, prose, or markdown fences.")
                continue
            source = content.strip()
            if source.startswith("```") and source.endswith("```"):
                source = source.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            source_path = root / f"candidate-{episode + 1}.py"
            source_path.write_text(source + "\n", encoding="utf-8")
            record = {"episode": episode + 1, "source": str(source_path), "sha256": digest(source_path.read_bytes())}
            try:
                measured, directory = executor.invoke(source_path.read_bytes(), config_path=inner_contract_path)
                record.update(evaluation=measured, evidence=str(directory))
                gate = acceptance(measured, final=False)
                record["acceptance"] = gate
                search_ok = gate["accepted"]
                correct = gate["correct"]
                if correct and (best is None or measured["latency_us_geomean"] < best["evaluation"]["latency_us_geomean"]):
                    best = record
                    result["promotions"] += 1
                # Search must not be a random walk. Episodes are stateless model
                # calls, so without an explicit best-so-far anchor a candidate
                # that reaches 1.10 gets abandoned as soon as the next sample
                # regresses. Keep the incumbent and the attempt next to it.
                feedback = "Previous source:\n" + source + "\nMeasurement:\n" + json.dumps(measured)
                if best is not None and best["sha256"] != record["sha256"]:
                    incumbent = Path(best["source"]).read_text(encoding="utf-8")
                    best_speedup = (best["evaluation"].get("speedup") or {}).get("eager")
                    best_latency = best["evaluation"].get("latency_us_geomean")
                    feedback += (f"\n\nBEST SO FAR (speedup {best_speedup}, latency_us {best_latency}). "
                                 "Improve on this, do not regress below it:\n" + incumbent)
                if not search_ok:
                    ev_root = directory / "harness.evidence"
                    stderr_snippets = []
                    for wname in ("candidate_0", "candidate_1", "compile", "eager"):
                        sp = ev_root / wname / "stderr.log"
                        if sp.is_file():
                            txt = sp.read_text(encoding="utf-8", errors="replace").strip()
                            if txt:
                                stderr_snippets.append(f"[{wname}/stderr.log]\n{txt[-1500:]}")
                    if stderr_snippets:
                        feedback += "\nWorker stderr:\n" + "\n".join(stderr_snippets)[:2500]
                # Profiling used to fire only after the speedup gate passed. That
                # deadlocks the search: a candidate that is correct but slow has
                # no way to learn why it is slow, which is exactly the case that
                # needs hardware evidence. Profile every new incumbent, not just
                # the first correct candidate: a one-shot profile is stale by the
                # time the search changes strategy, so later episodes would be
                # reasoning about hardware counters from a different kernel.
                if correct and best is not None and best["sha256"] == record["sha256"] \
                        and record["sha256"] not in profiled_shas:
                    profiled_shas.add(record["sha256"])
                    try:
                        profile, profile_directory = executor.invoke(source_path.read_bytes(), operation="profile")
                        record["profile"] = {"evidence": str(profile_directory), "result": profile,
                                             "shape_scope": "original_reference_not_adapted"}
                        key_metrics = profile_directory / "worker/report/analysis/metrics_key_run.txt"
                        key_metrics_text = key_metrics.read_text(encoding="utf-8") if key_metrics.is_file() else ""
                        digest_text = profile_digest(profile, key_metrics_text, rule)
                        record["profile"]["digest"] = digest_text
                        feedback += "\nHardware profile (original reference shape):\n" + digest_text
                    except Exception as error:
                        record["profile"] = {"error_type": type(error).__name__, "diagnostic": str(error)[:1500]}
                        feedback += "\nHardware profiling unavailable: " + type(error).__name__
            except StaticGateRejected as error:
                record.update(failure=error.code)
                from harness.static_check import scan
                record["findings"] = scan(source)
                feedback = "Previous source:\n" + source + "\nStatic rejection: " + json.dumps(record["findings"])
            except Exception as error:
                record.update(failure=type(error).__name__, diagnostic=str(error)[:2500])
                precise = rejection_feedback(error)
                feedback = "Previous source:\n" + source + "\nExecution rejection:\n" + str(error)[:2500]
                if precise:
                    feedback += "\n" + precise
            attempts.append(record)
            write_json(root / f"episode-{episode + 1}.json", record)
            state = ledger.read()
            if state["unknown"] or state["overshoot"] or unresolved_exhausted(state):
                result["status"] = "usage_unresolved"
                break
        else:
            result["status"] = "completed"
        if best is not None:
            result["search_selected"] = best
            best_bytes = Path(best["source"]).read_bytes()
            if best["sha256"] not in profiled_shas:
                profiled_shas.add(best["sha256"])
                try:
                    profile, profile_directory = executor.invoke(best_bytes, operation="profile")
                    result["selected_profile"] = {"evidence": str(profile_directory), "result": profile,
                                                  "candidate_sha256": best["sha256"]}
                    key_metrics = profile_directory / "worker/report/analysis/metrics_key_run.txt"
                    key_metrics_text = key_metrics.read_text(encoding="utf-8") if key_metrics.is_file() else ""
                    result["selected_profile"]["digest"] = profile_digest(profile, key_metrics_text, rule)
                except Exception as error:
                    result["selected_profile"] = {"error_type": type(error).__name__, "diagnostic": str(error)[:1500]}
            try:
                final_measured, final_dir = executor.invoke(best_bytes, seed=final_seed, config_path=contract_path)
                result["final_evaluation"] = {"seed": final_seed, "candidate_sha256": best["sha256"],
                                              "evaluation": final_measured, "evidence": str(final_dir)}
                final_gate = acceptance(final_measured, final=True)
                result["final_acceptance"] = final_gate
                if final_gate["accepted"]:
                    result["final_passed"] = True
                    result["selected"] = {**best, "evaluation": final_measured,
                                          "evidence": str(final_dir), "final_seed": final_seed}
                else:
                    result["final_passed"] = False
            except Exception as error:
                result["final_passed"] = False
                result["final_evaluation"] = {"seed": final_seed, "candidate_sha256": best["sha256"],
                                              "error_type": type(error).__name__, "diagnostic": str(error)[:2500]}
        else:
            result["final_passed"] = False
        result.setdefault("final_acceptance", {
            "correct": False, "performance_passed": False, "accepted": False,
            "final": True, "speedup_eager": None, "threshold_eager": MIN_SPEEDUP,
            "reason": "no_final_evaluation",
        })
        if result["final_passed"] is not result["final_acceptance"]["accepted"]:
            raise RuntimeError("final_passed disagrees with final_acceptance")
        result.update(attempts=attempts, episodes=len(attempts), budget=ledger.read(), wall_seconds=time.monotonic() - started,
                      review_status="pending_independent_verification")
        write_json(root / "result.json", result)
        if args.store_dir:
            extract_and_store_experience(task_id=args.task, family=get_task_definition(args.task)["family"],
                task_root=root, store_dir=args.store_dir, condition=args.condition, freeze_store=args.freeze_store,
                injection=injection)
    print(json.dumps({"status": result["status"], "run_directory": str(root), "promotions": result["promotions"]}))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
