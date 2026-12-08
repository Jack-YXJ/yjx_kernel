import ast
import hashlib
import json
from pathlib import Path
import re

from memory import (FixedLengthProtocol, FrozenError, Injection, MemoryStore, Snapshot,
                    TokenCounter, TokenizerBinding, make_record, prepare_pool, retrieve)
from memory.schema import canonical
from .common import digest, read_json, write_json


TOKENIZER_ID = "registered-o200k_base-v1"
DEFAULT_MAX_FIELD_CHARS = 3600
PADDING_RESERVE_TOKENS = 96
INFRA_FAILURE_TYPES = {"TimeoutError", "AccountingError", "RuntimeError"}
FAMILY_COMPLEXITY_TIER = {
    "Elementwise": "L1_simple",
    "Reduction": "L1_single_stage",
    "Norm": "L1_multi_kernel",
    "Norm_Softmax": "L1_multi_kernel",
    "Scan": "L1_multi_kernel",
}
COMPLEXITY_BUDGET_PRESETS = {
    "L1_simple": 3072,
    "L1_single_stage": 3072,
    "L1_multi_kernel": 4096,
    "L2_fused": 6144,
}


def resolve_experience_budget(task_id, token_budget_exp="auto", *, top_k=3, family=None):
    """Map task complexity and top_k to an experience token budget without peeking at card text."""
    if isinstance(token_budget_exp, int):
        return token_budget_exp, "explicit"
    if isinstance(token_budget_exp, str) and token_budget_exp.strip().isdigit():
        return int(token_budget_exp.strip()), "explicit"
    if token_budget_exp not in (None, "auto", "adaptive"):
        raise ValueError(f"Invalid token_budget_exp: {token_budget_exp!r}")
    if str(task_id).startswith("L2_"):
        tier = "L2_fused"
    else:
        if family is None:
            from harness.task_registry import get_task_definition
            family = get_task_definition(task_id)["family"]
        tier = FAMILY_COMPLEXITY_TIER.get(family, "L1_multi_kernel")
    base = COMPLEXITY_BUDGET_PRESETS[tier]
    if top_k <= 3:
        return base, tier
    scaled = min(8192, ((base * top_k + 2) // 3 + 511) // 512 * 512)
    return scaled, tier


def get_token_counter():
    import tiktoken
    encoding = tiktoken.get_encoding("o200k_base")
    return TokenCounter(TOKENIZER_ID, lambda text: len(encoding.encode(text))), TokenizerBinding(
        kind="registered", tokenizer_revision="o200k_base",
        tokenizer_source="tiktoken-o200k_base-local-only-provider-unverified")


def load_store(store_dir, *, success_only=False, freeze=False):
    store_dir = Path(store_dir).resolve()
    state_path = store_dir / "state.json"
    if not state_path.exists():
        store = MemoryStore(success_only=success_only)
        return store, store.freeze() if freeze else store.snapshot()
    state = read_json(state_path)
    if type(state["frozen"]) is not bool or state["success_only"] != success_only:
        raise ValueError("Store condition/frozen state mismatch")
    snapshot_path = (store_dir / state["active_snapshot_path"]).resolve()
    if not snapshot_path.is_relative_to(store_dir / "snapshots"):
        raise ValueError("Snapshot path escapes store")
    snapshot = Snapshot.load(snapshot_path)
    if snapshot.snapshot_id != state["active_snapshot_id"]:
        raise ValueError("Store snapshot identity mismatch")
    if state["frozen"] or freeze:
        return MemoryStore.from_snapshot(snapshot), snapshot
    store = MemoryStore(success_only=success_only)
    remaining = snapshot.records()
    added = set()
    while remaining:
        for index, row in enumerate(remaining):
            parents = {(parent["record_id"], parent["version"]) for parent in row["lineage"] or []}
            if row["version"] > 1:
                parents.add((row["record_id"], row["version"] - 1))
            if parents <= added:
                store.add(row)
                added.add((row["record_id"], row["version"]))
                remaining.pop(index)
                break
        else:
            raise ValueError("Unresolved store lineage")
    return store, snapshot


def save_store(store, store_dir):
    store_dir = Path(store_dir)
    snapshot = store.snapshot()
    relative = "snapshots/" + snapshot.snapshot_id.removeprefix("sha256:") + ".json"
    path = store_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save(path)
    previous = store_dir / "state.json"
    if previous.exists() and read_json(previous)["frozen"] and not store.frozen:
        raise FrozenError("Cannot unfreeze persisted store")
    write_json(previous, {"active_snapshot_path": relative, "active_snapshot_id": snapshot.snapshot_id,
                          "frozen": store.frozen, "success_only": snapshot.to_dict()["success_only"]})
    return path


def prepare_task_experience(*, condition, task_id, order, store_dir, task_root,
                            top_k=3, token_budget_exp="auto", freeze_store=False,
                            paired_c2_receipt=None, experience_mode="fixed"):
    task_root = Path(task_root)
    if experience_mode not in ("fixed", "elastic"):
        raise ValueError("experience_mode must be 'fixed' or 'elastic'")
    if experience_mode == "elastic" and condition == "C3":
        raise ValueError("C3 paired control requires equal-length experience_mode='fixed'")
    resolved_budget, complexity_tier = resolve_experience_budget(task_id, token_budget_exp, top_k=top_k)
    if top_k < 1 or resolved_budget < 256:
        raise ValueError("Invalid retrieval capacity")
    if condition == "C0":
        write_json(task_root / "retrieval_audit.json", {"condition": "C0", "token_count": 0,
                   "prepared_records": [], "actual_injected": False})
        return None
    if store_dir is None:
        raise ValueError("Experience condition requires explicit store directory")
    reference = None
    if condition == "C3":
        if paired_c2_receipt is None:
            raise ValueError("C3 requires the paired pre-task C2 receipt")
        paired = read_json(Path(paired_c2_receipt))
        if paired["task_id"] != task_id or paired["order"] != order:
            raise ValueError("C2/C3 task/order mismatch")
        snapshot = Snapshot.load(Path(paired["snapshot_path"]))
        if snapshot.snapshot_id != paired["snapshot_id"]:
            raise ValueError("Paired snapshot identity changed")
        reference = Injection(canonical(paired["injection_audit"]), str(paired_c2_receipt))
    else:
        store, snapshot = load_store(store_dir, success_only=condition == "C1", freeze=freeze_store)
        save_store(store, store_dir)
    from harness.task_registry import get_task_definition
    pool = prepare_pool(snapshot, current_task_id=task_id, family=get_task_definition(task_id)["family"])
    counter, binding = get_token_counter()
    reserve = min(PADDING_RESERVE_TOKENS, max(32, resolved_budget // 16))
    content_budget = max(1, resolved_budget - reserve)
    protocol = FixedLengthProtocol(target_tokens=resolved_budget,
                                   content_token_budget=content_budget,
                                   max_field_chars=DEFAULT_MAX_FIELD_CHARS)
    seed = int.from_bytes(hashlib.sha256(f"{order}:{task_id}:C3".encode()).digest()[:8], "big")
    injection = retrieve(pool, condition, token_budget=resolved_budget,
                         audit_path=task_root / "retrieval.jsonl", counter=counter, max_cards=top_k,
                         seed=seed if condition == "C3" else None, reference=reference,
                         mode="fixed", protocol=protocol, tokenizer_binding=binding)
    text = injection.require_registered_ready(TOKENIZER_ID)
    if experience_mode == "elastic" and text:
        audit_data = injection.audit
        elastic_text = audit_data.get("candidate_text") or ""
        elastic_tokens = counter.count(elastic_text)
        audit_data.update({
            "experience_mode": "elastic",
            "elastic_ceiling_tokens": resolved_budget,
            "complexity_tier": complexity_tier,
            "token_count": elastic_tokens,
            "injection_text": elastic_text,
            "injection_sha256": digest(elastic_text),
            "padding": {**(audit_data.get("padding") or {}), "text": "", "repeats": 0,
                        "token_delta": 0, "fraction_of_target": 0.0},
        })
        injection = Injection(canonical(audit_data), str((task_root / "retrieval.jsonl").resolve()))
        text = injection.require_ready()
    snapshot_path = task_root / "pre-task-snapshot.json"
    snapshot.save(snapshot_path)
    (task_root / "experience_injected.md").write_text(text, encoding="utf-8")
    audit_payload = {**injection.audit, "complexity_tier": complexity_tier,
                     "resolved_token_budget_exp": resolved_budget, "experience_mode": experience_mode}
    write_json(task_root / "retrieval_audit.json", audit_payload)
    write_json(task_root / "paired-receipt.json", {"task_id": task_id, "order": order,
               "snapshot_path": str(snapshot_path.resolve()), "snapshot_id": snapshot.snapshot_id,
               "injection_audit": injection.audit})
    return injection


def _compact_kernel_snippet(source_text, max_chars=3600):
    if not source_text:
        return None
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        lines = [line for line in source_text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        cleaned = "\n".join(lines)
        return cleaned if len(cleaned) <= max_chars else cleaned[:max_chars]
    lines = source_text.splitlines()
    blocks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any("triton.jit" in d or "triton.autotune" in d for d in decs):
                start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
                end = node.end_lineno
                fn_lines = [ln for ln in lines[start:end] if ln.strip() and not ln.lstrip().startswith("#")]
                blocks.append("\n".join(fn_lines))
    if not blocks:
        return None
    selected_blocks = []
    total = 0
    single_cap = max(max_chars, 4800)
    for idx, block in enumerate(blocks):
        sep = 2 if selected_blocks else 0
        if idx == 0 and len(block) <= single_cap:
            selected_blocks.append(block)
            total = len(block)
        elif total + sep + len(block) <= max_chars:
            selected_blocks.append(block)
            total += sep + len(block)
        else:
            break
    if not selected_blocks:
        return None
    return "\n\n".join(selected_blocks)


def _summarize_triton_kernel(source_text, *, speed_eager=None, speed_compile=None):
    if not source_text:
        return "No kernel source captured."
    features = []
    kernel_names = re.findall(r"@triton\.jit\s+(?:def\s+)?([A-Za-z_][A-Za-z0-9_]*)", source_text)
    try:
        tree = ast.parse(source_text)
        jit_defs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if "triton.jit" in ast.unparse(dec):
                        constexprs = [arg.arg for arg in node.args.args if arg.annotation and "constexpr" in ast.unparse(arg.annotation)]
                        jit_defs.append(f"{node.name}({','.join(constexprs)})" if constexprs else node.name)
        if jit_defs:
            kernel_names = jit_defs
    except SyntaxError:
        features.append("syntax_error_in_source")
    if kernel_names:
        features.append("kernels=" + ", ".join(kernel_names[:3]))
    if "@triton.autotune" in source_text:
        features.append("autotune")
    if "tl.load(" in source_text and "mask=" in source_text:
        features.append("masked_load(" + ("explicit_other" if "other=" in source_text else "default_other") + ")")
    if "tl.store(" in source_text and "mask=" in source_text:
        features.append("masked_store")
    if "tl.float32" in source_text:
        features.append("fp32_accum")
    ops = [op for op in ("tl.sum", "tl.max", "tl.min", "tl.argmax", "tl.argmin", "tl.exp", "tl.log", "tl.sqrt", "tl.rsqrt", "tl.tanh", "tl.dot", "tl.atomic_add") if op in source_text]
    if ops:
        features.append("ops=" + "/".join(ops[:5]))
    warps = re.findall(r"num_warps\s*=\s*(\d+)", source_text)
    if warps:
        features.append("num_warps=" + "/".join(sorted(set(warps))[:3]))
    perf_note = []
    if speed_eager is not None:
        perf_note.append(f"eager={speed_eager:.3f}x")
    if speed_compile is not None:
        perf_note.append(f"compile={speed_compile:.3f}x")
    prefix = f"Measured ({', '.join(perf_note)}): " if perf_note else "Kernel structure: "
    return prefix + ("; ".join(features) if features else "custom Triton implementation")


def _extract_profiling(task_root, sources, *, target_candidate_sha256=None):
    profiles_dir = task_root / "execution/profiles"
    if not profiles_dir.is_dir():
        return None
    for prof_dir in sorted(profiles_dir.iterdir()):
        result_path = prof_dir / "profile-result.json"
        if not result_path.is_file():
            continue
        pdata = read_json(result_path)
        if target_candidate_sha256 is not None and pdata.get("candidate_sha256") != target_candidate_sha256:
            continue
        kernels = pdata.get("kernels") or []
        if not kernels:
            continue
        kinfo = kernels[0]
        metrics = kinfo.get("metrics") or {}
        traffic = kinfo.get("traffic") or {}
        picked = {}
        for top_key in ("duration_us", "compute_sol_pct", "memory_sol_pct", "dram_throughput_pct",
                        "achieved_occupancy_pct", "registers_per_thread", "shared_memory_bytes", "waves_per_sm"):
            if isinstance(kinfo.get(top_key), (int, float)):
                picked[top_key] = round(float(kinfo[top_key]), 3)
        if isinstance(traffic.get("achieved_dram_gbps"), (int, float)):
            picked["achieved_dram_gbps"] = round(float(traffic["achieved_dram_gbps"]), 3)
        for key, item in metrics.items():
            if isinstance(item, dict) and isinstance(item.get("value"), (int, float)):
                short = key.split("__")[-1]
                if any(tok in key for tok in ("dram", "sm__throughput", "occupancy", "spilling", "shared", "registers", "l1", "l2")):
                    picked.setdefault(short, round(float(item["value"]), 3))
        dram = kinfo.get("dram_throughput_pct")
        if not isinstance(dram, (int, float)):
            dram = kinfo.get("memory_sol_pct")
        if not isinstance(dram, (int, float)):
            dram = next((float(v["value"]) for k, v in metrics.items() if "dram" in k and "pct_of_peak" in k and isinstance(v, dict) and isinstance(v.get("value"), (int, float))), None)
        sm = kinfo.get("compute_sol_pct")
        if not isinstance(sm, (int, float)):
            sm = next((float(v["value"]) for k, v in metrics.items() if "sm__throughput" in k and "pct_of_peak" in k and isinstance(v, dict) and isinstance(v.get("value"), (int, float))), None)
        spill = next((float(v["value"]) for k, v in metrics.items() if "local_spilling_requests" in k and "pct" not in k and isinstance(v, dict) and isinstance(v.get("value"), (int, float))), None)
        if spill is not None and spill > 0:
            label = "register_spilling_bound"
        elif dram is not None and (sm is None or dram >= max(50.0, sm)):
            label = "memory_bound"
        elif sm is not None and sm >= 50.0:
            label = "compute_bound"
        elif dram is not None or sm is not None:
            label = "latency_or_occupancy_bound"
        else:
            label = None
        summary_parts = [f"kernel={kinfo.get('name', 'unknown')}"]
        if dram is not None:
            summary_parts.append(f"dram_peak={float(dram):.1f}%")
        if sm is not None:
            summary_parts.append(f"sm_peak={float(sm):.1f}%")
        if isinstance(kinfo.get("achieved_occupancy_pct"), (int, float)):
            summary_parts.append(f"occ={float(kinfo['achieved_occupancy_pct']):.1f}%")
        if spill:
            summary_parts.append(f"local_spill={spill:.0f}")
        ev_hash = digest(result_path.read_bytes())
        return {
            "label": label,
            "summary": "NCU profile (" + ", ".join(summary_parts) + ")",
            "metrics": dict(list(picked.items())[:12]),
            "evidence": {
                "evidence_id": "profile",
                "source_task_ids": sources,
                "kind": "profiling",
                "uri": str(result_path.resolve()),
                "sha256": ev_hash,
                "summary": f"NCU profile for {kinfo.get('name', 'kernel')}",
            },
        }
    return None


def _read_hardware_and_contract(task_root, harness_data=None, evidence_path=None):
    hw = {"vendor": None, "model": None, "architecture": None, "software": None}
    gpu_path = task_root / "gpu.json"
    name = None
    if gpu_path.is_file():
        gpu = read_json(gpu_path)
        name = gpu.get("name")
        hw["vendor"] = "NVIDIA"
    if harness_data and isinstance((harness_data.get("workers") or {}).get("eager"), dict):
        ew = harness_data["workers"]["eager"]
        name = name or ew.get("gpu")
        hw["software"] = {k: str(ew[k]) for k in ("python", "torch", "cuda") if ew.get(k) is not None} or None
    if isinstance(name, str) and name.strip():
        hw["model"] = name
        if "A30" in name:
            hw["architecture"] = "sm_80"
    contract = {}
    if evidence_path is not None and (evidence_path.parent / "harness.evidence" / "contract.json").is_file():
        contract = read_json(evidence_path.parent / "harness.evidence" / "contract.json")
    elif harness_data and harness_data.get("eval_tier") == "inner" and (task_root / "contract.inner.json").is_file():
        contract = read_json(task_root / "contract.inner.json")
    elif (task_root / "contract.json").is_file():
        contract = read_json(task_root / "contract.json")
    rule = contract.get("input_rule") or {}
    shape_scope = {
        "description": rule.get("legality"),
        "observed_shapes": {"main": rule.get("original_shape"), "boundary": rule.get("boundary_shapes")} if rule else None,
        "dtypes": [rule["dtype"]] if rule.get("dtype") else None,
    }
    fresh_procs = contract.get("fresh_candidate_processes")
    cond = {
        "warmup": contract.get("warmup"),
        "repetitions": contract.get("measure"),
        "statistic": contract.get("statistic"),
        "timing_method": contract.get("timing"),
        "synchronized": True if contract.get("timing") else None,
        "l2_cache_policy": f"flush_{contract['l2_flush_bytes']}_bytes" if contract.get("l2_flush_bytes") else None,
        "fresh_process": (fresh_procs >= 2) if isinstance(fresh_procs, int) else None,
    }
    return hw, shape_scope, cond, contract


def _collect_observations(task_root):
    observations = []
    evals_dir = task_root / "execution/evaluations"
    if evals_dir.is_dir():
        for directory in sorted(evals_dir.glob("*")):
            if not directory.is_dir():
                continue
            hpath = directory / "harness.json"
            if hpath.is_file():
                data = read_json(hpath)
                if data.get("kind") != "candidate":
                    continue
                speed = (data.get("speedup") or {}).get("eager")
                final_passed = all(data.get(key) is True for key in ("correct", "all_pass", "eligible_for_success", "fresh_process_verified"))
                inner_passed = data.get("correct") is True and data.get("all_pass") is True and data.get("eval_tier") == "inner"
                if final_passed and speed is not None and speed > 1.0:
                    observations.append(("success", 0, hpath, data))
                elif (final_passed or inner_passed) and speed is not None and speed <= 1.0:
                    observations.append(("perf_pitfall", 2, hpath, data))
                elif not inner_passed:
                    observations.append(("hard_failure", 1, hpath, data))
                continue
            sg_path = directory / "static-gate.json"
            if sg_path.is_file():
                sg = read_json(sg_path)
                if sg.get("decision") == "reject":
                    observations.append(("hard_failure", 0, sg_path, sg))
                    continue
            st_path = directory / "status.json"
            if st_path.is_file():
                st = read_json(st_path)
                if st.get("status") == "failed":
                    observations.append(("hard_failure", 1, st_path, st))
    for ep_path in sorted(task_root.glob("episode-*.json")):
        ep = read_json(ep_path)
        fail_type = ep.get("failure")
        if fail_type and fail_type not in INFRA_FAILURE_TYPES:
            observations.append(("hard_failure", 0, ep_path, ep))
    return observations


def extract_and_store_experience(*, task_id, family, task_root, store_dir, condition,
                                 freeze_store=False, injection=None):
    if freeze_store or condition in ("C0", "C3"):
        return []
    task_root = Path(task_root)
    store, snapshot = load_store(store_dir, success_only=condition == "C1")
    if store.frozen:
        raise FrozenError("Cannot extract into held-out store")
    parents = injection.audit["prepared_records"] if injection else []
    lineage = [{"record_id": parent["record_id"], "version": parent["version"]} for parent in parents]
    sources = sorted({task_id} | {source for parent in parents for source in parent["source_task_ids"]})
    observations = _collect_observations(task_root)
    selected = []
    preferred_success = None
    result_file = task_root / "result.json"
    if result_file.is_file():
        res_data = read_json(result_file)
        sel_ev = ((res_data.get("selected") or {}).get("evaluation") or {}).get("harness_evidence")
        if isinstance(sel_ev, str):
            sel_path = Path(sel_ev)
            if sel_path.is_file():
                sel_raw = read_json(sel_path)
                sel_sp = (sel_raw.get("speedup") or {}).get("eager")
                if all(sel_raw.get(k) is True for k in ("correct", "all_pass", "eligible_for_success", "fresh_process_verified")) and sel_sp is not None and sel_sp > 1.0:
                    preferred_success = ("success", 0, sel_path, sel_raw)
    successes = [entry for entry in observations if entry[0] == "success"]
    if preferred_success is not None:
        selected.append(preferred_success)
    elif successes:
        selected.append(max(successes, key=lambda entry: entry[3]["speedup"]["eager"]))
    if condition == "C2":
        hard_failures = sorted((entry for entry in observations if entry[0] == "hard_failure"), key=lambda e: e[1])
        perf_pitfalls = sorted((entry for entry in observations if entry[0] == "perf_pitfall"),
                               key=lambda e: (e[3].get("speedup") or {}).get("eager") or 1.0)
        if hard_failures:
            selected.append(hard_failures[0])
        elif perf_pitfalls:
            selected.append(perf_pitfalls[0])
    existing = {row["record_id"] for row in snapshot.records()}
    records = []
    for kind, _prio, evidence_path, data in selected:
        outcome = "success" if kind == "success" else "failure"
        evidence_hash = digest(evidence_path.read_bytes())
        record_id = "exp-" + task_root.name + "-" + evidence_hash[:16]
        if record_id in existing:
            continue
        harness_ref = data if evidence_path.name == "harness.json" else None
        hw, shape_scope, cond, contract = _read_hardware_and_contract(task_root, harness_ref, evidence_path=evidence_path)
        source_path = evidence_path.parent / "kernel.py"
        if not source_path.is_file() and isinstance(data.get("source"), str):
            source_path = Path(data["source"])
        source_text = source_path.read_text(encoding="utf-8") if source_path.is_file() else None
        cand_sha = data.get("candidate_sha256") or data.get("sha256")
        if cand_sha is None and source_text is not None:
            cand_sha = digest(source_path.read_bytes())
        prof = _extract_profiling(task_root, sources, target_candidate_sha256=cand_sha)
        ev_list = [{"evidence_id": "observed", "source_task_ids": sources,
                    "kind": "harness" if outcome == "success" else "failure",
                    "uri": str(evidence_path.resolve()), "sha256": evidence_hash,
                    "summary": str(data.get("status", data.get("reason", data.get("failure", kind))))}]
        fields = {"source_task_ids": sources, "lineage": lineage, "family": family,
                  "outcome": outcome, "prerequisites": [], "hardware": hw, "shape_scope": shape_scope,
                  "evidence": ev_list,
                  "provenance": {"producer": "deterministic-evidence-extractor-v2",
                                 "run_id": task_root.name, "notes": "Extracted with strategy summary, profiling, and failure/perf-pitfall capture."}}
        if prof:
            ev_list.append(prof["evidence"])
            if prof["label"] is not None:
                fields["bottleneck"] = {"label": prof["label"], "evidence_ids": ["profile"]}
            fields["profiling"] = {"summary": prof["summary"], "metrics": prof["metrics"], "evidence_ids": ["profile"]}
        if outcome == "success":
            latency = data["latency_ms"]
            sp_eager = data["speedup"]["eager"]
            sp_compile = data["speedup"].get("compile")
            fields["correctness"] = {"passed": True, "random_input_count": contract.get("random_trials"),
                                     "boundary_shapes": (contract.get("input_rule") or {}).get("boundary_shapes"),
                                     "dtype": (contract.get("input_rule") or {}).get("dtype"),
                                     "nan_inf_checked": contract.get("finite_only"), "evidence_ids": ["observed"]}
            fields["performance"] = {"candidate_median_ms": latency["candidate"],
                "eager_median_ms": latency["eager"], "compile_median_ms": latency.get("compile"),
                "speedup_vs_eager": sp_eager, "speedup_vs_compile": sp_compile,
                "measurement_conditions": cond, "evidence_ids": ["observed"]}
            fields["code_diff"] = {"summary": _summarize_triton_kernel(source_text, speed_eager=sp_eager, speed_compile=sp_compile),
                                   "patch": _compact_kernel_snippet(source_text)}
        elif kind == "perf_pitfall":
            latency = data["latency_ms"]
            sp_eager = data["speedup"]["eager"]
            sp_compile = data["speedup"].get("compile")
            fields["correctness"] = {"passed": True, "evidence_ids": ["observed"]}
            fields["performance"] = {"candidate_median_ms": latency["candidate"],
                "eager_median_ms": latency["eager"], "compile_median_ms": latency.get("compile"),
                "speedup_vs_eager": sp_eager, "speedup_vs_compile": sp_compile,
                "measurement_conditions": cond, "evidence_ids": ["observed"]}
            summary = _summarize_triton_kernel(source_text, speed_eager=sp_eager, speed_compile=sp_compile)
            fields["code_diff"] = {"summary": summary, "patch": _compact_kernel_snippet(source_text, max_chars=2800)}
            lesson_tail = f" (NCU: {prof['summary']})" if prof else ""
            fields["failure"] = {"reason": "correct_but_slower_than_eager",
                                 "lesson": (f"Performance negative example (NOT a numerical bug): correctness passed, "
                                            f"but speedup vs eager was {sp_eager:.3f}x ({sp_compile:.3f}x vs compile). "
                                            f"Avoid the kernel tiling/launch pattern shown in code_diff.{lesson_tail}")}
        else:
            failure = data.get("failure") or {}
            reason = failure if isinstance(failure, str) else failure.get("reason", data.get("reason", data.get("status", "candidate_failed")))
            ev_root = evidence_path.parent / "harness.evidence"
            stderr_snippet = None
            if ev_root.is_dir():
                for wname in ("candidate_0", "candidate_1", "compile", "eager"):
                    sp = ev_root / wname / "stderr.log"
                    if sp.is_file():
                        txt = sp.read_text(encoding="utf-8", errors="replace").strip()
                        if txt:
                            stderr_snippet = txt[-800:]
                            break
            findings = data.get("findings")
            if findings is None and (evidence_path.parent / "static-findings.json").is_file():
                findings = read_json(evidence_path.parent / "static-findings.json")
            diag = data.get("diagnostic")
            detail = canonical(findings) if findings else (stderr_snippet if stderr_snippet else (str(diag)[:500] if diag else str(reason)))
            fields["correctness"] = {"passed": bool(data.get("correct")) if "correct" in data else False, "evidence_ids": ["observed"]}
            fields["code_diff"] = {"summary": _summarize_triton_kernel(source_text),
                                   "patch": _compact_kernel_snippet(source_text, max_chars=2400)} if source_text else {"summary": None, "patch": None}
            fields["failure"] = {"reason": str(reason),
                                 "lesson": f"Observed candidate failure/rejection ({reason}); avoid: {detail[:600]}"}
        record = make_record(record_id, **fields)
        store.add(record)
        records.append(record)
    save_store(store, store_dir)
    write_json(task_root / "extracted-records.json", records)
    return records

