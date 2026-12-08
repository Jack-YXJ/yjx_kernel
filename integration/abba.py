"""Bind completed full gates, then measure one isolated shared-input ABBA."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

from .common import ROOT, digest, read_json, write_json

PROTOCOL = "gated_single_process_shared_input_abba_v1"


def validate_gate(gate, source, problem, config, gpu, *, anchor=False):
    from harness.contract import canonical_hash, load_contract
    raw = read_json(gate["harness_evidence"])
    if digest(Path(gate["harness_evidence"]).read_bytes()) != gate["harness_evidence_sha256"]:
        raise ValueError("Strict gate evidence changed")
    expected_harness = {p.name: digest(p.read_bytes()) for p in sorted((ROOT / "harness").glob("*.py"))}
    if (gate["candidate_sha256"] != digest(source) or raw["reference_sha256"] != problem["reference_sha256"]
            or raw["contract_sha256"] != canonical_hash(load_contract(config["harness_config"]))
            or raw["seed"] != config["seed"] or raw["gpu_binding"]["uuid"] != gpu["uuid"]
            or raw["harness_sha256"] != expected_harness or raw["git_commit"] != config["metadata"]["git_commit"]):
        raise ValueError("Strict gate source/reference/contract/seed/GPU/code identity mismatch")
    if anchor:
        if (source != (problem["source"] + "\nModelNew = Model\n").encode()
                or raw.get("kind") != "reference-anchor" or raw.get("status") != "reference_anchor"
                or raw.get("reference_valid") is not True or raw.get("correct") is not True):
            raise ValueError("Invalid reference-anchor gate")
    elif (raw.get("candidate_sha256") != digest(source) or raw.get("kind") != "candidate"
            or any(raw.get(k) is not True for k in ("valid", "correct", "all_pass", "eligible_for_success",
                                                   "fresh_process_verified"))):
        raise ValueError("ABBA requires complete strict candidate gate before timing")
    first = raw["workers"]["eager"]["cases"][0]
    expected = Path(raw["evidence_directory"]) / "eager" / (first["id"] + ".pt")
    if digest(expected.read_bytes()) != first["output_sha256"]:
        raise ValueError("Strict gate expected output changed")
    return expected, first["output_sha256"]


def prepare(directory, source, incumbent, gates, problem, config, gpu, *, schedule, per_run_timeout):
    from harness.contract import load_contract, make_plan
    from harness.sandbox import build_command, require_bwrap, worker_environment
    directory = Path(directory)
    anchor = incumbent == (problem["source"] + "\nModelNew = Model\n").encode()
    expected, expected_hash = validate_gate(gates["candidate"], source, problem, config, gpu)
    validate_gate(gates["incumbent"], incumbent, problem, config, gpu, anchor=anchor)
    contract = load_contract(config["harness_config"])
    inputs, work = directory / "inputs", directory / "worker"
    inputs.mkdir()
    for folder in ("home", "tmp", "shm", "cache", "cache/triton", "cache/inductor", "cache/extensions",
                   "cache/torch", "cache/cuda"):
        (work / folder).mkdir(parents=True, exist_ok=True)
    (inputs / "source.py").write_bytes(source)
    (inputs / "incumbent.py").write_bytes(incumbent)
    (inputs / "expected.pt").write_bytes(expected.read_bytes())
    write_json(inputs / "contract.json", contract)
    request = {"sources": {"candidate": digest(source), "incumbent": digest(incumbent)},
        "incumbent_anchor": anchor, "schedule": schedule, "per_run_timeout": per_run_timeout,
        "seed": config["seed"], "timing_case": make_plan(contract, problem["reference_sha256"], config["seed"], 0)[0],
        "expected_sha256": expected_hash, "gpu_uuid": gpu["uuid"], "gpu_device_node": gpu["device_node"]}
    write_json(inputs / "request.json", request)
    environment = worker_environment(sys.executable, gpu["uuid"])
    environment["USER"] = "yjx-abba"
    nodes = ["/dev/nvidiactl", "/dev/nvidia-uvm", gpu["device_node"]]
    if Path("/dev/nvidia-uvm-tools").exists():
        nodes.append("/dev/nvidia-uvm-tools")
    command, mounts = build_command(bwrap=require_bwrap()["executable"], python_executable=sys.executable,
        prefixes=list(dict.fromkeys((sys.prefix, sys.base_prefix))),
        libraries=[p for p in ("/lib", "/lib64", "/lib32") if Path(p).exists()],
        harness_files=sorted((ROOT / "harness").glob("*.py")) + [ROOT / "harness/contract.json"], source=inputs / "source.py",
        contract=inputs / "contract.json", request_path=inputs / "request.json", output_directory=work,
        gpu_nodes=nodes, environment=environment,
        runtime_paths=[path for path in ("/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime")
                       if Path(path).exists()])
    if command[-7:-3] != [sys.executable, "-I", "-B", "-c"]:
        raise RuntimeError("Harness launcher changed; ABBA boundary needs review")
    additions = [(inputs / "incumbent.py", "/input/incumbent.py"), (inputs / "expected.pt", "/input/expected.pt"),
                 (ROOT / "integration/abba_worker.py", "/abba_worker.py")]
    extra = []
    for host, target in additions:
        extra += ["--ro-bind", str(host), target]
        mounts.append({"type": "ro-bind", "source": str(host), "target": target})
    at = command.index("--remount-ro")
    command[at:at] = extra
    bootstrap = "import runpy,sys; sys.path.insert(0,'/harness_src'); runpy.run_path('/abba_worker.py',run_name='__main__')"
    command[-7:] = [sys.executable, "-I", "-B", "-c", bootstrap]
    manifest = {"protocol": PROTOCOL, "request": request, "command": command, "mounts": mounts,
        "environment": environment, "gpu": gpu, "gates": gates,
        "worker_sha256": digest((ROOT / "integration/abba_worker.py").read_bytes()),
        "full_gate_repeated_per_row": False, "primary_score_remains": "strict_harness_independent_retest"}
    write_json(directory / "abba-launch.json", manifest)
    return command, {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}


def summarize(raw, manifest, contract, *, evidence):
    """CPU validation of actual worker rows; missing rows/samples cannot pass."""
    from harness.contract import validate_samples
    request = manifest["request"]
    if (raw.get("protocol") != PROTOCOL or raw.get("same_allocation") is not True
            or raw.get("timing_case") != request["timing_case"] or raw.get("gpu_uuid") != request["gpu_uuid"]
            or raw.get("isolation_observed", {}).get("readonly_probes_passed") is not True):
        raise ValueError("ABBA process/input/isolation evidence missing")
    rows, schedule = raw["rows"], request["schedule"]
    if len(rows) != len(schedule) or not rows:
        raise ValueError("ABBA schedule incomplete")
    if type(raw.get("pid")) is not int or raw["pid"] <= 0:
        raise ValueError("ABBA worker PID missing")
    allocations = set()
    for row, step in zip(rows, schedule, strict=True):
        if (any(row.get(k) != v for k, v in step.items()) or row.get("pid") != raw["pid"]
                or row.get("source_sha256") != request["sources"][step["revision"]]):
            raise ValueError("ABBA row identity mismatch")
        allocations.add(row["input_allocation"])
        timing = row["timing"]
        if (type(row["input_allocation"]) is not int or row["input_allocation"] <= 0
                or timing["warmup"] != contract["warmup"] or timing["l2_flush_bytes"] != contract["l2_flush_bytes"]
                or validate_samples(timing["samples_ms"], contract["measure"]) != timing["median_ms"]):
            raise ValueError("ABBA timing/allocation contract mismatch")
    if len(allocations) != 1:
        raise ValueError("ABBA rows used different allocations")
    result = {"correct": True, "comparison": {"method": "abba", "repeats": len(schedule) // 2},
        "measurement_protocol": PROTOCOL, "same_allocation": True, "timing_process_count": 1,
        "measurements": rows, "abba_evidence": str(evidence), "gates": manifest["gates"],
        "primary_score_source": "strict_harness_independent_retest"}
    for label, side in (("baseline", "incumbent"), ("candidate", "candidate")):
        median_us = statistics.median(row["timing"]["median_ms"] for row in rows if row["revision"] == side) * 1000
        result[label] = {"correct": True, "latency_us_geomean": median_us, "latency_us_arith_mean": median_us,
            "latency_us_by_shape": {"original": median_us}, "timing_statistic": "median",
            "kind": manifest["gates"][side].get("kind"),
            "eligible_for_success": manifest["gates"][side].get("eligible_for_success", False),
            "candidate_sha256": request["sources"][side], "harness_evidence": manifest["gates"][side]["harness_evidence"]}
    result["speedup"] = result["baseline"]["latency_us_geomean"] / result["candidate"]["latency_us_geomean"]
    return result


def result(raw, directory, config):
    from harness.contract import load_contract, trace_audit
    directory = Path(directory)
    manifest = read_json(directory / "abba-launch.json")
    for index, row in enumerate(raw["rows"]):
        if row["revision"] == "incumbent" and manifest["request"]["incumbent_anchor"]:
            continue
        trace = directory / "worker" / f"abba-{index}.trace.json"
        if digest(trace.read_bytes()) != row["audit"].get("trace_sha256"):
            raise ValueError("Shared-process ABBA runtime trace changed")
        trace_audit(read_json(trace))
    value = summarize(raw, manifest, load_contract(config["harness_config"]),
                      evidence=directory / "worker/abba.json")
    write_json(directory / "abba-result.json", value)
    return value
