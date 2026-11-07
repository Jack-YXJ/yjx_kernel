"""Reuse pinned full-forward NCU driver; profiling is never acceptance evidence."""
from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import sys

from .common import ROOT, digest, write_json

NCU = Path("/data/weiruiyang2024/tools/nsight-compute/2025.3.1.4/ncu")
BASELINE = ROOT / "vendor/starmind/baseline"
KB = ROOT / "vendor/KernelBench"


def output_path(args):
    if args.no_sync or len(args.sync or []) != 1:
        raise ValueError("Profile requires --sync profiles/NAME (one output directory)")
    name = args.sync[0]
    path = Path(name)
    if (path.is_absolute() or len(path.parts) != 2 or path.parts[0] != "profiles"
            or path.parts[1] in {".", ".."} or "\\" in name):
        raise ValueError("Profile output must be profiles/NAME")
    return path


def publish(directory, staged, args):
    """Use native gateway sync for small parsed artifacts; keep raw NCU on host."""
    target = Path(staged) / output_path(args)
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError("Profile output must not traverse symlinks")
    target.mkdir(parents=True, exist_ok=True)
    report = Path(directory) / "worker/report"
    for name in ("summary.txt", "analysis/metrics_key_run.json", "profile.json"):
        path = report / name
        if not path.is_file():
            continue
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError("Profile artifact must not traverse symlinks")
        content = path.read_bytes()
        if len(content) > 512 * 1024:
            raise ValueError("Parsed profile artifact exceeds 512 KiB; raw evidence retained")
        content.decode("utf-8")
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    # Preserve our hash/hardware envelope beside the native profile.json.
    (target / "identity.json").write_bytes((Path(directory) / "profile-result.json").read_bytes())


def prepare_assets(directory, config, collect_source):
    """Call the unchanged maintained patch/driver factory with its archive root.

    A separate module namespace avoids mutating baseline.resources globally.
    The function verifies the upstream patch bytes before generating the wrapper.
    """
    spec = importlib.util.spec_from_file_location("_yjx_pinned_profile_resources", BASELINE / "resources.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native.ROOT = BASELINE.parent
    return native.profiling_command(config, directory, collect_source)


def extend_command(command, mounts, *, python, inputs, ncu, module, arguments):
    """Extend the real harness empty-root builder, preserving its isolation flags."""
    command, mounts = list(command), list(mounts)
    if command[-7:-3] != [python, "-I", "-B", "-c"] or command[-2:] != ["--request", "/input/request.json"]:
        raise RuntimeError("Harness command tail changed; profile boundary requires review")
    extra = []
    bindings = [(str(BASELINE), "/baseline_src/baseline"), (str(KB / "src"), "/kernelbench_src"),
                (str(Path(ncu).resolve().parent), str(Path(ncu).resolve().parent))]
    for name in ("kernel.py", "reference.py", "kernelbench_task.json", "ncu_profile.py", "profile_driver.py"):
        bindings.append((str(inputs / name), "/work/" + name))
    classifier = inputs / "classify_ncu.py"
    if classifier.exists():
        bindings.append((str(classifier), "/work/classify_ncu.py"))
    for host, target in bindings:
        extra += ["--ro-bind", host, target]
        mounts.append({"type": "ro-bind", "source": host, "target": target})
    # Finish all mounts before the harness seals root/dev as read-only.
    at = command.index("--remount-ro")
    command[at:at] = extra
    bootstrap = (
        "import json,runpy,sys; from pathlib import Path; "
        "sys.path.insert(0,'/harness_src'); "
        "from harness.sandbox import observe_boundary; "
        "r=json.loads(Path('/input/request.json').read_text()); "
        "Path('/work/profile-boundary.json').write_text(json.dumps(observe_boundary(r))); "
        "sys.argv=['profile_wrapper',*sys.argv[1:]]; "
        "runpy.run_module('baseline.kernelbench.profile_wrapper',run_name='__main__')"
    )
    if module != "baseline.kernelbench.profile_wrapper":
        raise RuntimeError("Pinned full-forward wrapper changed")
    command[-7:] = [python, "-B", "-c", bootstrap, *arguments]
    return command, mounts


def prepare(directory, problem, config, gpu, *, collect_source=False, review=None):
    """CPU preparation only; caller owns GPU lock, occupancy check and execution."""
    from harness.contract import canonical_hash, load_contract
    from harness.sandbox import build_command, require_bwrap, worker_environment
    from harness.static_check import scan, require_clear
    directory = Path(directory)
    source = (directory / "kernel.py").read_bytes()
    anchor = source == (problem["source"] + "\nModelNew = Model\n").encode()
    findings = [] if anchor else scan(source.decode("utf-8"))
    write_json(directory / "static-findings.json", findings)
    if not anchor:
        require_clear(findings, digest(source), review)
    if review is not None:
        write_json(directory / "static-review.json", review)
    if not config.get("profiling_enabled") or Path(config["ncu_path"]) != NCU or not NCU.is_file():
        raise RuntimeError("Pinned NCU full-forward profiling is not configured")
    contract = load_contract(config["harness_config"])
    inputs, work = directory / "inputs", directory / "worker"
    inputs.mkdir()
    work.mkdir()
    (inputs / "kernel.py").write_bytes(source)
    (inputs / "reference.py").write_bytes(problem["source"].encode())
    write_json(inputs / "kernelbench_task.json", {"seed": config["seed"], "warmup": contract["warmup"],
        "candidate_sha256": digest(source), "reference_sha256": problem["reference_sha256"]})
    module, arguments = prepare_assets(inputs, config, collect_source)
    for name in ("home", "tmp", "shm", "cache", "cache/triton", "cache/inductor", "cache/extensions",
                 "cache/torch", "cache/cuda"):
        (work / name).mkdir(parents=True, exist_ok=True)
    write_json(inputs / "request.json", {"gpu_device_node": gpu["device_node"], "gpu_uuid": gpu["uuid"]})
    write_json(inputs / "contract.json", contract)
    env = worker_environment(sys.executable, gpu["uuid"])
    env.update(PYTHONPATH="/baseline_src:/kernelbench_src", NCU_BIN=str(NCU), USER="yjx-profile",
               JITI_FS_CACHE="false", NODE_DISABLE_COMPILE_CACHE="1")
    nodes = ["/dev/nvidiactl", "/dev/nvidia-uvm", gpu["device_node"]]
    if Path("/dev/nvidia-uvm-tools").exists():
        nodes.append("/dev/nvidia-uvm-tools")
    info = require_bwrap()
    command, mounts = build_command(bwrap=info["executable"], python_executable=sys.executable,
        prefixes=list(dict.fromkeys((sys.prefix, sys.base_prefix))),
        libraries=[p for p in ("/lib", "/lib64", "/lib32") if Path(p).exists()],
        harness_files=sorted((ROOT / "harness").glob("*.py")), source=inputs / "kernel.py",
        contract=inputs / "contract.json", request_path=inputs / "request.json",
        output_directory=work, gpu_nodes=nodes, environment=env,
        runtime_paths=[path for path in ("/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime")
                       if Path(path).exists()])
    command, mounts = extend_command(command, mounts, python=sys.executable, inputs=inputs,
        ncu=NCU, module=module, arguments=arguments)
    manifest = {"kind": "profile", "protocol": "ncu_full_forward_driver_range_v1",
        "subject_kind": "reference-anchor" if anchor else "candidate", "gpu": gpu,
        "candidate_sha256": digest(source), "reference_sha256": problem["reference_sha256"],
        "harness_contract_sha256": canonical_hash(contract), "ncu_path": str(NCU),
        "ncu_version_directory": NCU.parent.name, "ncu_executable_sha256": digest(NCU.read_bytes()),
        "warmup": contract["warmup"], "profiled_forwards": 1, "scope": "all_kernels_in_complete_forward",
        "source_hashes": {p.name: digest(p.read_bytes()) for p in inputs.iterdir() if p.is_file()},
        "driver_sha256": digest((BASELINE / "kernelbench/profile_driver.py").read_bytes()),
        "command": command, "mounts": mounts, "environment": env,
        "metadata": config["metadata"], "eligible_for_success": False,
        "correctness_measured": False, "performance_score_from_profile": False,
        "static_review_sha256": digest((directory / "static-review.json").read_bytes()) if review is not None else None}
    write_json(directory / "profile-launch.json", manifest)
    return command, {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}


def result(raw, directory):
    """Retain measured NCU fields but keep them separate from correctness/timing."""
    directory = Path(directory)
    manifest = json.loads((directory / "profile-launch.json").read_text())
    boundary = directory / "worker/profile-boundary.json"
    if not boundary.is_file():
        raise RuntimeError("Profile OS boundary evidence missing")
    evidence = json.loads(boundary.read_text())
    if evidence.get("readonly_probes_passed") is not True:
        raise RuntimeError("Profile OS boundary failed")
    report = directory / "worker/report"
    if report.is_symlink():
        raise RuntimeError("Profile report directory must not be a symlink")
    artifacts = {}
    for path in report.rglob("*"):
        if path.is_symlink():
            raise RuntimeError("Profile artifact must not be a symlink")
        if path.is_file():
            with path.open("rb") as stream:
                artifacts[path.relative_to(directory).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    value = dict(raw, kind="profile", all_pass=False, eligible_for_success=False,
        correctness_measured=False, harness_contract_sha256=manifest["harness_contract_sha256"],
        candidate_sha256=manifest["candidate_sha256"], reference_sha256=manifest["reference_sha256"],
        gpu=manifest["gpu"], ncu_version_directory=manifest["ncu_version_directory"],
        ncu_executable_sha256=manifest["ncu_executable_sha256"],
        profile_scope=manifest["scope"], profile_evidence=str(directory), artifacts=artifacts,
        profile_launch_sha256=digest((directory / "profile-launch.json").read_bytes()))
    write_json(directory / "profile-result.json", value)
    return value
