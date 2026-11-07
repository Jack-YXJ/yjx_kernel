"""Linux bwrap empty-root allowlist, adapted from pinned baseline/execution.py.

There is no process-only fallback. The command, mounts and filtered environment
are evidence; Linux/GPU isolation must still be exercised on the target host.
"""
from __future__ import annotations

import errno
import csv
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

from .contract import EvidenceError


def gpu_binding(snapshot, device, identity_xml):
    rows = list(csv.reader(snapshot.strip().splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 7 or rows[0][0] != str(device):
        raise EvidenceError("Ambiguous GPU identity snapshot")
    identifier = rows[0][1]
    if not identifier.startswith("GPU-"):
        raise EvidenceError("Only a full physical NVIDIA GPU is supported")
    try:
        devices = ET.fromstring(identity_xml).findall("gpu")
    except ET.ParseError as error:
        raise EvidenceError("Malformed NVIDIA XML identity") from error
    if len(devices) != 1 or devices[0].findtext("uuid") != identifier:
        raise EvidenceError("CSV and XML GPU identities disagree")
    minor = devices[0].findtext("minor_number")
    if minor is None or not minor.isdecimal():
        raise EvidenceError("NVIDIA XML is missing a valid device minor number")
    return {"index": device, "uuid": identifier, "device_node": "/dev/nvidia" + str(int(minor)),
            "mapping_source": "nvidia-smi CSV identity plus XML minor_number"}


def require_bwrap():
    if sys.platform != "linux":
        raise EvidenceError("OS isolation requires Linux bwrap; process-only execution is forbidden")
    executable = shutil.which("bwrap")
    if not executable:
        raise EvidenceError("bwrap is missing; no candidate/reference worker will run")
    version = subprocess.run([executable, "--version"], check=True, capture_output=True, text=True, timeout=10)
    return {"executable": str(Path(executable).resolve()), "version": version.stdout.strip()}


def worker_environment(python_executable, gpu_uuid):
    return {
        "PATH": str(PurePosixPath(python_executable).parent) + ":/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": "/work/home", "TMPDIR": "/work/tmp", "TEMP": "/work/tmp", "TMP": "/work/tmp",
        "XDG_CACHE_HOME": "/work/cache", "TRITON_CACHE_DIR": "/work/cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/work/cache/inductor", "TORCH_EXTENSIONS_DIR": "/work/cache/extensions",
        "TORCH_HOME": "/work/cache/torch", "CUDA_CACHE_PATH": "/work/cache/cuda",
        "CUDA_VISIBLE_DEVICES": gpu_uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "1",
        "LANG": "C.UTF-8",
        "USER": "yjx-worker", "LOGNAME": "yjx-worker",
    }


def _absolute(path):
    value = str(path)
    if not value.startswith("/") or ".." in PurePosixPath(value).parts:
        raise EvidenceError("Sandbox mount paths must be absolute Linux paths without '..'")
    return value


def build_command(*, bwrap, python_executable, prefixes, libraries, harness_files,
                  source, contract, request_path, output_directory, gpu_nodes, environment,
                  runtime_paths=()):
    """Pure command builder (also tested with explicit synthetic path fixtures)."""
    bwrap, python_executable = _absolute(bwrap), _absolute(python_executable)
    output_directory = _absolute(output_directory)
    broad = {"/", "/data", "/home", "/root", "/tmp", "/var", "/mnt", "/run", "/etc", "/sys", "/dev"}
    readonly = ["/usr", "/sys"]
    for prefix in prefixes:
        prefix = _absolute(prefix)
        if prefix in broad or PurePosixPath(output_directory).is_relative_to(prefix):
            raise EvidenceError("Python prefix would expose unrelated project/user files")
        if not any(PurePosixPath(prefix).is_relative_to(existing) for existing in readonly):
            readonly.append(prefix)
    for library in libraries:
        library = _absolute(library)
        if library not in ("/lib", "/lib64", "/lib32"):
            raise EvidenceError("Unsupported library root")
        readonly.append(library)
    numbered = [node for node in gpu_nodes if PurePosixPath(node).name.removeprefix("nvidia").isdigit()]
    if len(numbered) != 1 or not all(node in {numbered[0], "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"}
                                    for node in gpu_nodes):
        raise EvidenceError("Exactly one GPU data device plus shared NVIDIA control nodes is allowed")
    command = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL",
               "--clearenv", "--tmpfs", "/", "--proc", "/proc", "--dev", "/dev"]
    mounts = []

    def mount(flag, host, inside):
        host = _absolute(host)
        command.extend([flag, host, inside])
        mounts.append({"type": flag.removeprefix("--"), "source": host, "target": inside})

    for path in readonly:
        mount("--ro-bind", path, path)
    for path in runtime_paths:
        if path not in ("/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime"):
            raise EvidenceError("Unsupported runtime identity/library path")
        mount("--ro-bind", path, path)
    # /bin and /sbin do not expose additional host trees.
    command += ["--symlink", "/usr/bin", "/bin", "--symlink", "/usr/sbin", "/sbin"]
    for file in harness_files:
        file = _absolute(file)
        name = PurePosixPath(file).name
        if not (name.endswith(".py") or name == "contract.json"):
            raise EvidenceError("Only harness Python source and contract may be mounted")
        mount("--ro-bind", file, "/harness_src/harness/" + name)
    for host, inside in ((source, "/input/source.py"), (contract, "/input/contract.json"),
                         (request_path, "/input/request.json")):
        if PurePosixPath(_absolute(host)).is_relative_to(output_directory):
            raise EvidenceError("Read-only input must not have a writable alias in worker output")
        mount("--ro-bind", host, inside)
    for node in gpu_nodes:
        mount("--dev-bind", node, node)
    mount("--bind", output_directory, "/work")
    # POSIX semaphores used by compilation workers remain inside this worker's
    # output tree, not a host-wide /dev/shm or independent writable tmpfs.
    mount("--bind", str(PurePosixPath(output_directory) / "shm"), "/dev/shm")
    command += ["--symlink", "/work/tmp", "/tmp", "--remount-ro", "/",
                "--remount-ro", "/dev", "--chdir", "/work"]
    for key, value in sorted(environment.items()):
        command += ["--setenv", key, value]
    bootstrap = "import sys; sys.path.insert(0, '/harness_src'); from harness.worker import main; main()"
    command += [python_executable, "-I", "-B", "-c", bootstrap, "--request", "/input/request.json"]
    return command, mounts


def prepare(request, gpu):
    info = require_bwrap()
    directory = Path(request["directory"]).resolve()
    for prefix in (sys.prefix, sys.base_prefix):
        resolved = Path(prefix).resolve()
        if resolved == Path("/") or directory.is_relative_to(resolved):
            raise EvidenceError("Resolved Python prefix would expose the project or entire host")
    inputs = directory.with_name(directory.name + ".inputs")
    inputs.mkdir(exist_ok=False)
    for name in ("home", "tmp", "shm", "cache", "cache/triton", "cache/inductor", "cache/extensions", "cache/torch", "cache/cuda"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    child_request = {**request, "source": "/input/source.py", "contract": "/input/contract.json",
                     "directory": "/work", "gpu_device_node": gpu["device_node"], "gpu_uuid": gpu["uuid"]}
    request_path = inputs / "request.json"
    request_path.write_text(json.dumps(child_request, indent=2), encoding="utf-8")
    harness = Path(__file__).resolve().parent
    harness_files = sorted(harness.glob("*.py")) + [harness / "contract.json"]
    nodes = ["/dev/nvidiactl", "/dev/nvidia-uvm", gpu["device_node"]]
    if Path("/dev/nvidia-uvm-tools").exists():
        nodes.append("/dev/nvidia-uvm-tools")
    for node in nodes:
        if not Path(node).exists() or not stat.S_ISCHR(Path(node).stat().st_mode):
            raise EvidenceError("Required NVIDIA character device missing: " + node)
    environment = worker_environment(sys.executable, gpu["uuid"])
    command, mounts = build_command(
        bwrap=info["executable"], python_executable=sys.executable,
        prefixes=list(dict.fromkeys((sys.prefix, sys.base_prefix))),
        libraries=[p for p in ("/lib", "/lib64", "/lib32") if Path(p).exists()],
        harness_files=harness_files, source=Path(request["source"]).resolve(),
        contract=Path(request["contract"]).resolve(), request_path=request_path,
        output_directory=directory, gpu_nodes=nodes, environment=environment,
        runtime_paths=[path for path in ("/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime") if Path(path).exists()])
    manifest = {"mode": "linux_bwrap_empty_root", "bwrap": info, "command": command,
                "mounts": mounts, "environment": environment, "gpu": gpu,
                "network": "unshare-all; no network namespace sharing",
                "proc": "private PID namespace; writable proc mount required for CUDA driver initialization",
                "writable_regular_files": [str(directory)],
                "host_parent_launch": "outside candidate sandbox; only filtered env and stdio passed",
                "os_boundary_runtime_tested_by_harness_author": False}
    # Keep trusted launch evidence OUTSIDE the writable worker output.
    (inputs / "launch.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return command, manifest


def observe_boundary(request):
    """Runs before importing candidate or torch; no host-directory write probes."""
    for path in ("/input/source.py", "/input/contract.json", "/input/request.json",
                 "/harness_src/harness/worker.py"):
        try:
            descriptor = os.open(path, os.O_WRONLY)
        except OSError as exc:
            if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                raise EvidenceError("Unexpected readonly probe error") from exc
        else:
            os.close(descriptor)  # no bytes written, but access alone is a failure
            raise EvidenceError("Trusted input/source is writable inside the worker")
    nodes = sorted(str(p) for p in Path("/dev").glob("nvidia[0-9]*"))
    if nodes != [request["gpu_device_node"]] or os.environ.get("CUDA_VISIBLE_DEVICES") != request["gpu_uuid"]:
        raise EvidenceError("GPU device/visibility boundary differs from selected GPU")
    interfaces = [name for _, name in socket.if_nameindex()]
    if any(name != "lo" for name in interfaces):
        raise EvidenceError("Unexpected network interface in isolated worker")
    mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    Path("/work/mountinfo.txt").write_text(mountinfo, encoding="utf-8")
    return {"readonly_probes_passed": True, "gpu_nodes": nodes, "network_interfaces": interfaces,
            "namespace_ids": {name: os.readlink("/proc/self/ns/" + name) for name in ("user", "mnt", "pid", "net")},
            "pid_in_namespace": os.getpid()}
