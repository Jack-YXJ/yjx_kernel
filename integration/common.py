from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

MODEL = "gpt-6.1-sol"
PROVIDER = "yjx-codex"
ROOT = Path(__file__).resolve().parents[1]
TEAM = Path("/data/weiruiyang2024/starmind")
PYTHON = TEAM / ".venv/bin/python"
NODE = TEAM / ".tools/node-v22.23.2-linux-x64/bin/node"
PI = TEAM / ".tools/pi-0.85.1/node_modules/@earendil-works/pi-coding-agent"
PINS = {"atrex_commit": "0df128c6598a88176568058f84dfb232fbe735ed",
        "kernelbench_commit": "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
        "wiki_tree": "ed0717b0a710b12205e4c836e3db7b9732c103cb",
        "triton_commit": "8007685889ad2c5bf8bafa5e0a34ea259d4915f5"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def episode_count(value):
    if type(value) is not int or value not in (1, 3):
        raise ValueError("episodes must be exactly 1 or 3")
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def confined(path, root=ROOT):
    path, root = Path(path).absolute(), Path(root).resolve()
    if path.resolve() != path or not path.is_relative_to(root) or path == root:
        raise ValueError("Output must be a non-symlink path below the project root")
    return path


def bootstrap(root=ROOT):
    """Rebind config BEFORE importing anything else in baseline (Python >=3.12)."""
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Pinned runtime requires Python 3.12; no installed-package patches")
    if any(name.startswith("baseline.") and name != "baseline.config" for name in sys.modules):
        raise RuntimeError("baseline was imported before ROOT rebinding; use a fresh process")
    root = Path(root).resolve()
    vendor = root / "vendor"
    sources = read_json(vendor / "sources.json")["sources"]
    for name, pin in (("atrex-kernel-agent", "atrex_commit"), ("KernelBench", "kernelbench_commit")):
        if sources[name]["revision"] != PINS[pin]:
            raise RuntimeError("Vendor revision mismatch: " + name)
    for name, expected in sources["starmind"]["files_sha256"].items():
        if digest((vendor / "starmind" / name).read_bytes()) != expected:
            raise RuntimeError("Pinned baseline source changed: " + name)
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["AKA_LEGACY_REPO_ROOT"] = str(vendor / "atrex-kernel-agent")
    # Import from the independently archived checkout, never an editable starmind source.
    sys.path[:0] = [str(vendor / "starmind"), str(vendor / "atrex-kernel-agent/src"), str(root)]
    config = importlib.import_module("baseline.config")
    config.ROOT, config.ATREX, config.KB = root, vendor / "atrex-kernel-agent", vendor / "KernelBench"
    return importlib.import_module("baseline.light")


def runtime_environment(task_root):
    """All persistent caches/temp files belong to this one task."""
    task_root = confined(task_root)
    values = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
              "JITI_FS_CACHE": "false", "NODE_DISABLE_COMPILE_CACHE": "1",
              "PYTHONPATH": str(ROOT), "LANG": "C.UTF-8",
              "PATH": str(PYTHON.parent) + ":" + str(NODE.parent) + ":/usr/bin:/bin",
              "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
              "GIT_AUTHOR_NAME": "YJX Integration", "GIT_AUTHOR_EMAIL": "yjx@localhost",
              "GIT_COMMITTER_NAME": "YJX Integration", "GIT_COMMITTER_EMAIL": "yjx@localhost"}
    for key, folder in {"HOME": "home", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache/xdg",
                        "TRITON_CACHE_DIR": "cache/triton", "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
                        "TORCH_EXTENSIONS_DIR": "cache/extensions", "CUDA_CACHE_PATH": "cache/cuda",
                        "TORCH_HOME": "cache/torch"}.items():
        path = task_root / folder
        path.mkdir(parents=True, exist_ok=True)
        values[key] = str(path)
    return values


def agent_environment(environment):
    """Never hand the upstream bridge key or unrelated credentials to generated tools."""
    exact = {"PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "BASH_ENV",
             "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PI_CODING_AGENT_DIR", "PI_OFFLINE",
             "YJX_PROXY_TOKEN", "YJX_PROXY_URL", "YJX_ENVIRONMENT_FILE", "YJX_PI_AI_ROOT",
             "YJX_EXTENSION", "YJX_SHELL_TIMEOUT", "YJX_EPISODES", "IS_SANDBOX",
             "JITI_FS_CACHE", "NODE_DISABLE_COMPILE_CACHE"}
    return {k: str(v) for k, v in environment.items()
            if k in exact or k.startswith(("ATREX_", "XDG_", "GIT_"))}
