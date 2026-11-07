"""Read-only verification of this integration release; no model/GPU/network."""
import inspect
import json
from pathlib import Path

from .common import ROOT, digest, read_json


def main():
    base = Path(__file__).resolve().parent
    manifest = read_json(base / "sync-manifest.json")
    failures = []
    for name, expected in manifest["files_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Integration release entries must be direct filenames")
        path = base / name
        if not path.is_file() or path.is_symlink() or digest(path.read_bytes()) != expected:
            failures.append("integration/" + name)
    for name, expected in manifest["external_dependencies_sha256"].items():
        if name not in {"agent/runtime_review.py"}:
            raise ValueError("Unexpected release dependency")
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or digest(path.read_bytes()) != expected:
            failures.append(name + " (Lead-owned dependency)")
    from harness.sandbox import build_command, worker_environment
    environment = worker_environment("/usr/bin/python3", "OFFLINE-NO-GPU")
    if "runtime_paths" not in inspect.signature(build_command).parameters or not all(
            environment.get(key) for key in ("USER", "LOGNAME")):
        failures.append("harness.sandbox runtime_paths/USER/LOGNAME interface")
    print(json.dumps({"snapshot": manifest["snapshot"], "status": "failed" if failures else "verified",
        "integration_files": len(manifest["files_sha256"]), "failures": failures,
        "gpu_or_model_called": False}, ensure_ascii=False, indent=2))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
