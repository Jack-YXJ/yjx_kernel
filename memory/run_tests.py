"""Run CPU-only unit tests and write reproducible evidence only inside memory/."""

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest


def main():
    root = Path(__file__).resolve().parent
    started = datetime.now(timezone.utc).isoformat()
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), top_level_dir=str(root.parent))
    stream = io.StringIO()
    start = time.perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    elapsed = time.perf_counter() - start
    log = stream.getvalue()
    (root / "test_results.txt").write_text(log, encoding="utf-8")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root.parent,
                         capture_output=True, text=True, check=False)
    report = {
        "kind": "offline_unittest; synthetic fixtures are not experimental measurements",
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.orig_argv[1:]], "cwd": str(Path.cwd()),
        "python": platform.python_version(), "platform": platform.platform(),
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "git_status_note": None if git.returncode == 0 else git.stderr.strip(),
        "test_count": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "skipped": len(result.skipped), "passed": result.wasSuccessful(), "elapsed_seconds": elapsed,
        "model": None, "model_parameters": None, "gpu": None,
        "paid_llm_calls": 0, "gpu_experiments": 0,
        "test_random_seeds": list(range(8)) + [17, 23, 71],
        "python_hash_seeds": [1, 981],
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(root.rglob("*.py"))},
        "log_path": str(root / "test_results.txt"),
        "independent_verifier_review": None,
    }
    (root / "test_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(log, end="")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
