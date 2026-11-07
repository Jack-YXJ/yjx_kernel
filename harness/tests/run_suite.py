"""Reproducible local test command with log and machine-readable result."""
import argparse
import hashlib
import json
import platform
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-tensors", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = sorted(root.glob("*.py")) + [root / "contract.json"]
    hashes_before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    label = "cpu_tensors" if args.cpu_tensors else "stdlib"
    suite = unittest.defaultTestLoader.discover(str(root / ("tests_cpu" if args.cpu_tensors else "tests")))
    directory = root / "test_results"
    directory.mkdir(exist_ok=True)
    with (directory / (label + ".log")).open("w", encoding="utf-8") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    summary = {"scope": "CPU unit tests only; no GPU/LLM experiment", "time_utc": datetime.now(timezone.utc).isoformat(),
               "python": platform.python_version(), "command": [sys.executable, "-B", "-m", "harness.tests.run_suite"]
               + (["--cpu-tensors"] if args.cpu_tensors else []), "tests": result.testsRun,
               "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
               "passed": result.wasSuccessful(), "log": str(directory / (label + ".log")),
               "source_sha256": hashes_before,
               "sources_unchanged": hashes_before == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    (directory / (label + ".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if result.wasSuccessful() and summary["sources_unchanged"] else 1)


if __name__ == "__main__":
    main()
