"""Run the Direct baseline on a fixed task list.

This is the stable entry point handed to collaborators. It only reads
credentials from the environment; no key is ever written to disk.

Example:
    YJX_DEEPSEEK_API_KEY=... python scripts/run_direct_baseline.py \
        --tasks L1_P47 L1_P48 L1_P49 --run-prefix ds-c0
"""

import argparse
import os
import subprocess
import sys
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def free_gpu(max_memory_mib=500, max_utilization=10):
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in text.splitlines():
        index, used, util = [part.strip() for part in line.split(",")]
        if int(used) < max_memory_mib and int(util) < max_utilization:
            return index
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--episodes", type=int, choices=(1, 3, 6), default=6)
    parser.add_argument("--condition", choices=("C0", "C1", "C2", "C3"), default="C0")
    parser.add_argument("--order", default="direct-pilot")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-seed", type=int, default=1042)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log", default=None)
    args = parser.parse_args()

    route = os.environ.get("YJX_MODEL_PROVIDER", "codex")
    credential = {"codex": "YJX_BRIDGE_KEY", "deepseek": "YJX_DEEPSEEK_API_KEY"}[route]
    if not os.environ.get(credential):
        raise SystemExit(credential + " is required")
    os.environ["YJX_TOKEN_LIMIT"] = "4000000"

    log_path = Path(args.log) if args.log else ROOT / "logs" / (args.run_prefix + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("ab", buffering=0) as log:
        for task in args.tasks:
            device = args.device
            if device == "auto":
                device = None
                while device is None:
                    device = free_gpu()
                    if device is None:
                        time.sleep(20)
            run_id = args.run_prefix + "-" + task
            log.write(("start " + task + " gpu " + str(device) + "\n").encode())
            completed = subprocess.run(
                [PYTHON, "-B", "-u", "-m", "integration.direct_campaign",
                 "--task", task, "--run-id", run_id, "--device", str(device),
                 "--condition", args.condition, "--order", args.order,
                 "--episodes", str(args.episodes), "--seed", str(args.seed),
                 "--final-seed", str(args.final_seed)],
                cwd=ROOT, env=os.environ, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT,
            )
            log.write(("done " + task + " exit " + str(completed.returncode) + "\n").encode())
        log.write(b"all_done\n")
    print("log:", log_path)


if __name__ == "__main__":
    main()
