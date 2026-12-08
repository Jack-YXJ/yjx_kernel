import argparse
import datetime
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import re

from .common import EPISODE_CHOICES, ROOT, digest, model_route, write_json
from harness.task_registry import get_task_definition


ORDERS = {
    "A": ["L1_P47", "L1_P36", "L1_P89", "L1_P48", "L1_P38", "L1_P91"],
    "B": ["L1_P36", "L1_P89", "L1_P47", "L1_P38", "L1_P91", "L1_P48"],
    "C": ["L1_P89", "L1_P47", "L1_P36", "L1_P91", "L1_P48", "L1_P38"],
}
HELDOUT = ["L1_P53", "L1_P39", "L1_P92"]

PILOT_ORDERS = {
    "A": ["L1_P47", "L1_P48", "L1_P36", "L1_P89"],
    "B": ["L1_P36", "L1_P38", "L1_P47", "L1_P89"],
    "C": ["L1_P89", "L1_P91", "L1_P47", "L1_P36"],
}
PILOT_HELDOUT = ["L1_P53", "L1_P39"]


def task_root(run_id, task, condition, order):
    identity = digest(json.dumps([run_id, task, condition, order]).encode())[:24]
    return ROOT / "runs/integration" / identity


def build_jobs(*, lane, batch, mode="full", top_k=3, token_budget_exp=1536):
    orders = PILOT_ORDERS if mode == "pilot" else ORDERS
    heldout = PILOT_HELDOUT if mode == "pilot" else HELDOUT
    jobs = []
    if lane == "baseline":
        seen = []
        for task in orders["A"] + heldout:
            if task not in seen:
                seen.append(task)
                jobs.append((task, "C0", "baseline", None, False, top_k, None, "baseline"))
        return jobs, orders, heldout

    order = "Order_" + lane
    stores = {condition: ROOT / "runs/stores" / batch / (order + "_" + condition)
              for condition in ("C1", "C2")}
    for condition in ("C1", "C2"):
        for task in orders[lane]:
            jobs.append((task, condition, order, stores[condition], False, top_k, None, "train"))
            if condition == "C2":
                run_id = f"{batch}-{lane}-C2-{task}-train-k{top_k}"
                receipt = task_root(run_id, task, "C2", order) / "paired-receipt.json"
                jobs.append((task, "C3", order, stores["C2"], False, top_k, receipt, "train"))
    for task in heldout:
        for condition in ("C1", "C2", "C3"):
            receipt = None
            if condition == "C3":
                run_id = f"{batch}-{lane}-C2-{task}-held-k{top_k}"
                receipt = task_root(run_id, task, "C2", order) / "paired-receipt.json"
            jobs.append((task, condition, order, stores["C1" if condition == "C1" else "C2"], True, top_k, receipt, "heldout"))
    if mode == "full":
        for task in heldout:
            jobs.append((task, "C2", order, stores["C2"], True, 1, None, "ablation"))
            jobs.append((task, "C2", order, stores["C2"], True, 6, None, "ablation"))
    return jobs, orders, heldout


def run_preflight_gate(*, batch, lane, heldout, top_k, token_budget_exp, out_path):
    order = "Order_" + lane
    c2_store = ROOT / "runs/stores" / batch / (order + "_C2")
    c1_store = ROOT / "runs/stores" / batch / (order + "_C1")
    command = [
        sys.executable, "-B", str(ROOT / "scripts/preflight_experience_v2.py"),
        "--store-dir", str(c2_store),
        "--c1-store-dir", str(c1_store),
        "--tasks", *heldout,
        "--order", order,
        "--top-k", str(top_k),
        "--token-budget-exp", str(token_budget_exp),
    ]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    payload = {"returncode": proc.returncode, "command": command, "stderr": proc.stderr.strip()}
    try:
        payload["report"] = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload["stdout"] = proc.stdout.strip()
    write_json(out_path, payload)
    return proc.returncode, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=("baseline", "A", "B", "C"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--mode", choices=("full", "pilot"), default="full")
    parser.add_argument("--episodes", type=int, choices=EPISODE_CHOICES, default=3)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--token-budget-exp", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-seed", type=int, default=None)
    parser.add_argument("--no-preflight-strict", action="store_true")
    parser.add_argument("--dry-run-plan", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,35}", args.batch):
        raise ValueError("Invalid batch identifier")
    deadline = datetime.datetime.fromisoformat(args.deadline)
    if deadline.utcoffset() is None:
        raise ValueError("Deadline must be timezone-aware")
    jobs, orders, heldout = build_jobs(
        lane=args.lane, batch=args.batch, mode=args.mode,
        top_k=args.top_k, token_budget_exp=args.token_budget_exp,
    )
    if args.dry_run_plan:
        plan = {
            "batch": args.batch,
            "lane": args.lane,
            "mode": args.mode,
            "device": args.device,
            "episodes": args.episodes,
            "top_k": args.top_k,
            "token_budget_exp": args.token_budget_exp,
            "preflight_strict": not args.no_preflight_strict,
            "train_tasks": orders.get(args.lane, orders["A"]),
            "heldout_tasks": heldout,
            "task_families": {t: get_task_definition(t)["family"] for t in dict.fromkeys(orders.get(args.lane, orders["A"]) + heldout)},
            "planned_jobs": len(jobs),
            "jobs": [
                {
                    "run_id": f"{args.batch}-{args.lane}-{cond}-{task}-{'held' if freeze else 'train'}-k{k}",
                    "task": task,
                    "family": get_task_definition(task)["family"],
                    "condition": cond,
                    "phase": phase,
                    "freeze_store": freeze,
                    "top_k": k,
                }
                for task, cond, order, store, freeze, k, receipt, phase in jobs
            ],
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    root = ROOT / "runs/matrix" / args.batch / args.lane
    root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    route = model_route()
    if not environment.get(route["credential_env"]):
        raise RuntimeError(route["credential_env"] + " required")
    states = []
    preflight_checked = False
    for task, condition, order, store, freeze, top_k, receipt, phase in jobs:
        if args.lane != "baseline" and freeze and not preflight_checked:
            preflight_rc, _ = run_preflight_gate(
                batch=args.batch, lane=args.lane, heldout=heldout,
                top_k=args.top_k, token_budget_exp=args.token_budget_exp,
                out_path=root / "preflight_v2.json",
            )
            preflight_checked = True
            if preflight_rc != 0 and not args.no_preflight_strict:
                write_json(root / "state.json", {"jobs": states, "complete": False, "preflight_passed": False})
                return 3
        run_id = f"{args.batch}-{args.lane}-{condition}-{task}-{'held' if freeze else 'train'}-k{top_k}"
        result_path = task_root(run_id, task, condition, order) / "result.json"
        command = [sys.executable, "-B", "-m", "integration.direct_campaign", "--task", task,
                   "--run-id", run_id, "--device", str(args.device), "--condition", condition,
                   "--order", order, "--episodes", str(args.episodes), "--top-k", str(top_k),
                   "--token-budget-exp", str(args.token_budget_exp),
                   "--seed", str(args.seed)]
        if args.final_seed is not None:
            command += ["--final-seed", str(args.final_seed)]
        if store:
            command += ["--store-dir", str(store)]
        if freeze:
            command += ["--freeze-store"]
        if receipt:
            command += ["--paired-c2-receipt", str(receipt)]
        if result_path.exists():
            existing = json.loads(result_path.read_text())
            if existing.get("status") == "running":
                raise RuntimeError("Unresolved task: reconcile before resume")
            states.append({"run_id": run_id, "state": existing["status"], "resumed": True})
            continue
        remaining = (deadline - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if remaining <= 0:
            break
        if receipt and not receipt.is_file():
            states.append({"run_id": run_id, "state": "blocked_missing_paired_receipt"})
            write_json(root / "state.json", {"jobs": states, "complete": False})
            continue
        started = time.monotonic()
        with (root / (run_id + ".stdout.log")).open("wb") as stdout, (root / (run_id + ".stderr.log")).open("wb") as stderr:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=min(remaining, 7200))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                states.append({"run_id": run_id, "state": "timeout_reconcile_required"})
                write_json(root / "state.json", {"jobs": states, "complete": False})
                return 2
        states.append({"run_id": run_id, "returncode": code, "wall_seconds": time.monotonic() - started,
                       "result": str(result_path)})
        write_json(root / "state.json", {"jobs": states, "complete": False})
        if code != 0:
            return code
    complete = len(states) == len(jobs) and not any(row.get("state", "").startswith("blocked") for row in states)
    write_json(root / "state.json", {"jobs": states, "complete": complete, "planned": len(jobs)})
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
