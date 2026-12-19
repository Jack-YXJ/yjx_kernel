"""One shot, no options. Print a redacted KB250 status to stdout, never write a report.

This local convenience command is not an access-control boundary. It uses the
existing MyProject SSH configuration. It never invokes the runner or starts a GPU.
"""
import subprocess
import sys


REMOTE = r"""
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from pathlib import Path
import json, sys

campaign = Path("audits/kb250_v24_20261213")
receipt = Path("audits/kb250_safety_20261214/worker_activation.json")
manifest = campaign / "kb250_campaign_manifest.json"
state = campaign / "kb250_supervisor_state.json"
human = Path("audits/experience_v2_20261125/task2_libraries/human_wiki_a30_triton_v1.json")
pins = {
    receipt: "903f7e4081b0c36d51a816dec4d62f86fbe5e0e18818fd4ac5bccad4d43eac96",
    Path("baseline/kernelbench/hard_gate.py"): "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f",
    Path("baseline/kernelbench/evaluate.py"): "4f299c5db60a7e6009c4989d7789a0275b6313a6899dc6d1520d67255e264b5f",
    Path("scripts/hard_gate_v32.py"): "1d501e4a585a143440a6a44cac91b43a39115780f0a28436ac53967a9a222ba3",
}
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def verify(files):
    changed = [p.name for p, h in files.items()
               if not p.is_file() or sha256(p.read_bytes()).hexdigest() != h]
    if changed:
        print(json.dumps({"unverified": changed, "primary_blocked": True}))
        sys.exit(3)

verify(pins)
activation = read(receipt)
files = {Path("scripts") / name: digest for group in ("activated", "workers")
         for name, digest in activation[group].items()}
files[human] = activation["human_bank_sha256"]
verify(files)
m = read(manifest)
if (m["campaign"] != "kb250_v24_clean_20261213" or m["total_planned_jobs"] != 600
        or m["cost_fuse_usd"] != 255 or Path(m["human_bank"]).resolve() != human.resolve()
        or m["plan_sha256"] != activation["plan_sha256"]):
    print(json.dumps({"unverified": ["campaign_identity_or_plan"], "primary_blocked": True}))
    sys.exit(3)

# Import the pinned monitoring functions only. No worker, evaluator or model code is run.
sys.path.append(str(Path("scripts").resolve()))
import hard_gate_v32, hard_gate_v33, kb250_integrity
r = kb250_integrity.build_report(campaign, activation)
s = read(state)
after = read(manifest)
now = datetime.now(timezone.utc)
stamp = datetime.fromisoformat(s["updated_at_utc"].replace("Z", "+00:00"))
changed = (m["jobs"] != after["jobs"] or m["wave_commits"] != after["wave_commits"]
           or m["in_progress"] != after["in_progress"] or r["records"] != len(m["jobs"]))
rows = r["rows"]
groups = defaultdict(dict)
for row in rows:
    if row["rep"] == row["stage"] == 1 and row["arm"] in kb250_integrity.ARMS:
        groups[row["task_id"]][row["arm"]] = row
mismatches = {}
for task, arms in groups.items():
    if len(arms) == 2:
        a, b = arms.values()
        diffs = [k for k in ("wave", "seed", "episodes", "token_budget", "gate_profile") if a[k] != b[k]]
        if diffs:
            mismatches[task] = diffs

def record(task):
    return m["jobs"].get(task + "__WIKI_PLUS_EVO", {})

def source(task):
    audit = record(task).get("audit") or {}
    return (audit.get("universal_final_stripped") or {}).get("contract_id")

published = {}
for wave, event in m["wave_commits"].items():
    for entry in event.get("admitted", []) + event.get("merged", []):
        task = entry.get("task_id")
        if task:
            published[task] = {"wave": int(wave), "contract": source(task)}
        else:
            published["unknown_in_wave_" + wave] = {"wave": int(wave), "contract": None}

out = {k:r[k] for k in ("manifest_at", "planned", "records", "classes", "active_status",
       "usage", "spend_estimate", "cost_fuse", "pending", "eligibility_warnings",
       "primary_blocked", "primary_after_cutover", "exploratory_mixed_versions")}
out.update(
    checked_at=now.astimezone(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
    file_pins_ok=True, plan_sha256=r["plan_sha256"], manifest_changed_during_read=changed,
    supervisor_at=s["updated_at_utc"], heartbeat_age_s=round((now-stamp).total_seconds()),
    supervisor_status=s["status"], dashboard=s["done"], workers=s.get("live_workers", {}),
    cost_fuse_triggered=bool(after.get("cost_fuse_triggered")), spend_estimate=s["spend"]["estimated_usd"],
    terminal_statuses=dict(Counter(x.get("status") for x in m["jobs"].values())),
    non_oom_record_revisions=dict(Counter(m["jobs"][x["id"]].get("worker_revision") or "unmarked"
        for x in rows if x["classification"] != "hardware_oom" and x["id"] in m["jobs"])),
    pair_field_mismatches=mismatches, published_sources=published,
    current_stage1_evo_exposure=dict(Counter(key
        for x in rows if x["cohort"] == "current" and x["stage"] == x["rep"] == 1
        and x["arm"] == "WIKI_PLUS_EVO" and x["classification"] == "eligible" and not x["flags"]
        for key in ["jobs"] + [k for k in ("visible", "selected", "loaded") if (x["exposure"] or {}).get(k)])),
    primary_not_fully_confirmed=sorted({x["task_id"] for x in rows
        if x["stage"] == x["rep"] == 1 and x["arm"] in kb250_integrity.ARMS
        and x["task_id"] in (r["primary_after_cutover"] or {}).get("tasks", {})
        and x["usage"] != "confirmed"}),
)
if changed:
    out.update(primary_blocked=True, primary_after_cutover=None, exploratory_mixed_versions=None,
               primary_not_fully_confirmed=None)
print(json.dumps(out, indent=2, sort_keys=True))
"""


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This read-only command takes no arguments.")
    try:
        result = subprocess.run(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=8", "-o", "ClearAllForwardings=yes", "-o", "UpdateHostKeys=no",
             "MyProject", "cd /data/weiruiyang2024/starmind_hardgate_v3_probe && python3 -I -S -B -"],
            input=REMOTE.encode("ascii"), timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise SystemExit("Read-only check unavailable. No current result.") from None
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
