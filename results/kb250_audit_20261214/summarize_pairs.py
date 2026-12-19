"""Recount a kb250_readonly_check JSON snapshot. Standard library, offline, no writes."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

FIELDS = ("both", "static_only", "evo_only", "neither")


def counts(tasks):
    c = Counter(tasks.values())
    n = len(tasks)
    return {**{k: c[k] for k in FIELDS}, "n": n,
            "delta_pp": round(100 * (c["evo_only"] - c["static_only"]) / n, 3) if n else None}


def validate(group):
    tasks = group["tasks"]
    if not all(re.fullmatch(r"L[123]_P[0-9]+", tid) and v in FIELDS for tid, v in tasks.items()):
        raise ValueError("unknown task or outcome")
    for key, value in counts(tasks).items():
        if group[key] != value:
            raise ValueError(f"task counts disagree with {key}")
    return tasks


def summarize(report):
    if (report.get("primary_blocked") is not False or report.get("file_pins_ok") is not True
            or report.get("manifest_changed_during_read") is not False):
        raise ValueError("unverified or blocked sample")
    if not (report["records"] == sum(report["classes"].values()) == sum(report["terminal_statuses"].values())):
        raise ValueError("inconsistent terminal counts")
    primary = validate(report["primary_after_cutover"])
    exploratory = validate(report["exploratory_mixed_versions"])
    if not primary.items() <= exploratory.items():
        raise ValueError("primary outcomes disagree with mixed version table")
    partial = set(report["primary_not_fully_confirmed"])
    if not partial <= primary.keys():
        raise ValueError("receipt exclusions outside primary sample")
    return {
        "primary": counts(primary),
        "confirmed": counts({t: v for t, v in primary.items() if t not in partial}),
        **{level: counts({t: v for t, v in primary.items() if t.startswith(level + "_")})
           for level in ("L1", "L2", "L3")},
        "mixed": counts(exploratory),
    }


def main():
    if len(sys.argv) > 2:
        raise SystemExit("Usage: summarize_pairs.py [sample.json]  (default: stdin)")
    try:
        raw = Path(sys.argv[1]).read_bytes() if len(sys.argv) == 2 else sys.stdin.buffer.read()
        data = json.loads(raw.decode("utf-8-sig"))
        rows = summarize(data)
        print("Snapshot", data["checked_at"], "| task recount only, mixed overlaps primary")
        print("sample      both W-only E-only neither   n    W/n    E/n    E-W(pp)")
        for label, row in rows.items():
            b, w, e, f = (row[k] for k in FIELDS)
            n = row["n"]
            rates = f"{b+w:3}/{n:<3} {b+e:3}/{n:<3} {row['delta_pp']:+8.3f}" if n else "  NA      NA       NA"
            print(f"{label:11} {b:4} {w:6} {e:6} {f:7} {n:3} {rates}")
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"Cannot use this sample: {exc}") from None


if __name__ == "__main__":
    main()
