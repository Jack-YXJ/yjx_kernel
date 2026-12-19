"""Offline KB250 interview exercise. Python 3.10+, no external dependencies."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "offline_snapshot.json").read_text(encoding="utf-8"))
SNAP = DATA["snapshot"]
ROWS = SNAP["rows"]
OBS = DATA["observations"]


def main():
    print("Snapshot (UTC)", SNAP["captured_at"])
    print("Terminals", len(ROWS), "/", SNAP["planned"], Counter(r["classification"] for r in ROWS))
    print("Agent attempts with outcome", Counter(x["status"] for x in OBS.values()))
    groups = defaultdict(dict)
    for r in ROWS:
        if r["id"] in OBS and r["rep"] == r["stage"] == 1:
            groups[r["task_id"]][r["arm"]] = r
    counts = Counter()
    for tid, group in sorted(groups.items()):
        if len(group) != 2:
            continue
        w, e = group["WIKI_STATIC"], group["WIKI_PLUS_EVO"]
        reasons = {r["classification"] for r in (w, e) if r["classification"] != "eligible"}
        reasons.update(w["flags"] + e["flags"])
        reasons.update(k + "_mismatch" for k in ("wave", "seed", "token_budget", "episodes", "gate_profile")
                       if w[k] != e[k])
        if reasons:
            print("  Excluded", tid, sorted(reasons))
            continue
        key = {(False, False): "neither", (True, True): "both",
               (True, False): "static_only", (False, True): "evo_only"}[w["fast"], e["fast"]]
        counts[key] += 1
        assert SNAP["exploratory_mixed_versions"]["tasks"][tid] == key
    n = sum(counts.values())
    assert n == SNAP["exploratory_mixed_versions"]["n"]
    print("Exploratory only", n, counts)
    if n:
        print("  E minus W (pp)", round(100 * (counts["evo_only"] - counts["static_only"]) / n, 3))
    print("Primary", SNAP["primary_after_cutover"])
    for version in (None, "v2.5_hardened"):
        eps = Counter(status for r in ROWS if r["id"] in OBS and r["protocol_version"] == version
                      for status in OBS[r["id"]]["step_status"])
        print("Episode status", version or "unlabelled", sum(eps.values()), eps)
    static = DATA["static_routing"]
    cards = static["by_card"]
    hits = Counter(cid for task in static["by_task"].values() for cid in task["top2"])
    assert all(hits[cid] == card["top2_for"] for cid, card in cards.items())
    print("Wiki total / eligible / top-2", len(cards), sum(c["eligible_for"] > 0 for c in cards.values()), len(hits))
    print("Tasks by number of recommendations", Counter(len(x["top2"]) for x in static["by_task"].values()))
    print("Most selected", hits.most_common(3))
    print("Exposure: observed IDs, not causal use")
    for r in ROWS:
        x = r["exposure"]
        if x and any(x.values()):
            print(" ", r["id"], x, r["flags"])
    for arm in ("WIKI_STATIC", "WIKI_PLUS_EVO"):
        entry = OBS["L2_P80__" + arm]
        print("P80 old verdict", arm, entry["speedup"], "JIT-only launches", entry["launches"])
    wave = HERE.parent / "waveA_3arm_ablation_20261208/waveA_gpu0_unified_with_compile_20261208.json"
    data = json.loads(wave.read_text(encoding="utf-8"))
    by_task = next(v for v in data.values() if isinstance(v, dict) and "L1_P88" in v)
    for tid, arm in (("L1_P88", "V22_LOTO"), ("L2_P99", "FLAT_LOTO")):
        t = by_task[tid]
        candidate = t["candidates"][arm]["median_ms"]
        print(tid, arm, "vs eager", round(t["eager"]["median_ms"]/candidate, 4),
              "vs compile", round(t["torch_compile_default"]["median_ms"]/candidate, 4))
        spec = t["roofline_spec_1440"]
        if tid == "L1_P88":
            print("  estimated GB/s", round(spec["min_bytes_gb"] * 1000 / candidate, 2))
        else:
            print("  estimated TFLOP/s", round(spec["flops_g"] / candidate, 2))
    # Verify P99's numerically stable merge of two partial softmax summaries.
    a, b = [1000.0, 999.0], [1001.0, 998.0]
    def summary(xs):
        m = max(xs)
        return m, sum(math.exp(x-m) for x in xs)
    ma, sa = summary(a)
    mb, sb = summary(b)
    m = max(ma, mb)
    s = sa * math.exp(ma-m) + sb * math.exp(mb-m)
    assert math.isclose(s, summary(a+b)[1], rel_tol=1e-12)
    print("P99 merge", m, round(s, 6), "OK")


if __name__ == "__main__":
    main()
