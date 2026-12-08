"""Build Experience v2 Condition-Gated 6-Card Snapshot from Frozen Phase C2 Snapshot.

Preserves the original frozen Phase C2 v1 snapshot (d619179e...) untouched and emits a new
Experience v2 copy (`phaseC2_snapshot_v2_condition_gated.json`) that:
  1) Eliminates unbounded blanket anti-splitting heuristics ("avoid splitting when outputs are abundant"),
  2) Adds explicit structured `preconditions` and `stop_conditions` fields with quantitative
     arithmetic / loop-depth / occupancy boundaries (e.g., `R / BLOCK_R <= 128` vs `R / BLOCK_R > 256`
     two-stage `Split-K` regime),
  3) Preserves full provenance (`sources`, `materials`, `references`, `observations`) and HardGate v3.1
     zero-fallback compliance.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

V1_DEFAULT = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe/runs/baseline1/hgv3_20261120_exp_on_reduction6_600k/L1_P53/learning/snapshot.json")
EXPECTED_V1_SHA256 = "d619179e4618070a48a8715ef4441a6bd532837e3714889b5a1e8068535c4e13"

V2_UPGRADES = {
    "strided-sum-split-regression": {
        "title": "Gate Split-K vs unsplit strided reduction by loop depth R / BLOCK_R",
        "summary": (
            "Prefer an unsplit coalesced strided reduction ONLY when per-program loop depth R / BLOCK_R <= 128. "
            "When R / BLOCK_R > 256 on a large-stride axis, abundant output parallelism alone does NOT hide serial "
            "memory-dependency latency: benchmark a bounded two-stage Split-K reduction (e.g., splits=16..32, "
            "BLOCK_R=16..32, BLOCK_C=128) against the unsplit baseline."
        ),
        "preconditions": [
            "Operator topology: associative value reduction (sum/mean/max/min) over a strided axis (reduction_stride > 1) where adjacent outputs expose contiguous memory accesses.",
            "Unsplit regime: per-program serial reduction steps R / BLOCK_R <= 128 AND output tiles output_elements / BLOCK_C >= 4 * num_SMs.",
            "Split-K regime: when R / BLOCK_R > 256 (for example R >= 2048 with BLOCK_R=8..32), allow and actively test two-stage Split-K (splits = min(32, cdiv(R, BLOCK_R))) to break long serial dependency chains and L2 cache thrashing.",
        ],
        "stop_conditions": [
            "Do NOT generalize the single 8-part CHUNK=512 regression in observations into a blanket rule to avoid splitting.",
            "Stop iterating on unsplit-only tile/cache tweaks and switch immediately to two-stage Split-K (FP32 partial buffer [splits, output_elements] + lightweight combine kernel) whenever R / BLOCK_R > 256 and unsplit full-forward latency fails to beat the PyTorch incumbent.",
            "When reduction_stride == 1 or output_elements <= 32, dispatch a contiguous row-reduction kernel (e.g., BLOCK_R up to 1024 with splits = min(32, cdiv(R, BLOCK_R))) instead of a 2D strided tile.",
        ],
        "body": (
            "For a reduction over a strided axis, map contiguous adjacent outputs across columns (BLOCK_C=128) and "
            "choose between unsplit and two-stage Split-K using quantitative loop-depth bounds rather than output count alone:\n\n"
            "1. Unsplit regime (R / BLOCK_R <= 128): a single kernel without partial buffers avoids extra global-memory "
            "writes and combine-launch overhead when each program executes a short reduction loop.\n\n"
            "2. Two-stage Split-K regime (R / BLOCK_R > 256, e.g., R=4096 with BLOCK_R=16..32): even with >500k output "
            "elements, an unsplit loop of 256..1024 strided iterations suffers dependent-load stalls and L2 thrashing. "
            "Partition the reduction across splits = min(32, cdiv(R, BLOCK_R)) on grid axis 1 (each split accumulates "
            "only cdiv(R, BLOCK_R * splits) chunks with BLOCK_R=16..32, BLOCK_C=128, num_warps=4, num_stages=2 into an "
            "FP32 buffer of shape [splits, output_elements]), followed by a fast 1D combine kernel over splits. When "
            "splits == 1 on small R, write directly to the final output with zero extra pass.\n\n"
            "3. Layout-complete dispatch: handle arbitrary positive tensor ranks/strides with 64-bit offsets and masks, "
            "and use a dedicated contiguous-axis row kernel when reduction_stride == 1 or output_elements <= 32."
        ),
    },
    "strided-mean-reduction-tile": {
        "title": "Bound BLOCK_R shrinkage by R / BLOCK_R; switch to Split-K on deep strided loops",
        "summary": (
            "Shrinking BLOCK_R lowers [BLOCK_R, BLOCK_O] register state when occupancy is starved, but pushing BLOCK_R "
            "down to 4..8 on R >= 2048 inflates serial loop iterations (R / BLOCK_R >= 512) and L2 traffic without "
            "beating torch.mean. When R / BLOCK_R > 256, pair moderate BLOCK_R=16..32 with two-stage Split-K."
        ),
        "preconditions": [
            "Operator topology: strided FP32 mean/sum reduction using a 2D [BLOCK_R, BLOCK_O] FP32 accumulator.",
            "Apply unsplit BLOCK_R shrinkage ONLY when NCU profile shows high register pressure (>96 regs/thread) or low occupancy (<25%) AND the resulting loop count remains R / BLOCK_R <= 256.",
            "When R >= 2048 (so BLOCK_R <= 8 forces >= 256..1024 serial loop steps), keep moderate BLOCK_R=16..32 and partition R across splits = min(32, cdiv(R, BLOCK_R)) via two-stage Split-K.",
        ],
        "stop_conditions": [
            "Never shrink BLOCK_R to 4 or 8 in an unsplit strided mean kernel on R >= 2048: 512..1024 dependent strided loop iterations cause severe L2 re-fetch amplification and still lose retention ABBA against torch.mean.",
            "If an unsplit strided mean candidate measures slower than or within 0.5% of torch.mean, do NOT spend remaining budget on minor addressing or cache-hint tweaks on the unsplit kernel; immediately test a two-stage Split-K kernel (stage 1 writes partial sums for splits > 1 or divides by R directly when splits == 1; stage 2 sums partials and divides by R).",
        ],
        "body": (
            "A 2D [BLOCK_R, BLOCK_O] FP32 accumulator trades register state against per-program serial loop depth "
            "(iters = cdiv(R, BLOCK_R * splits)):\n\n"
            "- In an unsplit kernel (splits = 1), shrinking BLOCK_R from 32 to 8 cut latency from 16.50 ms to 12.03 ms "
            "by relieving 207-register pressure, yet 512 serial iterations still trailed torch.mean (~10.9 ms) by ~10%. "
            "Shrinking further (e.g., BLOCK_R=4, 1024 serial iterations) remains stalled around ~11.0 ms with >2x L2 "
            "traffic amplification.\n\n"
            "- Whenever R / BLOCK_R > 256, break the serial loop with two-stage Split-K: choose BLOCK_R = next_power_of_2(min(R, 32)) "
            "for strided axes (or min(R, 1024) when reduction_stride == 1 or output_size <= 32), set splits = min(32, cdiv(R, BLOCK_R)), "
            "accumulate partial sums per split with 64-bit stride offsets and num_stages=2, and divide by R once in the "
            "combine kernel (or directly in stage 1 when splits == 1)."
        ),
    },
    "strided-max-small-tile-profile": {
        "title": "Check occupancy and R / BLOCK_R loop depth before tuning strided max",
        "summary": (
            "Profile register use and occupancy before copying small BLOCK_R=8 tiles to strided max. When occupancy is "
            "already healthy (>= 50%) yet unsplit latency trails torch.max under R / BLOCK_R > 256, pivot to two-stage "
            "Split-K rather than shrinking tiles further."
        ),
        "preconditions": [
            "Operator topology: strided FP32 max reduction requiring -inf identity padding and NaN propagation.",
            "Inspect NCU achieved occupancy, registers/thread, and long-scoreboard stalls before altering BLOCK_R.",
        ],
        "stop_conditions": [
            "If achieved occupancy is already >= 50% (e.g., 40 regs/thread, 74% occupancy at BO=128, BR=8) and the unsplit kernel still trails torch.max with R / BLOCK_R > 256, stop shrinking BLOCK_R.",
            "Switch to testing two-stage Split-K (each split reduces cdiv(R, BLOCK_R * splits) rows with NaN-preserving maximum, followed by a combine max over splits) or larger pipelined tiles.",
        ],
        "body": (
            "Tile adjacent contiguous outputs together and use profiling plus loop-depth arithmetic to pick the next step. "
            "In strided max on [128, 4096, 4095], BO=128, BR=8 already reached 74.4% occupancy (40 regs/thread) but "
            "executed 512 dependent loop iterations and remained 3.9% slower than torch.max (613 GB/s vs ~800+ GB/s ceiling).\n\n"
            "When occupancy is not the bottleneck and R / BLOCK_R > 256, long-scoreboard memory stalls dominate; test "
            "two-stage Split-K (splits = min(32, cdiv(R, BLOCK_R)), preserving -inf masks and NaN propagation in both "
            "partial and final stages) with 64-bit stride arithmetic across all valid dimensions and layouts."
        ),
    },
    "strided-argmax-coalesced-unsplit": {
        "title": "Unsplit coalesced value/index tile for strided argmax (high incumbent headroom)",
        "summary": (
            "For index-returning strided argmax where paired (value, int64_index) accumulators double state and "
            "torch.argmax runs slower (~13.5 ms), an unsplit BO=128, BR=8 kernel beats torch.argmax by ~18%. "
            "Do not assume this unsplit ceiling suffices for faster value-only incumbents."
        ),
        "preconditions": [
            "Operator topology: index-returning reduction (argmax) tracking paired FP32 values and int64 indices with lowest-index tie-breaking and NaN precedence.",
            "Applicable as a primary candidate when paired value+index scratch doubles intermediate traffic and the PyTorch index-reduction incumbent (~13.5 ms) provides >= 15% latency headroom.",
        ],
        "stop_conditions": [
            "Do NOT transfer the 'unsplit ~11.0 ms is fast enough' conclusion to value-only reductions (sum/mean/max/min) whose PyTorch incumbents already run at ~10.7-10.9 ms (~800 GB/s).",
            "For value-only reductions with R / BLOCK_R > 256 where ~11.0 ms loses ABBA to the incumbent, escalate to two-stage Split-K.",
        ],
        "body": (
            "Map contiguous adjacent outputs across columns (BO=128) with bounded [BR=8, BO=128] running values and "
            "indices when implementing strided argmax. Preserve exact tie and NaN semantics in both intra-lane loops "
            "and cross-lane reduction: prefer NaN over finite values, larger value otherwise, and smaller index on ties "
            "or dual NaNs; decode generic shapes/strides with 64-bit offsets and store int64 indices.\n\n"
            "Scope boundary: this unsplit kernel runs around ~11.0 ms, which beats torch.argmax (~13.5 ms) by ~18% "
            "because index tracking slows the reference, but ~11.0 ms is slower than value-only torch.sum/mean (~10.7-10.9 ms). "
            "Check incumbent latency and R / BLOCK_R loop depth before stopping at an unsplit design on value-only ops."
        ),
    },
    "strided-argmin-coalesced-unsplit": {
        "title": "Unsplit coalesced value/index tile for strided argmin (high incumbent headroom)",
        "summary": (
            "For index-returning strided argmin with paired (value, int64_index) state, unsplit BO=128, BR=8 reduced "
            "latency by 18.5% (~10.98 ms vs 13.47 ms torch.argmin). Guard transfer by incumbent speed and R / BLOCK_R."
        ),
        "preconditions": [
            "Operator topology: index-returning reduction (argmin) tracking paired FP32 values and int64 indices with +inf tail masks, first-index tie-breaking, and NaN precedence.",
            "Applicable when torch.argmin incumbent (~13.5 ms) leaves substantial margin above ~11.0 ms.",
        ],
        "stop_conditions": [
            "Do NOT use unsplit argmin's ~11.0 ms win to rule out Split-K on tighter value-only incumbents (sum/mean/max/min at ~10.7-10.9 ms) when R / BLOCK_R > 256.",
            "If argmin itself faces tiny output_elements (< num_SMs) and huge R, test Split-K carrying both partial values and int64 indices into the combine stage.",
        ],
        "body": (
            "Tile contiguous adjacent outputs across columns (BO=128, BR=8, 4 warps) with explicit 64-bit stride "
            "addressing for strided argmin. Maintain exact first-index and NaN semantics: replace only on strictly "
            "smaller finite values or first NaN, and break inter-lane ties toward smaller indices.\n\n"
            "Scope boundary: ~10.98 ms beats torch.argmin (~13.47 ms) due to reference index-tracking overhead, "
            "whereas value-only reductions (sum/mean) have faster ~10.7-10.9 ms references that require Split-K "
            "when R / BLOCK_R > 256."
        ),
    },
    "strided-min-large-tile-profile": {
        "title": "Avoid oversized [32, 128] unsplit accumulators; balance BLOCK_R with Split-K when R is large",
        "summary": (
            "In strided min, an unsplit [BR=32, BO=128] accumulator consumed 130 regs/thread (18.8% occupancy) and "
            "regressed by 6.2%. Avoid oversized unsplit 2D accumulators, and use Split-K when shrinking BR pushes R / BLOCK_R > 256."
        ),
        "preconditions": [
            "Operator topology: strided value-only min reduction (+inf identity, NaN propagation).",
            "Triggered when a 2D [BLOCK_R, BLOCK_O] accumulator exceeds ~64-96 registers/thread and drops occupancy below 25%, OR when R >= 2048.",
        ],
        "stop_conditions": [
            "Do NOT leave an unsplit [32, 128] high-register kernel unsplit, and do NOT merely shrink BR to 4..8 on R >= 2048 if R / BLOCK_R > 256 still trails torch.min.",
            "Test two-stage Split-K (splits = min(32, cdiv(R, BLOCK_R)) with BLOCK_R=16..32, BLOCK_C=128, num_stages=2) so each program runs few loop iterations without register spilling.",
        ],
        "body": (
            "Value-only reductions do not automatically win with unsplit tiles: on [128, 4096, 4095], unsplit BO=128, "
            "BR=32 suffered 130 regs/thread and 18.8% occupancy (14.38 ms vs 13.53 ms torch.min).\n\n"
            "When tuning value reductions with large R (R >= 2048): if large BR spills/starves occupancy while small BR "
            "creates R / BLOCK_R > 256 dependent loop steps, resolve the trade-off with two-stage Split-K "
            "(splits = min(32, cdiv(R, BLOCK_R)), moderate BLOCK_R=16..32, BLOCK_C=128, +inf tail masks, and NaN "
            "propagation in both partial and combine stages)."
        ),
    },
}


def build_v2_snapshot(v1_path: Path, out_path: Path) -> dict:
    raw_bytes = v1_path.read_bytes()
    v1_sha = hashlib.sha256(raw_bytes).hexdigest()
    if v1_sha != EXPECTED_V1_SHA256:
        raise ValueError(f"Expected frozen C2 v1 SHA256 {EXPECTED_V1_SHA256}, got {v1_sha}")

    snap = json.loads(raw_bytes.decode("utf-8"))
    v2 = copy.deepcopy(snap)
    v2["schema_variant"] = "experience_v2_condition_gated"
    v2["parent_snapshot_sha256"] = v1_sha

    if set(v2["cards"].keys()) != set(V2_UPGRADES.keys()):
        raise ValueError(f"Card ID mismatch: {set(v2['cards'].keys())} vs {set(V2_UPGRADES.keys())}")

    for cid, patch in V2_UPGRADES.items():
        card = v2["cards"][cid]
        card["version"] = int(card["version"]) + 1
        card["title"] = patch["title"]
        card["summary"] = patch["summary"]
        card["preconditions"] = patch["preconditions"]
        card["stop_conditions"] = patch["stop_conditions"]
        card["body"] = patch["body"]
        # Keep original measured observations and references intact for full auditability.

    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(v2, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(encoded, encoding="utf-8", newline="\n")
    v2_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"v1_sha256": v1_sha, "v2_sha256": v2_sha, "out_path": str(out_path), "card_count": len(v2["cards"])}


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else V1_DEFAULT
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("phaseC2_snapshot_v2_condition_gated.json")
    info = build_v2_snapshot(src, dst)
    print(json.dumps(info, indent=2))
