# Starmind Experience Mechanism Design (`v2.0 -> v2.1 -> v2.2`)

This document specifies the architecture, failure fixes, hardware-parametric representation, dynamic event-driven rescue mechanism, 3-gate admission pipeline, and runtime contract of the **Experience v2.2** system.

---

## 1. Why Naive Experience Accumulation Regressed (`v1` / Legacy) & How `v2` Solves It

| Failure Mode in Naive Experience (`v1`) | Mechanism Solution in `v2.1` & `v2.2` |
|---|---|
| **Cross-family negative transfer** (e.g., injecting 1D reduction tiling into LayerNorm / Softmax / GEMM / KLDiv / Pooling) | **AST & Family-Gated Routing + Zero-Prior Abstain**: Only inject cards whose `op_families` overlap the target kernel's static operator signature (`L1_P40`, `L1_P44`, `L1_P88`, `L1_P98` receive **0** Ep1 banners when no family match exists). |
| **Hardcoded single-GPU magic numbers** (e.g., `SM=56`, `24 MiB L2` failing on Ada L4 `SM=58, L2=48 MiB` or Turing T4 `SM=40, L2=4 MiB`) | **Hardware Scope Separation (`arch_scope`) + Parametric Instantiation**: Stripped hardcoded constants via Gate 2 (`PARAMETRIC_VOCAB_RE`) and dynamically appended target GPU `SM`, `L2_MIB`, `HBM_GBPS`, `FP32_TFLOPS`, `AI_RIDGE`, `MAX_SMEM_KIB`, `VEC_FP32` via `render_card_for_hw()`. |
| **Static-only Ep1 anchoring** (preventing exploration of better parallelisms across Episode 2–3) | **Phased Hybrid Routing**: Advisory Ep1 Top-3 injection -> Ep2/3 Unanchored Ceiling-Break (`extension.ts` injects Ep2/3 banner + unlocks filtered library). |
| **Idle cards vs live blockers** (failing AST / TorchDispatch / OOD / NCU plateau mid-episode without targeted help) | **`v2.2` Event-Driven Symptom/Bottleneck Dynamic Rescue**: Compact `<12 KB` 4-bucket playbook (`pi-state/v22_playbook.json`) triggered reactively by `message_end` `toolResult` matching inside Pi `extension.ts`. |
| **Poisoned INT8 shortcut leakage** (GEMM cards recommending 1-limb/2-limb `int8` mantissa smuggling on FP32 tasks) | **Pure-FP32 Bank Purification + Gate 3 Anti-INT8 Filter**: `INT8_EMULATION_RE` purges all `int8`/`uint8`/`imma`/`two-limb` cards at bank build & runtime admission (`experience_v22_bank_fp32_clean.json`, 64 cards). |

---

## 2. Architecture Overview

```text
+-----------------------------------------------------------------------------+
| Offline / Post-Run: High-SNR Slim Distiller (experience_v2_v22.py)           |
|   Run Artifacts (<12KB digest) --> DeepSeek/GPT --> Gate 1 -> Gate 2 -> Gate 3|
|                                                         |                   |
|                                      Atomic Bank (experience_v22_bank_*)    |
+---------------------------------------------------------+-------------------+
                                                          |
                               prepare_v22_routed_run(loto=True, hw_scope=...)
                                                          v
              +-------------------------------------------+-------------------+
              | Per-Run Snapshot (stripped v2_meta, HW-rendered)              |
              |   + Ep1 Top-3 Advisory Inject (or Abstain if 0 family match)  |
              |   + Compact 4-Bucket Playbook (v22_playbook.json < 12 KB)     |
              +-------------------------------------------+-------------------+
                                                          |
                                   bwrap sandbox + baseline/pi/extension.ts
                                                          v
+-----------------------------------------------------------------------------+
| Online Episode Loop (`v22_adaptive`)                                        |
|  - Ep1: Advisory inject (if matched) or clean abstain                       |
|  - Ep2/3: Phased unanchored ceiling-break + full filtered snapshot access   |
|  - Live `message_end` Hook: fires `v22_dynamic_inject` ONCE per bucket on:  |
|      1) hardgate_static_reject       ("static_hard_gate_rejected", ...)     |
|      2) hardgate_dispatch_guard_reject ("original_guard_failed", ...)       |
|      3) noncontig_or_ood_failure     ("noncontig_layout_failed", OOD, ...)  |
|      4) perf_plateau_bottleneck      (NCU profile / >=2 fails / <1% gain)   |
+-----------------------------------------------------------------------------+
```

---

## 3. Core Components

### 3.1 Bank Schema & Hardware Parametric Rendering (`experience/experience_v2_v22.py`)
- Supported `V22_HW_SPECS` targets:
  - `nvidia/ampere/a30`: `SM=56, HBM=933 GB/s, FP32=10.32 TFLOPS, L2=24 MiB, SMEM=164 KiB`
  - `nvidia/ada/l4`: `SM=58, HBM=300 GB/s, FP32=30.3 TFLOPS, L2=48 MiB, SMEM=100 KiB`
  - `nvidia/turing/t4`: `SM=40, HBM=320 GB/s, FP32=8.1 TFLOPS, L2=4 MiB, SMEM=64 KiB`
  - `nvidia/ampere/a100`: `SM=108, HBM=1935 GB/s, FP32=19.5 TFLOPS, L2=40 MiB`
  - `nvidia/hopper/h100`, `nvidia/blackwell/g4`
- `hw_constants_summary(hw_scope)` computes `AI_RIDGE = round(FP32_TFLOPS * 1000 / HBM_GBPS, 1)` and `VEC_FP32 = vec_bytes // 4`.
- `render_card_for_hw(card, hw_scope)` appends a deterministic 2-line `[Target GPU Parametric Instantiation]` footer at routing time, keeping base bank cards portable across architectures.

### 3.2 Routing & Zero-Prior Abstain (`prepare_v22_routed_run`)
1. Reads source bank (`experience_v22_bank_fp32_clean.json`, 64 clean FP32 cards).
2. Calls `_select_v22_op_cards(raw_cards, task_id, hw_scope, loto=True, top_k=3)`:
   - For base AST-indexed tasks (`L1_P47/48/49/51/52/53` etc.), attempts `experience_v2_router.prepare_routed_snapshot_for_run`; otherwise uses deterministic `v22_family_gated` scoring across `V22_TASK_FAMILIES`.
   - Enforces **Leave-One-Task-Out (`loto=True`)**: excludes every card whose `v2_meta.source_tasks` contains `task_id`.
   - Filters strictly by `hw["inherit_scopes"]`.
   - Prevents strided-reduction leakage into pooling / normalization / pure-GEMM epilogue tasks.
3. If `len(selected_ids) == 0`, sets `abstain_ep1 = True` (0 speculative Ep1 cards injected) while keeping `effective_exp_mode = "on"` and generating `v22_playbook.json` so dynamic symptom/bottleneck rescue remains armed in all episodes.
4. Strips non-schema `v2_meta` before writing `*_v22_snapshot.json` for `baseline/experience/schema.py` compatibility.

### 3.3 Dynamic Symptom / Bottleneck Rescue (`patches/baseline_pi_extension_v22.patch`)
- Playbook path resolution inside bubblewrap (`bwrap`):
  1. `STARMIND_EXP_V22_PLAYBOOK_JSON` (inline JSON string), OR
  2. `$PI_CODING_AGENT_DIR/v22_playbook.json` (materialized directly into `<task_dir>/pi-state/v22_playbook.json`, bind-mounted inside the sandbox).
- `pi.on("message_end")` monitors `toolResult` payloads and queues each bucket at most once per episode session (`v22InjectedBuckets` Set):
  - `hardgate_static_reject` on `static_hard_gate_rejected|pytorch_call|tensor_fallback`
  - `hardgate_dispatch_guard_reject` on `original_guard_failed|runtime_dispatch_guard_rejected|Forbidden ATen`
  - `noncontig_or_ood_failure` on `noncontig_layout_failed|candidate_ood_smoke_failed|CompilationError|illegal memory access`
  - `perf_plateau_bottleneck` on NCU profile (`"operation": "profile"` / `weighted_sol_pct` / `dominant_bound`), `>= 2` consecutive eval correctness failures, or `>= 2` consecutive passing evals failing to beat best latency by `> 1%`.
- `pi.on("context")` drains `v22PendingRescues` into the next model prompt turn and logs `{"event": "v22_dynamic_inject", ...}` to `experience-usage.jsonl`.

### 3.4 3-Gate Admission & Pure-FP32 Bank Purification (`validate_and_admit_v22_cards`, `build_fp32_clean_v22_bank`)
- **Gate 1 (Trajectory Admission)**: Any `technique` candidate requires `promotions >= 1 and ood_smoke_passed == True`.
- **Gate 2 (Hardware-Parametric Vocabulary)**: Strips GPU-specific clock/wattage/device noise (`_strip_hardware_noise`) and enforces parametric vocabulary (`SM`, `L2`, `HBM`, `SMEM`, `VEC`, `AI`, `RIDGE`, `tile`, `BLOCK_`).
- **Gate 3 (Anti-INT8, Anti-Fallback & Deduplication)**:
  - Rejects `gate3_contains_int8_quant_or_emulation` on `INT8_EMULATION_RE` (`int8|uint8|qint8|quint8|imma|two[-_ ]?limb|tl.int8|torch.int8`).
  - Rejects `gate3_contains_forbidden_fallback` (`torch.argmax(`, `F.linear(`, `@triton.autotune`, `tl.int8`, etc.).
  - Deduplicates via title-token Jaccard similarity `>= 0.65` within matching `(role, op_families)`.
- **Bank Purification (`build_fp32_clean_v22_bank`)**: Purged 3 cards from the 67-card bank (`exact-int8-tensor-core-fp32-emulation`, `int8-two-limb-fp32-emulation`, `hardgate-ieee-no-fallback-pitfalls`) -> **`64` pure-FP32 cards** in `experience/bank/experience_v22_bank_fp32_clean.json`.

---

## 4. Environment Variable Contract

| Env Var | Values / Purpose |
|---|---|
| `STARMIND_SEED_EXPERIENCE_SNAPSHOT` | Path to LOTO & HW-rendered JSON snapshot (`*_v22_snapshot.json`) |
| `STARMIND_EXP_ROUTING_MODE` | `v21_phased_hybrid` or `v22_adaptive` |
| `STARMIND_EXP_ACTIVE_INJECT_IDS` | Comma-separated Ep1 card IDs (omitted on Ep1 Abstain) |
| `STARMIND_EXP_V22_PLAYBOOK_JSON` | Inline compact `v2.2_playbook` JSON (also materialized at `pi-state/v22_playbook.json`) |
| `STARMIND_EXP_GUARDRAIL_STYLE` | `advisory` (non-blocking stop conditions, avoids over-constraining Ep2–3 search) |
| `STARMIND_PROMO_OOD_SMOKE` | `1` to enforce `strict_universal_final_eval.py --mode ood-smoke` on promotion |
