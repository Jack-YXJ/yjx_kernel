# Starmind Experience v2.2 & HardGate v3.2 Modular Bundle (`2026-11-29`)

Self-contained release package bundling the **Experience v2.1 / v2.2** adaptive routing & dynamic rescue mechanism, **HardGate v3 + v3.2** anti-INT8/anti-fallback purity stack, **Cross-GPU (`A30 / Ada L4 / Turing T4`)** benchmarking harness, **minimal unified patches**, **CPU unit tests**, and **all audited campaign reports**.

> **Frozen Core Guarantee**: Zero modifications to `baseline/kernelbench/hard_gate.py` (`230b87fc...`) or `baseline/kernelbench/evaluate.py` (`4f299c5d...`). See `patches/FROZEN_SHA256.txt`.

---

## 1. Directory Layout

```text
starmind_v22_hg32/
├── README.md                              # Quickstart, integration & env-var guide
├── EXPERIENCE_MECHANISM_DESIGN.md         # Full architecture of Experience v2.1 -> v2.2
├── HARDGATE_V3_V32_SPEC.md                # Full spec of HardGate v3 & v3.2 anti-INT8
├── FINAL_RESEARCH_REPORT_20261129.md      # Final publication-grade quantitative report
├── MANIFEST.sha256                        # File-by-file SHA-256 integrity manifest
├── experience/
│   ├── bank/experience_v22_bank_fp32_clean.json  # 64 purified FP32 cards (INT8 purged)
│   ├── experience_v2_router.py            # Base v2 AST family router & HW profiles
│   ├── experience_v2_v21.py               # v2.1 Phased Hybrid + Abstain + 3-Gate Admission
│   ├── experience_v2_v22.py               # v2.2 Dynamic Playbook + HW Parametric Render + Gate 3 Anti-INT8
│   ├── build_experience_v2_snapshot.py    # Snapshot builder helper
│   ├── patch_v21_seams.py                 # v2.1 runtime seam patcher
│   └── patch_v22_seams.py                 # v2.2 Pi extension & models seam patcher
├── hardgate/
│   ├── frozen_baseline_hard_gate_v3.py    # Reference copy of frozen hard_gate.py (230b87fc...)
│   ├── hard_gate_v32.py                   # v3.2 active-call AST + 4-dist adversarial FP32 stress
│   ├── patch_hg_v32_seam.py               # Opt-in STARMIND_HG_V32_ANTI_QUANT=1 seam patcher
│   ├── strict_universal_final_eval.py     # Layer-2 DispatchGuard + OOD/NonContig strict auditor
│   └── apply_starmind_hard_gate_v3.py     # Full v3 deployment script
├── cross_gpu/
│   ├── colab_pi_backend.py                # Remote Colab Pi execution backend (timeout-safe)
│   ├── colab_cross_gpu_bench.py           # Subprocess-isolated Zero-Shot + Roofline harness (L4/T4)
│   ├── run_colab_r2_closure.py            # Round 2 Colab closure runner (timeout-hardened)
│   └── run_colab_v3_overnight_suite.py    # Wave 3 multi-GPU (L4+T4) 5h-GPT-governed overnight orchestrator
├── patches/
│   ├── FROZEN_SHA256.txt
│   ├── baseline_execution_hg32.patch      # +3 lines in baseline/execution.py
│   └── baseline_pi_extension_v22.patch    # v22_adaptive + dynamic message_end hooks
├── reports/                               # Audited JSON/MD evidence across v2.1, v2.2, HG3.2, R2 & Wave 3 Colab
└── tests/
    └── test_starmind_v22_hg32.py          # Standalone 0-GPU CPU unit test suite
```

---

## 2. Quick Integration into a Starmind Checkout

1. **Apply the Pi Extension & Execution Hook Patches** (idempotent via Python patchers, or `patch -p0`):
   ```bash
   python experience/patch_v22_seams.py
   python hardgate/patch_hg_v32_seam.py
   ```
   Verify frozen checksums remain identical to `patches/FROZEN_SHA256.txt`.

2. **Route a Task & Materialize `v22_playbook.json`** before launching `baseline.run`:
   ```python
   from pathlib import Path
   import experience_v2_v22 as ev22

   routed = ev22.prepare_v22_routed_run(
       Path("experience/bank/experience_v22_bank_fp32_clean.json"),
       task_id="L2_P99",
       run_id="demo_l2p99",
       hw_scope="nvidia/ampere/a30",   # or "nvidia/ada/l4", "nvidia/turing/t4", etc.
       loto=True,
       top_k=3,
       advisory=True,
   )
   ```
   Also write `routed["playbook_json"]` to `<run_dir>/<task_id>/pi-state/v22_playbook.json` so bubblewrap (`bwrap`) containers can always read it from `$PI_CODING_AGENT_DIR/v22_playbook.json`.

3. **Required Runtime Environment Variables**:
   - `STARMIND_HG_GATE_MODE=v3`
   - `STARMIND_HG_V32_ANTI_QUANT=1` (enables Layer-1 v3.2 AST rejection of INT8 casts/allocs & integer `tl.dot`)
   - `STARMIND_EXP_ROUTING_MODE=v22_adaptive`
   - `STARMIND_SEED_EXPERIENCE_SNAPSHOT=<routed["snapshot_path"]>`
   - `STARMIND_EXP_V22_PLAYBOOK_JSON=<routed["playbook_json"]>`
   - `STARMIND_EXP_ACTIVE_INJECT_IDS=<comma-joined inject_ids>` (omit if Ep1 abstained)
   - `STARMIND_EXP_GUARDRAIL_STYLE=advisory`
   - `STARMIND_PROMO_OOD_SMOKE=1`

4. **Strict Post-Run 0-Token Audit (on target GPU)**:
   ```bash
   python hardgate/strict_universal_final_eval.py --reference <ref.py> --candidate <kernel.py> --task-id <TID> --mode final --strip-template --output final.json
   python -c "from pathlib import Path; import hard_gate_v32 as hg; print(hg.run_adversarial_precision_stress(Path('<ref.py>'), Path('<kernel.py>'), '<TID>'))"
   ```

---

## 3. Standalone CPU Verification

Run from anywhere (requires Python 3.10+, zero GPU or remote server required):
```bash
python tests/test_starmind_v22_hg32.py
```
