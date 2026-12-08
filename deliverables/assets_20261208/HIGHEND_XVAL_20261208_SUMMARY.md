# High-End Colab GPU Cross-Validation Summary (`A100 / G4 / H100`, 2026-12-08)

- Updated: `2026-12-08 10:34:46 +0800` | Status: `completed`
- CU Balance: `343.82 -> 343.82 CU` | Active Assignments End: `0`

## 1. High-End GPU Provisioning Probe

| GPU | Available | Hardware Name | VRAM (GB) | SM | Torch / Triton | Live Rate (CU/hr) | Note |
|---|:---:|---|---:|---:|---|---|---|
| `A100` | False | - | - | - | `-` | - | se.request,                              │ │   241 │   │   │   │   response=response,      |
| `G4` | False | - | - | - | `-` | - | onse.request,                              │ │   241 │   │   │   │   response=response,    |

## 2. Phase 1: Zero-Shot Cross-GPU Replay (`A30 Winners -> High-End GPUs`)

| Target GPU | Entry | Task | Pass | Speedup vs Eager | Ref ms | Cand ms | Roofline % | HG3.2 4-Dist |
|---|---|---|:---:|---:|---:|---:|---:|:---:|
