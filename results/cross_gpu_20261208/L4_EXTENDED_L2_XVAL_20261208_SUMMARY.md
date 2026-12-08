# Extended Cross-GPU Validation Summary (`A30 -> Ada L4`: 3 L2 Compute-Fusion Tasks + Pooling + KLDiv)

- Updated: `2026-12-08 10:55:48 +0800` | Status: `completed` | GPU: `NVIDIA L4`
- Balance: `343.82 -> 343.3 CU` | Spent: `0.52 CU` | Active End: `0`

| Entry | Task | A30 Clean Speedup | L4 Zero-Shot Pass | L4 Speedup vs Eager | L4 Ref ms | L4 Cand ms | L4 Roofline % | HG3.2 4-Dist | Delta vs A30 |
|---|---|---:|:---:|---:|---:|---:|---:|:---:|---|
| `L2_P12_qa_fp32` | `L2_P12` | `1.0340x` | True | **1.0608x** | 15.819 | 14.912 | 30.42% | 4/4 OK | +0.0269x |
| `L2_P86_qa_fp32` | `L2_P86` | `1.0037x` | True | **1.0374x** | 14.237 | 13.723 | 33.05% | 4/4 OK | +0.0338x |
| `L2_P99_r2_v22_r2` | `L2_P99` | `1.0425x` | True | **0.8679x** | 14.335 | 16.517 | 27.46% | FAIL | -0.1746x |
| `L2_P99_r2_v22_r1` | `L2_P99` | `1.0120x` | True | **0.9909x** | 14.570 | 14.704 | 30.85% | 4/4 OK | -0.0211x |
| `L2_P99_gpt61_off` | `L2_P99` | `1.0216x` | True | **0.8783x** | 14.258 | 16.233 | 27.94% | 4/4 OK | -0.1433x |
| `L1_P44_r2_v21` | `L1_P44` | `6.9030x` | True | **1.2990x** | 24.186 | 18.619 | 76.89% | 4/4 OK | -5.6041x |
| `L1_P44_r2_v22` | `L1_P44` | `6.6535x` | True | **1.3177x** | 24.620 | 18.683 | 76.63% | 4/4 OK | -5.3358x |
| `L1_P98_v22` | `L1_P98` | `5.7312x` | True | **5.9127x** | 50.513 | 8.543 | 83.79% | 4/4 OK | +0.1815x |
| `L1_P98_v21` | `L1_P98` | `5.7969x` | True | **5.8241x** | 50.511 | 8.673 | 82.54% | 4/4 OK | +0.0271x |
