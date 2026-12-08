# Server-Only Round 2 Closure Summary (`L2_P99` Clean FP32 + `L1_P44` Fixed-Shield)

- Generated: `2026-11-29T16:25:31+0800` | HardGate: `v3.2 anti-INT8`

| Job ID | Task | Arm | Status | Tokens | 1st Prom | Prom | Dyn Rescue | Univ-Final | Speedup | A30 Roofline % | HG3.2 Clean FP32 |
|---|---|---|:---:|---:|---:|:---:|:---:|:---:|---:|---:|:---:|
| `r2_l2p99_v22_fp32_rep1` | L2_P99 | v22_fp32_clean_loto | completed | 8.15M | 8.15M | 1 | 6 | PASS/PASS | **1.0120x** | 58.9% | **CLEAN** |
| `r2_l2p99_v22_fp32_rep2` | L2_P99 | v22_fp32_clean_loto | completed | 10.01M | 4.17M | 2 | 6 | PASS/PASS | **1.0425x** | 60.7% | **CLEAN** |
| `r2_p44_v22_rep1` | L1_P44 | v22_fp32_clean_loto | completed | 9.03M | 5.10M | 1 | 4 | PASS/PASS | **6.6535x** | 82.5% | **CLEAN** |
| `r2_p44_v22_rep2` | L1_P44 | v22_fp32_clean_loto | completed | 6.90M | 2.25M | 1 | 4 | PASS/PASS | **5.9779x** | 74.2% | **CLEAN** |
| `r2_p44_v21_routed` | L1_P44 | v21_routed_fixedmem | completed | 7.95M | 4.47M | 3 | 0 | PASS/PASS | **6.9030x** | 85.6% | **CLEAN** |
| `r2_p44_exp_off` | L1_P44 | exp_off_fixedmem | completed | 5.96M | 2.02M | 2 | 0 | PASS/PASS | **7.1353x** | 88.5% | **CLEAN** |
