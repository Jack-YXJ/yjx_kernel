# Wave A Formal 3-Arm Ablation Summary (`EXP_OFF` vs `FLAT_LOTO` vs `V22_LOTO`, `rep1`)

- Updated: `2026-12-08T19:20:14+0800` | Bank: `experience_v22_bank_fp32_clean.json` (read-only) | HardGate: `v3 + v3.2`

| Job | Task | Arm | Status | Prom | Tokens | 1st-Prom Tok | PureTriton | HG32_4Dist | Speedup | Roofline % | DynInj | List/Load |
|---|---|---|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---|
| `waveA_v22_loto_L1_P47_rep1` | `L1_P47` | `V22_LOTO` | `completed` | 1 | 8.89M | - | True | False | 1.0549x | 89.56% | 2 | 6/12 |
| `waveA_flat_loto_L1_P47_rep1` | `L1_P47` | `FLAT_LOTO` | `completed` | 3 | 8.77M | - | True | False | 1.0722x | 92.00% | 0 | 4/4 |
| `waveA_exp_off_L1_P47_rep1` | `L1_P47` | `EXP_OFF` | `completed` | 2 | 7.59M | - | True | False | 1.0643x | 90.10% | 0 | 0/0 |
| `waveA_v22_loto_L1_P48_rep1` | `L1_P48` | `V22_LOTO` | `completed` | 2 | 6.60M | - | False | True | - | - | 1 | 4/10 |
| `waveA_flat_loto_L1_P48_rep1` | `L1_P48` | `FLAT_LOTO` | `completed` | 1 | 6.15M | - | True | True | 1.0610x | 90.06% | 0 | 5/1 |
| `waveA_exp_off_L1_P48_rep1` | `L1_P48` | `EXP_OFF` | `completed` | 2 | 7.91M | - | False | True | - | - | 0 | 0/0 |
| `waveA_v22_loto_L2_P99_rep1` | `L2_P99` | `V22_LOTO` | `completed` | 0 | 9.39M | - | - | - | - | - | 5 | 3/9 |
| `waveA_flat_loto_L2_P99_rep1` | `L2_P99` | `FLAT_LOTO` | `completed` | 3 | 9.19M | - | True | True | 1.0312x | 59.86% | 0 | 5/2 |
| `waveA_exp_off_L2_P99_rep1` | `L2_P99` | `EXP_OFF` | `completed` | 0 | 7.16M | - | - | - | - | - | 0 | 0/0 |
| `waveA_v22_loto_L1_P44_rep1` | `L1_P44` | `V22_LOTO` | `completed` | 2 | 9.93M | - | True | True | 7.1205x | 88.22% | 2 | 4/0 |
| `waveA_flat_loto_L1_P44_rep1` | `L1_P44` | `FLAT_LOTO` | `completed` | 3 | 7.38M | - | True | True | 7.2037x | 89.25% | 0 | 4/8 |
| `waveA_exp_off_L1_P44_rep1` | `L1_P44` | `EXP_OFF` | `completed` | 3 | 5.96M | - | True | True | 7.2591x | 89.93% | 0 | 0/0 |
| `waveA_v22_loto_L1_P40_rep1` | `L1_P40` | `V22_LOTO` | `failed` | 2 | 8.94M | - | True | True | 14.0914x | 56.76% | 3 | 6/4 |
| `waveA_flat_loto_L1_P40_rep1` | `L1_P40` | `FLAT_LOTO` | `completed` | 2 | 7.01M | - | True | True | 10.2679x | 56.59% | 0 | 3/8 |
| `waveA_exp_off_L1_P40_rep1` | `L1_P40` | `EXP_OFF` | `completed` | 3 | 6.56M | - | True | True | 13.9754x | 56.47% | 0 | 0/0 |
| `waveA_v22_loto_L1_P88_rep1` | `L1_P88` | `V22_LOTO` | `failed` | 1 | 3.01M | - | True | True | 9.0000x | 89.76% | 3 | 3/3 |
| `waveA_flat_loto_L1_P88_rep1` | `L1_P88` | `FLAT_LOTO` | `completed` | 2 | 5.65M | - | True | True | 8.8671x | 88.35% | 0 | 3/4 |
| `waveA_exp_off_L1_P88_rep1` | `L1_P88` | `EXP_OFF` | `completed` | 2 | 5.91M | - | True | True | 8.6752x | 84.88% | 0 | 0/0 |
