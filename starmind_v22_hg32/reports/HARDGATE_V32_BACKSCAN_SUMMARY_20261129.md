# HardGate v3.2 Adversarial FP32 Backscan Summary (`v2.1` + `v2.2` Passing Winners)

- Generated: `2026-11-29 14:43:48 +0800`
- Total Scanned: **51** | Strict HG3.2 Compliant (`0 active AST int8 + 4/4 @1e-4`): **41 / 51**
- AST Active INT8/IMMA Rejections (`5`): `['v22_c1_l2p99_rep1', 'v22_c1_l2p99_rep2', 'v22_c2_gpt61_l2p99_v22', 'v22_qa_l2p53_harvest', 'v22_qa_l2p64_harvest']`
- Adversarial `1e-4` Failures (`9`): `['v21_w2_p47_exp_off', 'v21_w2_p47_v1_passive', 'v21_w2_p47_v21_loto', 'v21_w3_online_r1_p47', 'v22_c1_l2p99_rep1', 'v22_c1_l2p99_rep2', 'v22_c2_gpt61_l2p99_v22', 'v22_c4_p47_v22', 'v22_qa_l2p53_harvest']`

| Campaign | Job ID | Task | Reported Speedup | AST v3.2 | `canon_rand` max | `randn` max | `outlier_500` max | `sharp_5x` max | HG3.2 Status |
|---|---|---|---:|:---:|---:|---:|---:|---:|:---:|
| v2.1 | `v21_abl_p48_advisory_only` | L1_P48 | 1.0872x | PASS | 3.58e-07 (OK) | 4.10e-08 (OK) | 2.10e-09 (OK) | 2.09e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_abl_p51_phased_only` | L1_P51 | 1.2485x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_abstain_p40` | L1_P40 | 13.7636x | PASS | 3.93e-06 (OK) | 8.11e-06 (OK) | 1.92e-04 (OK) | 9.06e-06 (OK) | **CLEAN FP32** |
| v2.1 | `v21_abstain_p88` | L1_P88 | 8.9193x | PASS | 1.19e-07 (OK) | 4.77e-07 (OK) | 2.24e-08 (OK) | 4.77e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_loto_p48` | L1_P48 | 1.1176x | PASS | 2.98e-07 (OK) | 4.66e-08 (OK) | 2.10e-09 (OK) | 2.01e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_loto_p51` | L1_P51 | 1.3469x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_loto_p52` | L1_P52 | 1.3747x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_pk_p51_oodsmoke` | L1_P51 | 1.2654x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_l2p99_v21` | L2_P99 | 1.0492x | PASS | 7.15e-07 (OK) | 4.60e-09 (OK) | 5.68e-08 (OK) | 2.22e-06 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p47_exp_off` | L1_P47 | 1.0656x | PASS | 1.22e-03 (OK) | 1.68e-04 (OK) | 7.63e-06 (OK) | 8.62e-04 (FAIL) | **FLAGGED** |
| v2.1 | `v21_w2_p47_v1_passive` | L1_P47 | 1.1261x | PASS | 7.32e-04 (OK) | 9.16e-05 (OK) | 4.77e-06 (OK) | 4.88e-04 (FAIL) | **FLAGGED** |
| v2.1 | `v21_w2_p47_v21_loto` | L1_P47 | 1.1290x | PASS | 2.32e-03 (OK) | 1.98e-04 (OK) | 1.14e-05 (OK) | 9.77e-04 (FAIL) | **FLAGGED** |
| v2.1 | `v21_w2_p48_exp_off_rep2` | L1_P48 | 1.0571x | PASS | 2.38e-07 (OK) | 2.61e-08 (OK) | 1.40e-09 (OK) | 1.64e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p48_v21_loto_rep2` | L1_P48 | 1.0683x | PASS | 3.58e-07 (OK) | 4.47e-08 (OK) | 2.33e-09 (OK) | 2.53e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p48_v21_loto_rep3` | L1_P48 | 1.1110x | PASS | 5.36e-07 (OK) | 7.17e-08 (OK) | 3.73e-09 (OK) | 3.28e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p51_v21_loto_rep2` | L1_P51 | 1.3273x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p51_v21_loto_rep3` | L1_P51 | 1.3571x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p53_exp_off` | L1_P53 | 1.3252x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p53_v1_passive` | L1_P53 | 1.3953x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p53_v21_loto` | L1_P53 | 1.3596x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p98_exp_off` | L1_P98 | 5.7534x | PASS | 3.35e-08 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w2_p98_v21` | L1_P98 | 5.7969x | PASS | 2.98e-08 (OK) | 5.96e-08 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w3_online_r1_p47` | L1_P47 | 1.0482x | PASS | 9.77e-04 (OK) | 9.16e-05 (OK) | 5.72e-06 (OK) | 4.88e-04 (FAIL) | **FLAGGED** |
| v2.1 | `v21_w3_online_r2_p48` | L1_P48 | 1.0948x | PASS | 5.36e-07 (OK) | 7.17e-08 (OK) | 3.73e-09 (OK) | 3.28e-07 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w3_online_r3_p49` | L1_P49 | 1.3261x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w3_online_r4_p51` | L1_P51 | 1.2873x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w3_online_r5_p52` | L1_P52 | 1.2960x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.1 | `v21_w3_online_r6_p53` | L1_P53 | 1.3204x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c1_l2p99_rep1` | L2_P99 | 13.7742x | REJECT(7) | 2.18e-05 (OK) | 2.88e-05 (OK) | 1.83e-04 (FAIL) | 1.64e-02 (FAIL) | **FLAGGED** |
| v2.2 | `v22_c1_l2p99_rep2` | L2_P99 | 15.1089x | REJECT(5) | 2.19e-05 (OK) | 2.96e-05 (OK) | 1.83e-04 (FAIL) | 1.64e-02 (FAIL) | **FLAGGED** |
| v2.2 | `v22_c1_p53_rep1` | L1_P53 | 1.3693x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c1_p53_rep2` | L1_P53 | 1.3223x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c2_gpt61_l2p99_v22` | L2_P99 | 4.0314x | REJECT(10) | 9.54e-07 (OK) | 5.86e-07 (OK) | 5.98e-05 (OK) | 4.23e-04 (FAIL) | **FLAGGED** |
| v2.2 | `v22_c2_gpt61_p40_v22` | L1_P40 | 13.8103x | PASS | 3.81e-06 (OK) | 8.11e-06 (OK) | 1.94e-04 (OK) | 8.58e-06 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c2_gpt61_p48_v22` | L1_P48 | 1.0427x | PASS | 1.79e-07 (OK) | 2.24e-08 (OK) | 9.31e-10 (OK) | 8.94e-08 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c2_gpt61_p51_v22` | L1_P51 | 1.2662x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c3_p48_v22_rep1` | L1_P48 | 1.1221x | PASS | 2.09e-07 (OK) | 2.98e-08 (OK) | 1.40e-09 (OK) | 1.34e-07 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c3_p48_v22_rep2` | L1_P48 | 1.0668x | PASS | 1.79e-07 (OK) | 2.24e-08 (OK) | 1.16e-09 (OK) | 1.19e-07 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c3_p51_v22_rep1` | L1_P51 | 1.1382x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c3_p51_v22_rep2` | L1_P51 | 1.3394x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c4_p47_v22` | L1_P47 | 1.0768x | PASS | 9.77e-04 (OK) | 1.07e-04 (OK) | 5.72e-06 (OK) | 5.49e-04 (FAIL) | **FLAGGED** |
| v2.2 | `v22_c4_p52_v22` | L1_P52 | 1.3408x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_c4_p98_v22` | L1_P98 | 5.7312x | PASS | 5.59e-08 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 9.54e-07 (OK) | **CLEAN FP32** |
| v2.2 | `v22_qa_l2p12_harvest` | L2_P12 | 1.0340x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_qa_l2p53_harvest` | L2_P53 | 2.8404x | REJECT(12) | 1.75e-05 (OK) | 9.26e-05 (OK) | 7.23e-03 (FAIL) | 5.14e-04 (FAIL) | **FLAGGED** |
| v2.2 | `v22_qa_l2p64_harvest` | L2_P64 | 4.7409x | REJECT(10) | 7.82e-05 (OK) | 1.91e-06 (OK) | 4.22e-04 (OK) | 3.35e-04 (OK) | **FLAGGED** |
| v2.2 | `v22_qa_l2p86_harvest` | L2_P86 | 1.0037x | PASS | 1.19e-07 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
| v2.2 | `v22_qb_gpt61_l2p99_off` | L2_P99 | 1.0216x | PASS | 8.34e-07 (OK) | 4.66e-10 (OK) | 8.15e-10 (OK) | 1.19e-07 (OK) | **CLEAN FP32** |
| v2.2 | `v22_qb_gpt61_p40_off` | L1_P40 | 14.0511x | PASS | 3.93e-06 (OK) | 8.11e-06 (OK) | 1.94e-04 (OK) | 9.06e-06 (OK) | **CLEAN FP32** |
| v2.2 | `v22_qb_gpt61_p48_off` | L1_P48 | 1.0516x | PASS | 1.19e-07 (OK) | 1.68e-08 (OK) | 8.15e-10 (OK) | 7.45e-08 (OK) | **CLEAN FP32** |
| v2.2 | `v22_qb_gpt61_p51_off` | L1_P51 | 1.1587x | PASS | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | 0.00e+00 (OK) | **CLEAN FP32** |
