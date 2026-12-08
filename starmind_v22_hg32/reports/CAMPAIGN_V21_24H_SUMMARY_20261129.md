# Experience v2.1 + Multi-GPU 24-Hour Validation Campaign — Final Audit Summary

- Generated: `2026-11-29T06:49:15+0800`
- Frozen `hard_gate.py`: `230b87fc3d0d3319...`
- Frozen `evaluate.py`: `4f299c5db60a7e60...`

## 1. v2.1 Campaign Complete Matrix (36 Planned Runs across 13 Tasks, with A30 Roofline Efficiency)

| Wave | Job ID | Task | Bound | Arm | Eff EXP | Status | Tokens | 1st Prom | Prom | HG Rej | Univ-Final (Raw / Strip) | Speedup (Univ) | A30 Roofline % | yjx final-v2 |
|---|---|---|:---:|---|:---:|:---:|---:|---:|:---:|---:|:---:|---:|---:|---:|
| W1 | `v21_loto_p48` | L1_P48 | MEM | v21_full_loto | on | completed | 7.16M | 3.83M | 3 | 1 | PASS/PASS | **1.1176x** | **95.2%** | 1.1013x |
| W1 | `v21_loto_p51` | L1_P51 | MEM | v21_full_loto | on | completed | 7.10M | 2.52M | 2 | 3 | PASS/PASS | **1.3469x** | **92.0%** | 1.3207x |
| W1 | `v21_loto_p52` | L1_P52 | MEM | v21_full_loto | on | completed | 5.67M | 1.65M | 3 | 1 | PASS/PASS | **1.3747x** | **93.9%** | 1.3530x |
| W1 | `v21_abstain_p40` | L1_P40 | MEM | v21_zero_abstain | off | completed | 6.31M | 2.07M | 2 | 1 | PASS/PASS | **13.7636x** | **55.6%** | - |
| W1 | `v21_abstain_p88` | L1_P88 | MEM | v21_zero_abstain | off | completed | 2.96M | 1.05M | 3 | 0 | PASS/PASS | **8.9193x** | **88.9%** | - |
| W1 | `v21_abl_p48_advisory_only` | L1_P48 | MEM | abl_advisory_only | on | completed | 7.69M | 3.70M | 3 | 0 | PASS/PASS | **1.0872x** | **92.6%** | 1.0705x |
| W1 | `v21_abl_p51_phased_only` | L1_P51 | MEM | abl_phased_only | on | completed | 7.94M | 2.31M | 1 | 0 | PASS/PASS | **1.2485x** | **85.3%** | 1.2278x |
| W1 | `v21_pk_p51_oodsmoke` | L1_P51 | MEM | v21_pk_oodsmoke | on | completed | 9.39M | 5.08M | 2 | 0 | PASS/PASS | **1.2654x** | **86.1%** | 1.2454x |
| W2 | `v21_w2_p47_exp_off` | L1_P47 | MEM | exp_off | off | completed | 6.07M | 2.48M | 1 | 1 | PASS/PASS | **1.0656x** | **90.8%** | 1.0500x |
| W2 | `v21_w2_p47_v1_passive` | L1_P47 | MEM | v1_passive | on | completed | 6.40M | 4.58M | 3 | 2 | PASS/PASS | **1.1261x** | **95.9%** | 1.1087x |
| W2 | `v21_w2_p47_v21_loto` | L1_P47 | MEM | v21_loto | on | completed | 6.84M | 2.98M | 2 | 1 | PASS/PASS | **1.1290x** | **96.2%** | 1.1142x |
| W2 | `v21_w2_p53_exp_off` | L1_P53 | MEM | exp_off | off | completed | 6.61M | 3.61M | 3 | 3 | PASS/PASS | **1.3252x** | **89.8%** | 1.3032x |
| W2 | `v21_w2_p53_v1_passive` | L1_P53 | MEM | v1_passive | on | completed | 6.33M | 1.87M | 1 | 4 | PASS/PASS | **1.3953x** | **94.9%** | 1.3656x |
| W2 | `v21_w2_p53_v21_loto` | L1_P53 | MEM | v21_loto | on | completed | 8.51M | 5.63M | 2 | 2 | PASS/PASS | **1.3596x** | **92.4%** | 1.3330x |
| W2 | `v21_w2_p44_exp_off` | L1_P44 | MEM | exp_off | off | failed | 4.96M | - | 0 | 23 | - | **-** | **-** | - |
| W2 | `v21_w2_p44_v21` | L1_P44 | MEM | v21_routed | off | completed | 5.80M | - | 0 | 56 | FAIL/FAIL | **-** | **-** | - |
| W2 | `v21_w2_p98_exp_off` | L1_P98 | MEM | exp_off | off | completed | 6.27M | 2.21M | 2 | 2 | PASS/PASS | **5.7534x** | **94.8%** | - |
| W2 | `v21_w2_p98_v21` | L1_P98 | MEM | v21_routed | off | completed | 6.84M | 2.68M | 2 | 1 | PASS/PASS | **5.7969x** | **95.5%** | - |
| W2 | `v21_w2_p99_exp_off` | L1_P99 | MEM | exp_off | off | completed | - | - | 0 | 0 | FAIL/FAIL | **-** | **-** | - |
| W2 | `v21_w2_p99_v21` | L1_P99 | MEM | v21_routed | off | completed | - | - | 0 | 0 | FAIL/FAIL | **-** | **-** | - |
| W2 | `v21_w2_l2p14_exp_off` | L2_P14 | COMPUTE | exp_off | off | completed | 7.50M | - | 0 | 2 | FAIL/FAIL | **-** | **-** | - |
| W2 | `v21_w2_l2p14_v21` | L2_P14 | COMPUTE | v21_routed | off | completed | 7.70M | - | 0 | 4 | FAIL/FAIL | **-** | **-** | - |
| W2 | `v21_w2_l2p99_exp_off` | L2_P99 | COMPUTE | exp_off | off | completed | 8.18M | - | 0 | 3 | FAIL/FAIL | **-** | **-** | - |
| W2 | `v21_w2_l2p99_v21` | L2_P99 | COMPUTE | v21_routed | on | completed | 9.02M | 2.77M | 2 | 4 | PASS/PASS | **1.0492x** | **61.0%** | - |
| W2 | `v21_w2_p48_v21_loto_rep2` | L1_P48 | MEM | v21_loto_rep2 | on | completed | 10.09M | 3.06M | 2 | 2 | PASS/PASS | **1.0683x** | **91.0%** | 1.0527x |
| W2 | `v21_w2_p48_v21_loto_rep3` | L1_P48 | MEM | v21_loto_rep3 | on | completed | 10.02M | 6.56M | 1 | 1 | PASS/PASS | **1.1110x** | **94.6%** | 1.0937x |
| W2 | `v21_w2_p48_exp_off_rep2` | L1_P48 | MEM | exp_off_rep2 | off | completed | 4.57M | 1.21M | 3 | 1 | PASS/PASS | **1.0571x** | **90.0%** | 1.0448x |
| W2 | `v21_w2_p51_v21_loto_rep2` | L1_P51 | MEM | v21_loto_rep2 | on | completed | 9.22M | 6.43M | 2 | 1 | PASS/PASS | **1.3273x** | **90.5%** | 1.2929x |
| W2 | `v21_w2_p51_v21_loto_rep3` | L1_P51 | MEM | v21_loto_rep3 | on | completed | 8.21M | 4.78M | 1 | 1 | PASS/PASS | **1.3571x** | **92.5%** | 1.3274x |
| W2 | `v21_w2_p51_exp_off_rep2` | L1_P51 | MEM | exp_off_rep2 | off | completed | 10.03M | 5.32M | 3 | 8 | FAIL/FAIL | **-** | **-** | 1.0000x |
| W3 | `v21_w3_online_r1_p47` | L1_P47 | MEM | online_snowball_r1 | on | completed | 8.52M | 4.44M | 2 | 7 | PASS/PASS | **1.0482x** | **88.8%** | 1.0286x |
| W3 | `v21_w3_online_r2_p48` | L1_P48 | MEM | online_snowball_r2 | on | completed | 7.60M | 3.15M | 3 | 0 | PASS/PASS | **1.0948x** | **92.8%** | 1.0771x |
| W3 | `v21_w3_online_r3_p49` | L1_P49 | MEM | online_snowball_r3 | on | completed | 8.29M | 1.42M | 1 | 3 | PASS/PASS | **1.3261x** | **89.8%** | 1.2967x |
| W3 | `v21_w3_online_r4_p51` | L1_P51 | MEM | online_snowball_r4 | on | completed | 7.15M | 3.14M | 1 | 2 | PASS/PASS | **1.2873x** | **87.5%** | 1.2551x |
| W3 | `v21_w3_online_r5_p52` | L1_P52 | MEM | online_snowball_r5 | on | completed | 7.92M | 3.16M | 2 | 7 | PASS/PASS | **1.2960x** | **88.1%** | 1.2679x |
| W3 | `v21_w3_online_r6_p53` | L1_P53 | MEM | online_snowball_r6 | on | completed | 5.45M | 3.20M | 2 | 4 | PASS/PASS | **1.3204x** | **89.4%** | 1.2956x |

## 2. Wave 3 From-Scratch Online Snowball Growth (3-Gate Admission)

| Round | Task | Admitted | Merged | Rejected | Total Vetted Cards |
|:---:|---|---:|---:|---:|---:|
| R1 | L1_P47 | 4 | 0 | 0 | **4** |
| R2 | L1_P48 | 0 | 0 | 0 | **4** |
| R3 | L1_P49 | 8 | 0 | 1 | **9** |
| R4 | L1_P51 | 0 | 0 | 0 | **9** |
| R5 | L1_P52 | 6 | 0 | 0 | **12** |
| R6 | L1_P53 | 5 | 0 | 0 | **14** |

## 3. Reused Clean Baselines from Phase 1 + Phase 2 Marathon (Same 10M/3ep Contract, with A30 Roofline %)

| Phase | Job ID | Task | Bound | Tokens | 1st Prom | Prom | final-v2 Speedup | A30 Roofline % |
|---|---|---|:---:|---:|---:|:---:|---:|---:|
| P1 | `pilot_ab1_p48_poisoned86_passive` | L1_P48 | MEM | 7.36M | 2.85M | 3 | 1.1136x | **93.7%** |
| P1 | `pilot_ab1_p48_cleaned46_passive` | L1_P48 | MEM | 6.13M | 1.86M | 2 | 1.1084x | **93.2%** |
| P1 | `pilot_ab2_p51_cleaned46_passive` | L1_P51 | MEM | 10.04M | 6.78M | 1 | 1.3267x | **90.2%** |
| P1 | `pilot_ab2_p51_cleaned46_active2` | L1_P51 | MEM | 8.39M | 4.13M | 3 | 1.2287x | **83.5%** |
| P1 | `pilot_ab3_p48_c2v1_unbounded` | L1_P48 | MEM | 6.08M | 2.02M | 3 | 1.0988x | **92.4%** |
| P1 | `pilot_ab3_p48_c2v2_condgated` | L1_P48 | MEM | 5.69M | 1.83M | 3 | 1.0488x | **88.2%** |
| P1 | `pilot_base_p48_exp_off` | L1_P48 | MEM | 7.28M | 4.07M | 2 | 1.0657x | **89.7%** |
| P1 | `pilot_base_p51_exp_off` | L1_P51 | MEM | 6.27M | 2.74M | 2 | 1.0000x | **-** |
| P1 | `pilot_xfamily_p40_exp_off` | L1_P40 | MEM | 7.03M | 3.08M | 3 | FAIL | **-** |
| P1 | `pilot_xfamily_p40_cleaned46_active2` | L1_P40 | MEM | 6.98M | 1.90M | 1 | 13.0577x | **52.7%** |
| P2 | `v2_loto_p48` | L1_P48 | MEM | 4.71M | 1.85M | 3 | 1.0499x | **88.3%** |
| P2 | `v2_loto_p49` | L1_P49 | MEM | 8.65M | 5.16M | 3 | 1.3614x | **91.9%** |
| P2 | `v2_loto_p51` | L1_P51 | MEM | 7.96M | 4.66M | 3 | 1.2714x | **86.4%** |
| P2 | `v2_loto_p52` | L1_P52 | MEM | 9.69M | 4.60M | 2 | 1.3043x | **88.6%** |
| P2 | `v2_base_p52_exp_off` | L1_P52 | MEM | 6.48M | 2.65M | 2 | 1.2784x | **86.8%** |
| P2 | `v2_abstain_p40_loto` | L1_P40 | MEM | 6.26M | 1.96M | 1 | 13.2201x | **53.3%** |
| P2 | `v2_abstain_p88_off` | L1_P88 | MEM | 5.21M | 1.49M | 1 | FAIL | **-** |
| P2 | `v2_abstain_p88_v2` | L1_P88 | MEM | 6.44M | 4.08M | 3 | FAIL | **-** |
| P2 | `v2_same_lib_pk_p48` | L1_P48 | MEM | 6.74M | 2.61M | 3 | 1.0897x | **91.5%** |
| P2 | `v2_same_lib_pk_p51` | L1_P51 | MEM | 8.74M | 3.11M | 3 | 1.0000x | **-** |
