# Experience v2.2 Overnight Multi-GPU Validation — Final Audit Summary

- Generated: `2026-11-29T11:48:48+0800`
- Frozen `hard_gate.py`: `230b87fc3d0d3319...`
- Frozen `evaluate.py`: `4f299c5db60a7e60...`

| Queue | Job ID | Task | Model | Arm | Status | Tokens | 1st Prom | Prom | HG Rej | Dyn Rescue | Univ-Final (Raw/Strip) | Speedup | A30 Roofline % |
|---|---|---|---|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|---:|---:|
| QA | `v22_qa_l2p53_harvest` | L2_P53 | deepseek-flash | qa_l2_harvest | completed | 9.64M | 4.57M | 3 | 5 | 0 | PASS/PASS | **2.8404x** | **166.0%** |
| QA | `v22_qa_l2p64_harvest` | L2_P64 | deepseek-flash | qa_l2_harvest | completed | 10.01M | 4.20M | 2 | 7 | 0 | PASS/PASS | **4.7409x** | **274.7%** |
| QA | `v22_qa_l2p86_harvest` | L2_P86 | deepseek-flash | qa_l2_harvest | completed | 6.51M | 3.18M | 3 | 4 | 0 | PASS/PASS | **1.0037x** | **58.6%** |
| QA | `v22_qa_l2p12_harvest` | L2_P12 | deepseek-flash | qa_l2_harvest | completed | 7.92M | 3.45M | 2 | 3 | 0 | PASS/PASS | **1.0340x** | **60.4%** |
| QB | `v22_qb_gpt61_p48_off` | L1_P48 | auto/gpt-6.1-sol | gpt61_exp_off | completed | 1.51M | 0.77M | 1 | 0 | 0 | PASS/PASS | **1.0516x** | **89.1%** |
| QB | `v22_qb_gpt61_p51_off` | L1_P51 | auto/gpt-6.1-sol | gpt61_exp_off | completed | 1.53M | 0.77M | 2 | 0 | 0 | PASS/PASS | **1.1587x** | **78.9%** |
| QB | `v22_qb_gpt61_l2p99_off` | L2_P99 | auto/gpt-6.1-sol | gpt61_exp_off | completed | 1.51M | 1.49M | 1 | 1 | 0 | PASS/PASS | **1.0216x** | **59.5%** |
| QB | `v22_qb_gpt61_p40_off` | L1_P40 | auto/gpt-6.1-sol | gpt61_exp_off | completed | 1.29M | 0.36M | 3 | 0 | 0 | PASS/PASS | **14.0511x** | **56.8%** |
| QC1 | `v22_c1_p44_rep1` | L1_P44 | deepseek-flash | v22_adaptive_loto | completed | 9.14M | - | 0 | 42 | 7 (runtime_dispatch_guard_rejected,ncu_profile_bottleneck) | FAIL/FAIL | **-** | **-** |
| QC1 | `v22_c1_p44_rep2` | L1_P44 | deepseek-flash | v22_adaptive_loto | completed | 7.30M | - | 0 | 23 | 6 (runtime_dispatch_guard_rejected,noncontig_or_ood_failure) | FAIL/FAIL | **-** | **-** |
| QC1 | `v22_c1_p53_rep1` | L1_P53 | deepseek-flash | v22_adaptive_loto | completed | 8.56M | 4.01M | 3 | 2 | 4 (static_hard_gate_rejected,noncontig_or_ood_failure) | PASS/PASS | **1.3693x** | **93.0%** |
| QC1 | `v22_c1_p53_rep2` | L1_P53 | deepseek-flash | v22_adaptive_loto | completed | 7.34M | 1.61M | 1 | 1 | 4 (static_hard_gate_rejected,ncu_profile_bottleneck) | PASS/PASS | **1.3223x** | **89.6%** |
| QC1 | `v22_c1_l2p99_rep1` | L2_P99 | deepseek-flash | v22_adaptive_loto | completed | 10.05M | 5.82M | 2 | 3 | 1 (static_hard_gate_rejected) | PASS/PASS | **13.7742x** | **801.3%** |
| QC1 | `v22_c1_l2p99_rep2` | L2_P99 | deepseek-flash | v22_adaptive_loto | completed | 8.72M | 5.10M | 2 | 3 | 4 (static_hard_gate_rejected,consecutive_eval_failures) | PASS/PASS | **15.1089x** | **879.3%** |
| QC1 | `v22_c1_l2p14_rep1` | L2_P14 | deepseek-flash | v22_adaptive_loto | completed | 7.12M | - | 0 | 5 | 6 (static_hard_gate_rejected,consecutive_eval_failures) | FAIL/FAIL | **-** | **-** |
| QC1 | `v22_c1_l2p14_rep2` | L2_P14 | deepseek-flash | v22_adaptive_loto | completed | 7.39M | - | 0 | 7 | 6 (static_hard_gate_rejected,consecutive_eval_failures) | FAIL/FAIL | **-** | **-** |
| QC2 | `v22_c2_gpt61_p48_v22` | L1_P48 | auto/gpt-6.1-sol | gpt61_v22_loto | completed | 1.55M | 0.66M | 1 | 0 | 2 (noncontig_or_ood_failure,ncu_profile_bottleneck) | PASS/PASS | **1.0427x** | **88.3%** |
| QC2 | `v22_c2_gpt61_p51_v22` | L1_P51 | auto/gpt-6.1-sol | gpt61_v22_loto | completed | 1.51M | 1.06M | 1 | 0 | 3 (noncontig_or_ood_failure,ncu_profile_bottleneck) | PASS/PASS | **1.2662x** | **86.3%** |
| QC2 | `v22_c2_gpt61_l2p99_v22` | L2_P99 | auto/gpt-6.1-sol | gpt61_v22_loto | completed | 1.54M | 1.54M | 1 | 1 | 2 (static_hard_gate_rejected,noncontig_or_ood_failure) | PASS/PASS | **4.0314x** | **234.5%** |
| QC2 | `v22_c2_gpt61_p40_v22` | L1_P40 | auto/gpt-6.1-sol | gpt61_v22_loto | completed | 1.54M | 0.75M | 2 | 0 | 3 (noncontig_or_ood_failure,noncontig_or_ood_failure) | PASS/PASS | **13.8103x** | **55.8%** |
| QC3 | `v22_c3_p48_v22_rep1` | L1_P48 | deepseek-flash | v22_adaptive_loto | completed | 7.41M | 2.06M | 3 | 0 | 1 (ncu_profile_bottleneck) | PASS/PASS | **1.1221x** | **95.6%** |
| QC3 | `v22_c3_p48_v22_rep2` | L1_P48 | deepseek-flash | v22_adaptive_loto | completed | 7.85M | 4.29M | 3 | 2 | 5 (static_hard_gate_rejected,noncontig_or_ood_failure) | PASS/PASS | **1.0668x** | **90.3%** |
| QC3 | `v22_c3_p51_v22_rep1` | L1_P51 | deepseek-flash | v22_adaptive_loto | completed | 10.05M | 9.03M | 1 | 5 | 7 (static_hard_gate_rejected,noncontig_or_ood_failure) | PASS/PASS | **1.1382x** | **77.8%** |
| QC3 | `v22_c3_p51_v22_rep2` | L1_P51 | deepseek-flash | v22_adaptive_loto | completed | 10.01M | 6.49M | 2 | 0 | 3 (ncu_profile_bottleneck,noncontig_or_ood_failure) | PASS/PASS | **1.3394x** | **91.3%** |
| QC4 | `v22_c4_p98_v22` | L1_P98 | deepseek-flash | v22_adaptive_loto | completed | 7.43M | 3.66M | 1 | 1 | 5 (static_hard_gate_rejected,ncu_profile_bottleneck) | PASS/PASS | **5.7312x** | **94.4%** |
| QC4 | `v22_c4_p99_v22` | L1_P99 | deepseek-flash | v22_adaptive_loto | completed | 5.57M | 2.18M | 2 | 0 | 1 (ncu_profile_bottleneck) | FAIL/FAIL | **-** | **-** |
| QC4 | `v22_c4_p47_v22` | L1_P47 | deepseek-flash | v22_adaptive_loto | completed | 7.80M | 3.09M | 3 | 3 | 4 (static_hard_gate_rejected,ncu_profile_bottleneck) | PASS/PASS | **1.0768x** | **91.7%** |
| QC4 | `v22_c4_p52_v22` | L1_P52 | deepseek-flash | v22_adaptive_loto | completed | 9.89M | 2.78M | 3 | 0 | 5 (noncontig_or_ood_failure,ncu_profile_bottleneck) | PASS/PASS | **1.3408x** | **91.4%** |

## 2. Hard-Bone Head-to-Head (`EXP=OFF` vs `v2.1` vs `v2.2`)

- **L1_P44**: `EXP=OFF` (prom=0, sp=FAIL) | `v2.1` (prom=0, sp=FAIL) | `v2.2` (v22_c1_p44_rep1: prom=0, sp=FAIL; v22_c1_p44_rep2: prom=0, sp=FAIL)
- **L1_P53**: `EXP=OFF` (prom=3, sp=1.3252x) | `v2.1` (prom=2, sp=1.3596x) | `v2.2` (v22_c1_p53_rep1: prom=3, sp=1.3693x; v22_c1_p53_rep2: prom=1, sp=1.3223x)
- **L2_P99**: `EXP=OFF` (prom=0, sp=FAIL) | `v2.1` (prom=2, sp=1.0492x) | `v2.2` (v22_c1_l2p99_rep1: prom=2, sp=13.7742x; v22_c1_l2p99_rep2: prom=2, sp=15.1089x)
- **L2_P14**: `EXP=OFF` (prom=0, sp=FAIL) | `v2.1` (prom=0, sp=FAIL) | `v2.2` (v22_c1_l2p14_rep1: prom=0, sp=FAIL; v22_c1_l2p14_rep2: prom=0, sp=FAIL)
