# Wave 3 Colab Overnight Multi-GPU (`L4` + `T4`) Multi-Model Validation Summary

- Updated: `2026-11-30 15:12:55 +0800` | Status: `completed` | Balance: `348.81 -> 344.07 CU` | Floor: `333.81 CU` | Active Assignments: `0`
- 5h GPT Quota Governor: `{'max_jobs_per_window': 2, 'window_hours': 5.15, 'active_window_starts': 1, 'next_window_slot_in_s': 0.0, 'cooldown_remaining_s': 0.0, 'last_reason': 'ok'}`

## 1. Historical Colab Anchors (`A30->L4/T4 Zero-Shot` & `L4 Native DeepSeek EXP=OFF`)

| Anchor | GPU | Task | Pass | Speedup | Roofline % |
|---|---|---|:---:|---:|---:|
| `A30->L4 Zero-Shot` | L4 | L1_P48 | True | 1.125125x | 81.93% |
| `L4 Native DeepSeek EXP=OFF` | L4 | L1_P48 | True | 1.167714x | 85.13% |
| `A30->T4 Zero-Shot` | T4 | L1_P48 | True | 1.143225x | 78.05% |
| `A30->L4 Zero-Shot` | L4 | L1_P51 | True | 1.117822x | 81.41% |
| `L4 Native DeepSeek EXP=OFF` | L4 | L1_P51 | True | 1.167785x | 85.14% |
| `A30->T4 Zero-Shot` | T4 | L1_P51 | True | 1.131424x | 73.02% |
| `A30->L4 Zero-Shot` | L4 | L2_P99 | True | 0.978161x | 28.75% |
| `A30->T4 Zero-Shot` | T4 | L2_P99 | True | 0.804693x | 35.65% |

## 2. Wave 3 Paired Runs (`EXP=OFF` vs `Experience v2.2 Pure-FP32 + Strict HG v3.2`)

| Job ID | GPU | Task | Model | Exp | Status | Prom | Tokens | Dyn Rescue | Warm Pass | Speedup | Roofline % | HG3.2 AST | 4-Dist 1e-4 | Elapsed |
|---|---|---|---|---|---|---:|---:|---:|:---:|---:|---:|:---:|:---:|---:|
| `c3_l4_gpt_p48_v22` | L4 | L1_P48 | auto/gpt-6.1-sol | on | completed | 0 | 1209291 | 1 | False | - | - | CLEAN | - | 2005.0s |
| `c3_l4_gpt_p48_off` | L4 | L1_P48 | auto/gpt-6.1-sol | off | completed | 0 | 1233180 | 0 | False | - | - | CLEAN | - | 2675.5s |
| `c3_l4_ds_p48_v22` | L4 | L1_P48 | deepseek-flash | on | completed | 1 | 4533974 | 2 | True | 1.0963x | 79.84% | CLEAN | 4/4 OK | 6061.3s |
| `c3_l4_ds_p51_v22` | L4 | L1_P51 | deepseek-flash | on | timeout | None | 4286802 | 2 | True | 1.1132x | 81.13% | CLEAN | 4/4 OK | 7202.5s |
| `c3_l4_ds_l2p99_v22` | L4 | L2_P99 | deepseek-flash | on | completed | 1 | 5049321 | 3 | True | 1.0043x | 30.28% | CLEAN | 4/4 OK | 5883.5s |
| `c3_l4_ds_l2p99_off` | L4 | L2_P99 | deepseek-flash | off | completed | 0 | 5001141 | 0 | False | - | - | CLEAN | - | 5270.9s |
| `c3_l4_gpt_p51_v22` | L4 | L1_P51 | auto/gpt-6.1-sol | on | completed | 1 | 1233289 | 1 | True | 1.0331x | 75.35% | CLEAN | 4/4 OK | 3423.9s |
| `c3_l4_gpt_p51_off` | L4 | L1_P51 | auto/gpt-6.1-sol | off | timeout | None | 818612 | 0 | True | 1.0502x | 76.56% | CLEAN | 4/4 OK | 3602.5s |
| `c3_t4_ds_p48_v22` | T4 | L1_P48 | deepseek-flash | on | completed | 0 | 4519529 | 6 | False | - | - | CLEAN | - | 4245.3s |
| `c3_t4_ds_p48_off` | T4 | L1_P48 | deepseek-flash | off | completed | 0 | 4116502 | 0 | False | - | - | CLEAN | - | 3477.6s |
| `c3_t4_ds_p51_v22` | T4 | L1_P51 | deepseek-flash | on | completed | 0 | 4225508 | 5 | False | - | - | CLEAN | - | 2618.4s |
| `c3_t4_ds_p51_off` | T4 | L1_P51 | deepseek-flash | off | completed | 0 | 4500577 | 0 | False | - | - | CLEAN | - | 2688.7s |
| `c3_t4_ds_l2p99_v22` | T4 | L2_P99 | deepseek-flash | on | completed | 0 | 5041791 | 6 | False | - | - | CLEAN | - | 2276.2s |
| `c3_t4_ds_l2p99_off` | T4 | L2_P99 | deepseek-flash | off | completed | 0 | 5064611 | 0 | False | - | - | CLEAN | - | 3061.2s |
