# Colab Round 2 Closure Summary (`T4` 9/9 Zero-Shot + Paired `L4 v2.2`)

- Generated: `2026-11-29 16:33:47 +0800` | Final Balance: `176.06 CU` | Active Assignments: `0`
- T4 9/9 Zero-Shot: `{'cu_spent': 0.3, 'passed': 8, 'total': 9}`

## 1. L4 Paired Results (`A30->L4 Zero-Shot` vs `L4 Native EXP=OFF` vs `L4 + Experience v2.2 [nvidia/ada/l4]`)

| Arm / Job | Task | Model | Prom | Tokens | Dyn Rescue | L4 Pass | Speedup | L4 Roofline % | HG3.2 AST |
|---|---|---|:---:|---:|:---:|:---:|---:|---:|:---:|
| `A30->L4 Zero-Shot` | L1_P48 | 0-LLM | - | 0 | 0 | True | **1.125125x** | 81.93% | CLEAN |
| `L4 Native EXP=OFF` | L1_P48 | deepseek-flash | 1 | 5682101 | 0 | True | **1.167714x** | 85.13% | CLEAN |
| `A30->L4 Zero-Shot` | L1_P51 | 0-LLM | - | 0 | 0 | True | **1.117822x** | 81.41% | CLEAN |
| `L4 Native EXP=OFF` | L1_P51 | deepseek-flash | 2 | 5616832 | 0 | True | **1.167785x** | 85.14% | CLEAN |
| `l4_pair_p48_v22` | L1_P48 | auto/gpt-6.1-sol | None | 1327938 | 1 | - | **-** | - | - |
