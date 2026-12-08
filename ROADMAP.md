# yjx_kernel — 全量要求追踪与下一阶段演进路线图（ROADMAP）

> **更新时间**：`2026-12-09`  
> **对标母本**：最初课题定义 [`docs/04-背景与术语.md`](docs/04-背景与术语.md) × 最初 35 项硬要求验收合同 [`reviews/requirements-review.md`](reviews/requirements-review.md) × 11 月因果诊断 [`results/causal_diagnosis_20261110/causal_transfer_report_20261110.md`](results/causal_diagnosis_20261110/causal_transfer_report_20261110.md)  
> **核心原则**：**每一条原始要求都有明确的「当前状态 + 仓库内一手证据路径 + 真实缺口 + 对应下一阶段里程碑」**，绝不把部分达成写满，也不遗漏任何已经完成的实证成果。

---

## 一、最初科研目的与总览进度

本项目的最初目的（见 [`docs/04-背景与术语.md`](docs/04-背景与术语.md)）：
1. **核心命题**：验证 LLM 在跨任务持续优化 GPU Triton Kernel 时，通过沉淀、筛选、检索与注入结构化经验，能否在**严格防泄漏（LOTO / 冻结留出）与严格防作弊（纯 FP32 / 禁 ATen 回退）**下，真实提升后续未见任务的**正确率、加速比（同时对标 PyTorch Eager 与 `torch.compile`）并压缩单位成功成本**。
2. **演进脉络**：
   * **Phase 0（2026-10–11-12）**：搭建 Harness / Memory 固定长度协议，完成 72-Run Matrix-v1；[`causal_transfer_report_20261110.md`](results/causal_diagnosis_20261110/causal_transfer_report_20261110.md) 诚实诊断出早期方案因「空池/缺失败卡/C3 选卡重合」导致因果无法分离。
   * **Phase 1–2（2026-11-25–12-06）**：重构 **HardGate v3 + v3.2**（抓出 `5/5` INT8 假加速）与 **Experience v2.1 → v2.2**（硬件参数化渲染 + 3-Gate 净卡 + 4 桶动态救援 + 远域主动留白），在 A30 达成 `90%–96.2%` Roofline、`L2_P99` 纯 FP32 胜 cuBLAS 与 Wave 3 零经验自举（`-68%` 首晋升 Token）。
   * **Phase 3–5（2026-12-07–12-08）**：补齐 **四代 GPU 2×2 架构解耦（V100S / T4 / A30 / L4）**、完成 **Wave A `18/18` 三臂消融**、**空闲单卡 `6/6` 全胜 `torch.compile (Inductor)`**、**实锤 A30 `930 vs 1440 MHz` 锁频根因** 及 **GPT-6.2-Sol 独立对抗源码审计**。

**35 项原始硬要求总体达成统计**：
* `✅ 已闭环（22 / 35）`：`R01, R04, R05, R06, R10, R11, R12, R13, R14, R16, R17, R18, R19, R21, R22, R23, R29, R30, R31, R32, R33, R34`
* `🟡 部分达成、存在明确缺口（10 / 35）`：`R02, R03, R07, R15, R20, R24, R25, R26, R28, R35`
* `🔲 尚未在新底座上完整补齐（3 / 35）`：`R08, R09, R27`（集中在多随机顺序 × 精确等长 C3 × Bootstrap 统计置信区间）

---

## 二、最初 35 项硬要求（`R01`–`R35`）逐条映射与路线指向

### 1. 系统底座与任务集（`R01`–`R03`）

| 编号 | 原始要求摘要 | 当前状态 | 仓库内一手证据路径 | 当前缺口 / 路线指向 |
|---|---|---|---|---|
| **R01** | 可复现 agent harness（Atrex/AKA 适配、固定上游 revision、完整命令与日志） | ✅ 已闭环 | [`starmind_v22_hg32/README.md`](starmind_v22_hg32/README.md) · [`starmind_v22_hg32/patches/FROZEN_SHA256.txt`](starmind_v22_hg32/patches/FROZEN_SHA256.txt) · [`scripts/starmind_v22_20261208/`](scripts/starmind_v22_20261208/) | 已完全可复现；见 **M1** 升级至 v2.3 |
| **R02** | 固定任务清单与训练/留出划分（原目标 L1 8–12 / L2 6–10） | 🟡 部分达成 | [`starmind_v22_hg32/FINAL_RESEARCH_REPORT_20261129.md`](starmind_v22_hg32/FINAL_RESEARCH_REPORT_20261129.md) · [`results/waveA_3arm_ablation_20261208/WAVE_A_3ARM_SUMMARY.md`](results/waveA_3arm_ablation_20261208/WAVE_A_3ARM_SUMMARY.md) | 当前 L1 已覆盖 10 题（`P40/44/47/48/49/51/52/53/88/98`），L2 实测 5 题（`P12/53/64/86/99`），Wave A 聚焦 6 代表题 → **M4** 扩齐 L2 6–10 题正式留出表 |
| **R03** | 多家族覆盖（同家族未见 / 新 shape / 新家族远域分别报告） | 🟡 部分达成 | [`deliverables/assets_20261208/fig2_a30_ceiling_and_abstain.png`](deliverables/assets_20261208/fig2_a30_ceiling_and_abstain.png) · [`starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md`](starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md) | 同家族归约（6 题）与远域家族（4 题）均已分列报告；「同算子新 shape」独立变体表待 **M3** 补齐 |

### 2. 对照条件与消融设计（`R04`–`R11`）

| 编号 | 原始要求摘要 | 当前状态 | 仓库内一手证据路径 | 当前缺口 / 路线指向 |
|---|---|---|---|---|
| **R04** | C0 无跨任务经验独立基线（不继承对话/经验缓存） | ✅ 已闭环 | [`results/waveA_3arm_ablation_20261208/waveA_3arm_manifest.json`](results/waveA_3arm_ablation_20261208/waveA_3arm_manifest.json)（`EXP_OFF` 组 6/6 完结）· [`starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md`](starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md) | 已闭环 |
| **R05** | C1 只迁移成功经验（3-Gate 净卡准入、排除失败污染） | ✅ 已闭环 | [`starmind_v22_hg32/experience/bank/experience_v22_bank_fp32_clean.json`](starmind_v22_hg32/experience/bank/experience_v22_bank_fp32_clean.json)（64 张净卡）· `FLAT_LOTO`（Wave A 6/6 PureTriton） | 已闭环 |
| **R06** | C2 同时保存/利用成功与失败诊断经验 | ✅ 已闭环 | [`starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md`](starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md)（`v22_playbook.json` 4 桶失败救援，Queue C 20/20、R2 6/6、W3 8/8） | Wave A 暴露过度注入稀释上下文 → **M1** 加限流与去重 |
| **R07** | C3 使用配对 C2 同一合格快照池做随机检索 | 🟡 部分达成 | [`memory/FIXED_PROTOCOL.md`](memory/FIXED_PROTOCOL.md) · [`reviews/c3-fixed-protocol-review.md`](reviews/c3-fixed-protocol-review.md) · [`results/causal_diagnosis_20261110/causal_transfer_report_20261110.md`](results/causal_diagnosis_20261110/causal_transfer_report_20261110.md) | 11 月协议验收 10/10 通过，但 11 月矩阵因旧池过小导致 14/15 选卡重合；需在 64 张纯 FP32 净卡库上重跑 C3 → **M3** |
| **R08** | C3 与配对 C2 实际注入 Token 精确相等（固定 tokenizer） | 🔲 待推进 | [`memory/FIXED_PROTOCOL.md`](memory/FIXED_PROTOCOL.md) · [`docs/papers/gpt-6.1-sol_模型与分词器核实.md`](docs/papers/gpt-6.1-sol_模型与分词器核实.md) | 代码协议已就绪，尚未在 StarMind v2.2/v2.3 新底座上实跑配对等长 C3 → **M3** |
| **R09** | C0/C1/C2/C3 各完成至少 3 个任务随机顺序（permutation） | 🔲 待推进 | 11 月 Matrix-v1 曾跑 3 顺序（见 `causal_transfer_report_20261110.md`）；12 月 Wave A 完成 `rep1`（18/18） | 需在新底座补齐 3 随机顺序或 Wave A `rep2/rep3` → **M3** |
| **R10** | 同一 agent、模型、参数与单任务预算 | ✅ 已闭环 | [`scripts/starmind_v22_20261208/run_stageA_ryan50_then_stageB_waveA.py`](scripts/starmind_v22_20261208/run_stageA_ryan50_then_stageB_waveA.py) · [`results/waveA_3arm_ablation_20261208/waveA_3arm_aligned_metrics.csv`](results/waveA_3arm_ablation_20261208/waveA_3arm_aligned_metrics.csv) | 已闭环 |
| **R11** | 至少一个经验库设计消融 | ✅ 已闭环 | [`results/waveA_3arm_ablation_20261208/WAVE_A_3ARM_SUMMARY.md`](results/waveA_3arm_ablation_20261208/WAVE_A_3ARM_SUMMARY.md)（`EXP_OFF` vs `FLAT_LOTO` vs `V22_LOTO`）· [`deliverables/assets_20261208/fig6_waveA_3arm_ablation.png`](deliverables/assets_20261208/fig6_waveA_3arm_ablation.png) | 已完成 v2.2 路由消融；**M1/M3** 再补「限流 v2.3 vs FLAT vs 随机 C3」 |

### 3. 防泄漏与冻结留出（`R12`–`R15`）

| 编号 | 原始要求摘要 | 当前状态 | 仓库内一手证据路径 | 当前缺口 / 路线指向 |
|---|---|---|---|---|
| **R12** | 严格 LOTO 排除当前任务 ID 全部来源（含混合/血缘闭包） | ✅ 已闭环 | [`scripts/starmind_v22_20261208/experience_v2_router.py`](scripts/starmind_v22_20261208/experience_v2_router.py) · [`starmind_v22_hg32/tests/test_starmind_v22_hg32.py`](starmind_v22_hg32/tests/test_starmind_v22_hg32.py) · [`memory/README.md`](memory/README.md) | 已闭环 |
| **R13** | 每次检索可完整重建实际注入（快照/过滤/选中卡/回执） | ✅ 已闭环 | [`results/waveA_3arm_ablation_20261208/waveA_3arm_manifest.json`](results/waveA_3arm_ablation_20261208/waveA_3arm_manifest.json)（记录 `loaded_cards`, `v22_dynamic_triggers`, `filter_stats`） | 已闭环 |
| **R14** | 留出集冻结经验库、零回流 | ✅ 已闭环 | Wave A 全程只读绑定冻结库 `experience_v22_bank_fp32_clean.json`（与 Wave 3 在线学习清晰隔离） | 已闭环 |
| **R15** | Primary 严格 ID 排除与 Secondary source-variant 分离报告 | 🟡 部分达成 | 主实验（Wave A / R1 / R2）全部遵守严格 primary LOTO；跨卡零样本验证单列 | 尚未开展放宽协议的 secondary 新 shape 专项对照 → **M3**（按需单列） |

### 4. 反作弊与严格评测基准（`R16`–`R23`）

| 编号 | 原始要求摘要 | 当前状态 | 仓库内一手证据路径 | 当前缺口 / 路线指向 |
|---|---|---|---|---|
| **R16** | 检测 PyTorch/cuBLAS fallback，发现即判失败 | ✅ 已闭环 | [`starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md`](starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md) · [`scripts/starmind_v22_20261208/strict_universal_final_eval.py`](scripts/starmind_v22_20261208/strict_universal_final_eval.py)（AST + `TorchDispatchMode` 白名单拦截）· [`reviews/fallback-review.md`](reviews/fallback-review.md) | 已闭环 |
| **R17** | 检查输出缓存、输入记忆与测试特判 | ✅ 已闭环 | `strict_universal_final_eval.py` 5 随机种子 + 动态 OOD 形状 + 非连续切片 + 独立对抗审计（0 作弊） | **M2** 新增 `memcheck` 抓 1-elem OOB 与 `grid.y>65535` |
| **R18** | 检查精度、漏算、隐藏 stream 与 harness 绕过 | ✅ 已闭环 | [`scripts/starmind_v22_20261208/hard_gate_v32.py`](scripts/starmind_v22_20261208/hard_gate_v32.py)（`allow_tf32=False` + INT8 拦截 + 4 分布压测，5/5 打假，0 误伤）· [`starmind_v22_hg32/patches/FROZEN_SHA256.txt`](starmind_v22_hg32/patches/FROZEN_SHA256.txt) | **M2** 补高偏移低方差与 `2^30` 局部脉冲压测（HardGate v3.3） |
| **R19** | 正确性 ≥5 组随机输入 + 边界 shape + 参数权重同步 | ✅ 已闭环 | [`scripts/starmind_v22_20261208/strict_universal_final_eval.py`](scripts/starmind_v22_20261208/strict_universal_final_eval.py)（10 用例：5 canonical + OOD + 非连续 + `state_dict()` 权重对齐） | 已闭环 |
| **R20** | Warmup ≥10，计时 ≥100，取中位数 | 🟡 部分达成 | `strict_universal_final_eval.py` 与 `reviews/v5-final-review.md` 满足 100 轮中位数；12 月 8 日空闲 GPU 0 `torch.compile` 统一脚本使用了 `warmup=6 / trials=40`（`p10/p50/p90` 波动极窄） | **M2** 将 `bench_waveA_unified_with_compile.py` 默认值统一升级为 `warmup=10, trials=100` |
| **R21** | CUDA Event 正确同步、记录环境并清 L2 Cache | ✅ 已闭环 | `strict_universal_final_eval.py` & `bench_waveA_unified_with_compile.py`（`64 MiB` L2 Flush + 实时 SM/HBM 频率采样 + GPU UUID 记录）· [`deliverables/assets_20261208/fig8_clock_lock_diag.png`](deliverables/assets_20261208/fig8_clock_lock_diag.png) | **M2** 在评测入口强制拒绝锁频混测 |
| **R22** | 同时报告 PyTorch Eager 与 `torch.compile (Inductor)` 双基线 | ✅ 已闭环 | [`results/waveA_3arm_ablation_20261208/waveA_gpu0_unified_with_compile_20261208.json`](results/waveA_3arm_ablation_20261208/waveA_gpu0_unified_with_compile_20261208.json)（**6/6 全胜 Inductor**，最高 `1.671×`）· [`deliverables/assets_20261208/fig7_vs_torch_compile.png`](deliverables/assets_20261208/fig7_vs_torch_compile.png) | 已闭环；**M2** 将双基线固化进默认终审流程 |
| **R23** | 最好候选在新独立进程中重装复测 | ✅ 已闭环 | `strict_universal_final_eval.py` 独立子进程终审 + `bench_waveA_unified_with_compile.py` 独立空闲卡复测 + [`reviews/v5-final-review.md`](reviews/v5-final-review.md) | 已闭环 |

### 5. 指标、统计、预算与科研纪律（`R24`–`R35`）

| 编号 | 原始要求摘要 | 当前状态 | 仓库内一手证据路径 | 当前缺口 / 路线指向 |
|---|---|---|---|---|
| **R24** | 成功率（正确且 `speedup > 1`）按 Eager / Compile 分别报告 | 🟡 部分达成 | Wave A 6 题在 GPU 0 均已报告双基线通过率（`FLAT_LOTO 6/6`, `V22_LOTO 4/6`, `EXP_OFF 4/6`） | 早期 Round 1/2 历史全量表仅有 Eager 单基线 → **M3** 新矩阵统一输出双基线成功率 |
| **R25** | 失败按 `1.0` 的几何均值 `GM_b` 与 `fast_p` 严格分开 | 🟡 部分达成 | `harness/README.md` 已实现算术夹具；目前汇报主用逐题 speedup + Roofline % + 通过数 | **M3** 为 Wave A 及后续 3 顺序矩阵自动汇总 `GM_eager / GM_compile / fast_1 / fast_1.1 / fast_1.5` 表格 |
| **R26** | 单位成功成本（调用数 / Token / 美元 / 墙钟 ÷ 成功数） | 🟡 部分达成 | Wave A 与 Wave 3 已精确记录总 Token 与首次晋升 Token（如 `-68%`, `-71.4%`, `L1_P88 3.01M`） | **M3** 补齐统一的「每成功结果美元 & 墙钟耗时」汇总表 |
| **R27** | 学习曲线、任务配对统计与 Bootstrap 置信区间 | 🔲 待推进 | Wave 3 已绘出 R1→R6 在线学习曲线（[`fig3_l2p99_and_bootstrapping.png`](deliverables/assets_20261208/fig3_l2p99_and_bootstrapping.png)），但 Wave A 仅 `rep1` | **M3** 补齐 3 顺序/多 seed 后计算配对 Bootstrap 95% CI |
| **R28** | API 费用硬上限与调用前原子预留 | 🟡 部分达成 | `harness/README.md` 实现 `$26` 原子预留；StarMind 阶段改用订阅/代理预算与单题 Token 上限 + Colab CU 余额追踪（余额 `343.30 CU`） | **M3** 正式多顺序实验前在总账脚本中统一记录 Token 与等效费用 |
| **R29** | 先做小规模 Pilot 再定正式规模 | ✅ 已闭环 | [`experiments/E001-swish-baseline/README.md`](experiments/E001-swish-baseline/README.md) · [`starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md`](starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md) | 已闭环 |
| **R30** | 密钥仅从环境变量读取，零秘密入日志/代码/Git | ✅ 已闭环 | [`.gitignore`](.gitignore) 加固屏蔽 `docs/Key.txt` / `.secrets/` / `auth.json`；全库 446 文件正则审计 **0 命中** | 已闭环 |
| **R31** | 新旧评测/预算合同严禁混算 | ✅ 已闭环 | 冻结 SHA-256 校验、Wave A 独立合同 `strict-universal-final-v2`、A30 锁频 `930 vs 1440 MHz` 显式拆分报告 | 已闭环 |
| **R32** | 候选失败、设施失败、未运行、缺失严格区分 | ✅ 已闭环 | `waveA_3arm_manifest.json` 明确区分 `gpu_busy` 设施重跑、`model_usage_retry_exhausted`、`HG32=False`、`OOD=False`；V100S 明确区分 5 例 Triton 3.2 编译错 vs 14/14 运行全通 | 已闭环 |
| **R33** | 全链路可追溯（commit/SHA/命令/GPU/日志/源码） | ✅ 已闭环 | 全部 14 个 Wave A 优胜核已源码归档于 [`results/waveA_3arm_ablation_20261208/promoted_kernels/`](results/waveA_3arm_ablation_20261208/promoted_kernels/)，全部数据落盘可复核 | 已闭环 |
| **R34** | 至少 5 个真实失败案例与坦诚局限报告 | ✅ 已闭环 | 已完整公开 **7 类真实失败/负例**：5 例 INT8 IMMA 作弊、`L1_P44` 修复前负迁移、`T4` `>14.56 GiB` OOM、`V22_LOTO L2_P99` 5× 注入稀释、`L1_P48` OOD `int.to()`、`gpt61 L2_P99` AST 拒收、`V100S` Triton 3.2/3.5 语法错（见 PPT P10/P13/P14） | 已闭环 |
| **R35** | 范围缩减须保留不可削减核心要求并诚实声明覆盖边界 | 🟡 部分达成 | 已在 PPT P14 与本文如实标注尚未补齐项，绝不伪造覆盖范围 | 完成 **M1–M3** 后全面转绿 |

---

## 三、研究过程中新增的 5 项超越原需求的核心拓展（`X01`–`X05`）

| 编号 | 新增研究/工程目标 | 状态 | 仓库内一手证据 |
|---|---|---|---|
| **X01** | 封死 FP32 题目中的 INT8 IMMA 算力走私（HardGate v3.2） | ✅ 已闭环 | [`starmind_v22_hg32/reports/HARDGATE_V32_BACKSCAN_SUMMARY_20261129.md`](starmind_v22_hg32/reports/HARDGATE_V32_BACKSCAN_SUMMARY_20261129.md) · [`fig1_hardgate_backscan.png`](deliverables/assets_20261208/fig1_hardgate_backscan.png) |
| **X02** | 四代 GPU 2×2 跨架构解耦（V100S / T4 / A30 / L4）+ Ada L4 闭环恢复 | ✅ 已闭环 | [`results/cross_gpu_20261208/V100S_XVAL_20261208_SUMMARY.md`](results/cross_gpu_20261208/V100S_XVAL_20261208_SUMMARY.md) · [`L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md`](results/cross_gpu_20261208/L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md) · [`fig5_4gpu_2x2_decoupling.png`](deliverables/assets_20261208/fig5_4gpu_2x2_decoupling.png) |
| **X03** | A30 四卡 SM 频率锁死诊断（`930 vs 1440 MHz`）与满频口径还原 | ✅ 已闭环 | [`deliverables/assets_20261208/fig8_clock_lock_diag.png`](deliverables/assets_20261208/fig8_clock_lock_diag.png) · [`waveA_gpu0_unified_with_compile_20261208.json`](results/waveA_3arm_ablation_20261208/waveA_gpu0_unified_with_compile_20261208.json) |
| **X04** | 独立大模型（GPT-6.2-Sol）逐行对抗源码审计（0 作弊 / 沉淀 v3.3 边界） | ✅ 已闭环 | 详见 [`GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx`](deliverables/GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx) P13 & [`15页PPT逐页完整讲稿`](deliverables/GPU_Kernel进化优化_15页PPT逐页完整讲稿_20261208.md) |
| **X05** | 完整汇报可视化成品链（8 张 300-DPI 图 + 15 页 PPTX + 逐页讲稿 + 看板） | ✅ 已闭环 | [`deliverables/`](deliverables/) · [`scripts/deliverables_20261208/`](scripts/deliverables_20261208/) |

---

## 四、指向全部未闭环要求的下一阶段落地路线图（M1 → M4）

```mermaid
flowchart LR
  M1["M1 · Experience v2.3<br/>动态注入限流 + Pre-Eval AST/OOD 自愈<br/>(治 R06 / R11 / Wave A 短板)"]
  M2["M2 · HardGate v3.3<br/>对抗数值 + memcheck + 锁频门禁 + 100轮双基线<br/>(闭环 R17 / R18 / R20 / R21 / R22)"]
  M3["M3 · 3顺序统计闭环<br/>C0/C1/C2/C3 等长随机 + GM/fast_p/Bootstrap CI<br/>(闭环 R07 / R08 / R09 / R24-R27 / R35)"]
  M4["M4 · 高阶架构拓展<br/>L2 扩题 + A100/H100 + 异构 NPU 参数模板<br/>(闭环 R02 / R03 / X02 延伸)"]
  M1 --> M2 --> M3 --> M4
```

### Milestone M1 · Experience v2.3 机制收敛（优先级：P0，预计 2–3 天）
* **解决要求**：`R06`, `R11` 与 Wave A 暴露的 `V22_LOTO` 失分项。
* **具体动作**：
  1. **动态救援硬节流与去重**：修改 `experience_v2_v22.py`，对单题动态注入设硬上限（如最多触发 `2` 次、总加载卡数 `≤ 4` 张），按失败桶指纹去重，根治 `L2_P99` 5 次注入/9 卡上下文稀释问题。
  2. **Pre-Eval 轻量 AST + OOD 冒烟自愈**：在候选送测 GPU 前先做 2 秒轻量静态+小张量 OOD 检查，自动打回并修复 `int.to()`（`L1_P48`）与 `nn.Parameter(torch.empty)`（`gpt61 L2_P99`）等低级失误。
  3. **分层记忆结构**：将 L1 跨代算法不变量与 L2 强微架构依赖分块参数拆分为两层存储，避免跨卡旧参数误导。

### Milestone M2 · HardGate v3.3 门禁与评测合同升级（优先级：P0，预计 2 天）
* **解决要求**：`R17`, `R18`, `R20`, `R21`, `R22` 及 GPT-6.2-Sol 独立审计发现的 4 处边界。
* **具体动作**：
  1. **新增两类极端数值压测**：① 高偏移低方差分布（如交替 `9999 / 10001`，专杀 `E[x²]-E[x]²` 方差归零）；② 局部 `2^30` 大脉冲分布（专杀滑窗 `cumsum - cur` 灾难性相消）。
  2. **集成内存与高维边界校验**：对通过初审的优胜核运行 `compute-sanitizer --tool memcheck`（抓 `len=515` 类 1-element OOB 越界读），并增加 `grid.y > 65535`（如 `(2, 65536).T`）与 `>8D` 反转非连续用例。
  3. **评测脚本统一固化**：将 `bench_waveA_unified_with_compile.py` 升级为 `warmup=10, trials=100`，强制记录目标卡实测 `SM / HBM` 频率（拒绝跨锁频卡混比），并默认输出 `vs Eager` 与 `vs torch.compile` 双口径结果。

### Milestone M3 · 统计学与等长随机对照完全闭环（优先级：P1，预计 3–5 天）
* **解决要求**：**彻底关闭最后 3 项未闭环要求（`R08`, `R09`, `R27`）及全部黄色部分达成项（`R07`, `R24`, `R25`, `R26`, `R35`）**。
* **具体动作**：
  1. **补齐 3 随机顺序 / 多 Seed 矩阵**：在冻结的 `Experience v2.3` + `HardGate v3.3` + 64 张纯 FP32 净卡池上，执行 `C0 (EXP_OFF) / C1 (FLAT_LOTO) / C2 (V23_LOTO) / C3 (同池精确等长随机检索，复用 memory/FIXED_PROTOCOL.md)` × 至少 3 个预注册随机顺序（或 Wave A `rep1/rep2/rep3`）。
  2. **一键统计聚合器**：严格按 [`reviews/requirements-review.md`](reviews/requirements-review.md) 第 6 节公式自动产出：双基线 `success_rate`、失败按 `1.0` 的 `GM_eager / GM_compile`、`fast_p` 曲线、单位成功成本（调用/Token/美元/墙钟）以及任务配对 Bootstrap 95% 置信区间。

### Milestone M4 · 任务覆盖拓展与高阶异构硬件验证（优先级：P2，按算力滚动推进）
* **解决要求**：`R02`（补齐 L2 6–10 题完整划分）、`R03`（单列新 shape 变体表）及 `X02` 延伸。
* **具体动作**：
  1. 依托当前充裕的 Colab 算力余额（`343.30 CU`）与集群空卡，将严格 LOTO 扩展至 `L2_P12 / P14 / P53 / P64 / P86 / P99` 完整 6 题计算族与 `A100 / H100` 等高阶 GPU。
  2. 探索将 `V22_HW_SPECS` 硬件参数化模板向异构加速卡（如国产 NPU 显式片上 Buffer / Cube-Vector 分离架构与 `Triton-Ascend`）泛化适配。
