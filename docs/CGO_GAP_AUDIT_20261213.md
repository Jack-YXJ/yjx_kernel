# `yjx_kernel` 冲刺 CGO（2027→2028）标准核对与最新顶会论文差距审计

> 审计日期：2026-12-13 ｜ 审计对象：`yjx_kernel`（`KB250 v2.5_hardened` + `HardGate v3.3` + `Experience v2.5`）
> 方法：双路并行调研——（1）联网核验 CGO 2026/2027 官方 CFP/AE 门槛及 14 篇 2025–2026 GPU Kernel 顶会/预印本论文；（2）只读逐行核对本地代码与实验协议。

---

## 一、首要时间线预警：CGO 2027 已截稿！

CGO 采用**一年两轮（Two-Round）截稿制**。截至 **2026 年 12 月 13 日**，**CGO 2027（第 25 届，2027 年 3 月 20–24 日，美国盐湖城）两轮论文截稿均已结束**：

| 节点 | CGO 2026（悉尼） | CGO 2027（盐湖城） | 状态 |
|---|---|---|---|
| **Round 1 论文截稿** | 2025-05-29 | **2026-06-11** | 已结束 |
| **Round 1 录用通知** | 2025-07-21 | 2026-08-03 | 已结束 |
| **Round 2 论文截稿** | 2025-09-11 | **2026-09-10 (AoE)** | 已结束 |
| **Round 2 录用通知** | 2025-11-03 | **2026-11-09** | 已结束 |
| **Round 2 Artifact Evaluation** | 通知 2025-12-17 | 提交 2026-11-16 / 通知 **2026-12-18** | 终审收尾中 |

- 官方入口：[CGO 2027 Papers](https://conf.researchr.org/track/cgo-2027/cgo-2027-papers) ｜ [CGO 2027 AE](https://conf.researchr.org/track/cgo-2027/cgo-2027-artifact-evaluation)
- **投稿窗口建议**：
  - **CGO 2028**：按惯例 **Round 1 预计 2027 年 5 月底 / 6 月初**，**Round 2 预计 2027 年 9 月初**（距今正好 **5.5–8.5 个月**，是把所有硬伤补齐的黄金窗口）。
  - **2027 年中间备选顶会**：若希望 2027 上半年先投，可关注 **PACT / MICRO / ASPLOS / OOPSLA / MLSys / PPoPP** 的 2027 轮次，或投 **CGO 2028 的 Tool Paper / Practical Experience Paper / Research Paper**。
- **CGO 格式硬标准**：ACM 模板，正文 **<=11 页**（不含参考文献），双盲评审；Camera-ready 附 <=2 页 Artifact Appendix；高度看重 ACM **Available / Functional / Reusable** 三徽章（Tool Paper 强制 AE）。

---

## 二、2025–2026 代表性论文标准横向对照（14 篇核心文献）

| 论文 | 时间 / 会议 | 基准与精度 | 硬件 | 核心基线 | 防作弊 / 验证 rigor | 搜索 / 经验机制 | 代表性量化结果 |
|---|---|---|---|---|---|---|---|
| **KernelBench** ([2502.10517](https://arxiv.org/abs/2502.10517)) | 2025 / ICML'25 | 250 题 (L1/L2/L3)；FP32 | L40S, H100/A100 | Eager, `torch.compile` | 功能测试 + CUDA Event（后被发现多类作弊漏洞） | 迭代执行反馈 | 定义 `fast_p`；前沿模型难稳赢 `torch.compile` |
| **AI CUDA Engineer v2 / `robust-kbench`** ([2509.14279](https://arxiv.org/abs/2509.14279)) | 2025.09 / arXiv | `robust-kbench`；FP32 | NVIDIA | Eager, `torch.compile` | 多输入形状、严格容差、L2 flush、计时卫生 | 演化 Agent + 归档池 | 去除作弊后均值加速从 3.13× 降至 **1.49×** |
| **KernelBench-Verified** (Meta FAIR & Stanford, [2607.16241](https://arxiv.org/abs/2607.16241)) | 2026.07 / arXiv | 加固 KernelBench；**开 TF32 FP32** | NVIDIA | **开 TF32** Eager & `torch.compile` | 4 分布隐藏测试 + TF32 基线校准 + **峰值显存追踪** | 前沿模型评测审计 | 开 TF32 后顶尖 LLM 几何均值 **1.43× → 0.88×**；**28%** 核增加峰值显存 |
| **KernelQuest / Red-Teaming the Reward** ([2611.38125](https://arxiv.org/abs/2611.38125)) | 2026.11 / NeurIPS'26W | 100 Triton 题 (4 级 21 族) | NVIDIA | PyTorch & 常规 Triton 校验器 | 红队对抗校验：抓精度降级、CUDA Graph 重放、语义捷径 | Triton 评测与红队基准 | 常规校验器漏放的作弊核被全量拦截 |
| **SOL-ExecBench** (NVIDIA, [2603.19173](https://arxiv.org/abs/2603.19173)) | 2026.03 / arXiv | 235 真模型 CUDA 核；**BF16/FP8/NVFP4** | **B200** | 生产基线 + 物理 **SOL 硬件上限** | 沙箱子进程、**静态锁频**、**>=256 MB L2 flush**、静态反作弊 | `SOL Score ∈ [0,1]` | 以硬件物理上限替代易变软件基线 |
| **Kevin-32B** ([2507.11948](https://arxiv.org/abs/2507.11948)) | 2025.07 / arXiv | KB L1–L2 + 100 held-out；CUDA | **H200** | Eager, QwQ-32B, o4-mini | 每轮执行正确性与加速奖励 | 多轮串行 RL 信用分配 | 正确率 **56%→82%**；**1.10×** Eager；串行精修胜过并行采样 |
| **CUDA-L1** ([2507.14111](https://arxiv.org/abs/2507.14111)) | 2025.07 / arXiv | KB-250；CUDA | **A100** 训；零样本测 **H100/3090/L40/H20** | Eager, `torch.compile`, `reduce-overhead`, CUDA Graphs | 封堵漏同步、结果缓存、精度降级、权限锁 | SFT + 对比 RL | A100 **3.12×** 均（1.42× 中位）；H100 零样本 **~3.85×** |
| **CUDA-L2** ([2512.02551](https://arxiv.org/abs/2512.02551)) | 2025.12 / arXiv | 1,000 真模型 HGEMM 形状；**FP16** | **A100** | **cuBLAS / cuBLASLt-AutoTune** (100 algos) | 严格数值检验 + Offline/Server QPS | 多阶段 RL + **NCU 指标** + 检索上下文 | Offline 超 cuBLAS **+19.2%**、超 AutoTune **+11.4%** |
| **TritonRL** ([2510.17891](https://arxiv.org/abs/2510.17891)) | 2025.10 / arXiv | KB & TritonBench-T；Triton (FP32/16/BF16) | **H100, A100** | AutoTriton, KernelLLM, >100B 闭源 | 多层反作弊（禁 PyTorch 回退/硬编码/精度作弊） | 8B RL + 分层奖励分解 (HRD) | 8B 追平 >100B 闭源且零作弊 |
| **Dr. Kernel** ([2602.05885](https://arxiv.org/abs/2602.05885)) | 2026.02 / arXiv | KB (主 L2)；Triton | 分布式 GPU 池 | PyTorch, Claude-4.5, GPT-5 | KernelGYM 隔离 + 反作弊 + Event 计时 | TRLOO 无偏 RL + **Profiling 奖励 (PR/PRS)** | 14B 在 L2 达 **47.8%** >=1.2×（超 GPT-5 的 28.6%） |
| **CUDA Agent** (ByteDance & 清华, [2602.24286](https://arxiv.org/abs/2602.24286)) | 2026.02 / arXiv | KB-250（6K 合成算子训练）；CUDA | H20/A100/H100 级 | **`torch.compile`**, Opus 4.5, Gemini 3 Pro | 静态+动态防回退扫描、权限锁 (`atol=1e-2`) | 大规模 Agentic RL + Skill/Profiler 环境 | 相对 `torch.compile` **96.8%** 更快，几何均值 **2.11×**（L3 **1.52×**） |
| **KernelEvolve** (Meta, [2512.23236](https://arxiv.org/abs/2512.23236)) | 2025.12 / **ISCA'26** | KB-250 + 160 ATen + Meta 广告模型 | **NVIDIA + AMD + CPU + MTIA** | PyTorch & 生产库 | 多平台功能等价 + 线上部署验证 | 图搜索 + **硬件检索 KB** + **NCU/Proton** | KB-250 100% 通过；线上吞吐 NVIDIA >60% / MTIA >25% |
| **KernelBlaster** (NVIDIA & Stanford, [2602.14293](https://arxiv.org/abs/2602.14293)) | 2026.02 / arXiv | KB (L1–L3)；CUDA | **多代 NVIDIA GPU** | **`best(Eager, torch.compile)`** | 正确性 + 跨卡执行 | **持续跨任务 CUDA 知识库** + 记忆增强上下文 RL | 超 `best(Eager, compile)` 几何均值：**1.43×(L1)/2.50×(L2)/1.50×(L3)** |
| **QiMeng-Kernel** (中科院计算所, [2511.20100](https://arxiv.org/abs/2511.20100)) | 2025.11 / **AAAI'26** | KB & TritonBench | **H100, A100, V100** | 专家 PyTorch & LLM | 执行校验 + 三代 GPU 实测 | 宏策略 RL + 微编码 LLM | L1–2 近 100%、L3 ~70%；KB 最高 2.2×、TritonBench 最高 34× |

> **CGO 2025–2027 实际录用的 GPU/LLM 相关论文画像**：
> - **CGO 2026**：*Proton*（Triton 多级自适应剖析器）、*Hexcute*（GPU 布局综合编译器）、*LEGO*（层次化 Triton 映射布局语言）、*LLM-VeriOpt*（Alive2 形式化验证引导 RL）、*CoV*（静态 + Alive2 + 运行时协同验证链）、*T2T*（Best Paper：CUDA→NPU 2D 向量化）。
> - **CGO 2027**：*Selective Descent*（NVIDIA 渐进式 GPU Kernel 细化）、*Signal-Aware Liveness Analysis*（Warp-Specialized 核共享内存活性分析）。
> - **CGO 核心口味**：**不是纯 Prompt / Agent 跑分**，而是**编译器 IR / 形式化验证 / 硬件剖析器 / 底层调度抽象 / 严苛多卡系统实验**。

---

## 三、`yjx_kernel` 既有真优势（已经领先或持平 SOTA 的部分）

1. **反作弊与数值鲁棒性（`HardGate v3.3`）处于第一梯队**：
   - 条件数感知 6 分布对抗套件（`eff_atol = max(base_atol, 5e-6 * max|ref|)`，含 `high_offset_low_var` 与 `impulse_2p30`）、主动调用级 INT8/IMMA 反走私（51 核回扫 5/5 抓获、0/6 误杀）、`TorchDispatchMode` 运行时拦截、非克隆非连续 OOD、交错 ABBA 计时 + NVML `P0 / throttle_mask` 遥测。这比 `CUDA-L1` / `CUDA Agent` 等仍用 `atol=1e-2` 静态测试的论文严格得多，直接对标 *KernelBench-Verified (2026.07)* 与 *KernelQuest (2026.11)*。
2. **波次冻结因果隔离 + 负迁移量化（`Experience v2.5`）切中了 *KernelBlaster / KernelEvolve* 的盲区**：
   - *KernelBlaster* 和 *KernelEvolve* 都用跨任务知识库，但缺乏严格的**波次冻结双臂因果对照**（`WIKI_STATIC` vs `WIKI_PLUS_EVO`）、**先决算子子集门禁**（`required_families ⊆ task.op_families` + 5 类 Norm 细分子族）、**符号剪枝训练死分支**（`self.training == False` 追踪真评测核）以及 **负迁移率（`NegativeTransferRate`）/ 挽救率（`RescueRate`）** 显式分解。
3. **底层 GPU 系统与剖析工程有真功夫**：
   - L3 整网 NCU 从 `--set full`（51 passes、>600s 超时、157 MB）优化到 **10 指标 1-Pass 零重放**（MobileNetV2 216 核 **`40.0s`**，**>15× 提速**）；动态 `8×Q90` 收尾门禁；2-trial 稳态 `1I+3O+W` 24 GiB 预筛。

---

## 四、逐项硬差距与 CGO 审稿人必杀攻击面（按严重度排序）

### 1. [致命] 缺失编译器基线（`torch.compile max-autotune` / TF32 / cuBLAS）与纯 FP32 单一精度
- **内部代码实证**：
  - `strict_universal_final_eval.py:658-739` 与 `run_kb250_unattended_campaign.py:182-197` **只测 PyTorch Eager**；全仓 `max-autotune` 出现 **`0` 次**。
  - Wave A 的 `torch.compile` 对比仅测 `6` 道题、`mode="default"`、`warmup=6, trials=40`、非交错计时且在 930 MHz 锁频卡上（其中 `L1_P47` 3 臂全未过 HG32、`L2_P99` 仅 `1.0043×`）。
  - 全栈硬禁 `FP16/BF16/TF32` 且因 `TorchDispatchMode` 冲突禁用 `@triton.autotune`（`frozen_baseline_hard_gate_v3.py:231-238`）。
- **与最新论文差距**：*KernelBench-Verified (2026.07)* 已证实不开 TF32 对 Eager 会造成严重虚高（`1.43× → 0.88×`）；*KernelBlaster* 对标 `best(Eager, torch.compile)`；*CUDA-L2* 在 FP16 打赢 `cuBLASLt-AutoTuning`。
- **CGO 审稿风险**：**直接拒稿**（在编译器顶会只比 Eager 且禁 autotune 和 Tensor Core，会被判定为“稻草人基线”）。

### 2. [致命] 编译器 / IR 深度不足，且赛道与 2026 顶作直接撞车
- **内部代码实证**：`yjx_kernel` 目前完全停留在 Python `ast` 源码扫描 + 文本经验卡层，**0 行 TTIR / TTGIR / MLIR / PTX 级分析或重写**。
- **与最新论文差距**：CGO 2026/2027 录用的是 *Proton / LEGO / LLM-VeriOpt (Alive2) / CoV / Selective Descent*；同时反作弊赛道已有 *TritonRL / KernelQuest / robust-kbench*，跨任务记忆赛道已有 *KernelBlaster / KernelEvolve*。
- **CGO 审稿风险**：会被问 *“Where is the compiler/code-gen contribution beyond an LLM agent harness?”*

### 3. [高危] 内部隐藏缺陷：36% 静态人类卡 Ep1 不可达 + L3 门禁静态缺口 + 显存/SOL 指标缺失
- **缺陷 A（47 张静态卡 36.2% 死权重）**：核验 `human_wiki_a30_triton_v1.json` 发现 `17/47` 张卡在 Ep1 **永远不会被 `select_v23_cards()` 选中**（`9` 张仅有 `general_triton` 被剥离；`8` 张仅有 `memory_layout` 但 `classify_task_ast()` 从不产出 `memory_layout`！）；且 `0/47` 静态卡填充了 `required_families`（只有在线 `evo_bank` 受先决门禁保护，双臂防误射机制不对称）。
- **缺陷 B（L3 终审门禁漏洞）**：`strict_universal_final_eval.py:537` 仅调用 `hard_gate_v33_pre_eval_lint()` 而**未调用** `frozen_baseline_hard_gate_v3.hard_gate_rejects()`，且 L3 关闭 `TorchDispatchMode`——候选代码可在 `forward()` 内开 `allow_tf32=True / cudnn.benchmark=True / torch.compile` + 1 次极小 Triton launch 通过 L3 门禁，且未核算 Triton 核耗时占比；L2/L3 容差 `1e-2` 偏松；`run_optional_memcheck()` 是死代码从未被调用。
- **缺陷 C（峰值显存 & 物理 SOL 缺失）**：未记录 `peak_vram_ratio (cand/ref)`（*KernelBench-Verified* 揭示 28% LLM 核靠涨显存换加速）；`TASK_ROOFLINE_SPEC` 仅覆 `17/250` 题且硬编码 `1440 MHz`；L2 flush 为 `64 MiB`（低于 *SOL-ExecBench* 的 `>=256 MiB`，且与内部 Spec 文档矛盾）。

### 4. [高危] 单一老旧中端卡（A30 24 GB）+ `930 MHz` 锁频 + 14% OOM 选择偏差
- **内部代码实证**：600-run 全在 2021 年 A30 24 GB，GPU 0/2/3 长期运行在 `930 MHz`（FP32 峰值从 `10.32` 缩水至 `6.67 TFLOPS`，Roofline 拐点移动 `1.55×`）；24 GiB 迫使排除 `35/250 (14%)` 大张量题；跨卡仅 9–19 个核回放 V100S/T4/L4（缺 A100/H100/AMD）。
- **与最新论文差距**：*CUDA-L1*（5 卡）、*QiMeng*（3 代卡）、*KernelEvolve*（NVIDIA/AMD/MTIA）、*GEAK*（AMD MI300X）均提供强硬件跨代证据。

### 5. [高危] 统计检验力、对照臂与泛化验证缺口
- **单 LLM 局限**：全量与蒸馏均只用 `deepseek-flash`（无法证明方法与 LLM backbone 无关）。
- **缺失关键消融**：`EXP_OFF` 仅 50 题（扣 OOM 后 ~42 题）；缺 **Random-Retrieval Placebo（随机经验卡安慰剂臂）** 与 **等总成本单题串行精修对比**（回应 *Kevin-32B*）；仅 1 个波次排列种子（`20261213`），缺 Bootstrap 95% CI / 配对显著性检验（`ROADMAP.md` 中 `R08/R09/R27` 仍未完成）。
- **缺外部跨基准测试**：未测试把 A30 KernelBench 演化出的 `evo_bank` 零样本迁移到 **TritonBench / KernelQuest**，容易被质疑是 KernelBench 家族内近重复记忆。
- **预算与 Evo 稀疏风险**：`3.0M/5.5M/9.0M` 下动态收尾锁留 20%–45% 预算，且 3-Gate 极严可能导致 `evo_bank` 命中率过低，使 `WIKI_STATIC` 与 `WIKI_PLUS_EVO` 差值不显著。

### 6. [中危] Artifact Evaluation (AE) 打包与文档一致性欠账
- `run_kb250_unattended_campaign.py` 强依赖远端未入仓的 `Atrex/Starmind` 脚本及硬编码 `/data/weiruiyang2024/...` 路径；文档多处漂移（`README.md` 停在 v2.3、`EXPERIENCE_MECHANISM_V25_SPEC.md` 写 `sm>=1200` 与 `16/16` 单测、`HARDGATE_V3_V32_SPEC.md` 写 `256 MiB` L2 flush、`apply_v25_hardened_baseline_patches.py` 头部注释仍写 4-Section NCU）。

---

## 五、分阶段可执行补强路线图（瞄准 CGO 2028 R1 / 2027 顶会）

### Phase 0（当前 600-run 期间，0 干扰原则）
- **保持现行 600-run 口径完全不动**，让 `v2.5_hardened` 稳健收官（预计 12 月 18–19 日完工），先拿到一份干净无污染的 600-run 原始数据集与完整日志。
- **立即低成本加测（不改线上实验）**：写一个离线后处理评测脚本 `eval_kb250_cgo_suite.py`，在 600-run 跑完后对**所有胜出核**统一做一次零 LLM 费用的统一重测：
  1. 同步补测 **`torch.compile(mode="default")`** + **`torch.compile(mode="max-autotune")`** + **开 TF32 Eager / Compile** + **`@triton.autotune` 解除禁用后的对照**；
  2. 记录 **`peak_vram_mb` / `peak_vram_ratio`**、**`256 MiB` L2 flush**、**全 250 题实测 1-Pass NCU 物理 `SOL%`（DRAM BW% / L2 Hit% / Regs / Occupancy）**；
  3. 对所有 L3 胜出核补跑 **Triton kernel 耗时占比审计** + **完整 AST（含禁 `allow_tf32=True / cudnn.benchmark=True / torch.compile`）回扫** + `compute-sanitizer memcheck`；
  4. 计算 **Bootstrap 95% CI**、**配对 McNemar / Wilcoxon 显著性检验**、**按算子族拆解的 NegativeTransferRate / RescueRate**。

### Phase 1（1–2 周：修补内部机制硬伤 + 补齐科学对照）
1. **修补 47 张静态卡的 `17/47` 不可达漏洞**（补 `memory_layout` AST 识别或重映射 + 为全部静态卡补齐 `required_families`）并做一轮小规模受控消融（例如 50 题分层集）：
   - **随机检索安慰剂臂（`RANDOM_CARDS`）** vs `WIKI_STATIC` vs `WIKI_PLUS_EVO` vs **等预算纯 `EXP_OFF`（给 2× 预算单题精修）**；
   - 补 **第二模型**（如开源 14B/32B 或另一闭源 frontier 模型，各跑 50 题分层集验证 backbone 无关性）。
2. **外部跨基准零样本迁移**：将 A30 上学得的 `evo_bank` 零样本迁移到 **TritonBench** 或 **KernelQuest**（50–100 题），彻底证伪“KernelBench 家族内记忆”质疑。

### Phase 2（3–6 周：把论文真正拉到 CGO 编译器级硬核高度）
1. **核心编译器级创新（决定 CGO 录用率的关键一跃）**：
   - 将 **HardGate 下沉到 Triton 编译器 IR / PTX 层（`TTIR / TTGIR / PTX Verifier Pass`）**：在编译产物层直接校验无非预期精度降级（`mma.sync.*s8/f16/bf16/tf32`）、无非法 Host/ATen 回退、并提取编译期寄存器溢出（local memory load/store）/ 共享内存 bank 冲突 / 向量化宽度特征，彻底消灭 Python AST 绕过可能；
   - 将 **1-Pass NCU 硬件计数器 + TTGIR/PTX 静态特征** 结合成 **结构化瓶颈诊断原语（Profile-to-Schedule Diagnostic Rules）**，让经验卡不再是纯自然语言，而是**可验证的 `(Hardware Bottleneck Signature → Parametric Triton Schedule Transformation)` 结构化规则**（直接正面区隔 *KernelBlaster / KernelEvolve*！）。
2. **补齐硬件与精度维度**：
   - 租用短时按小时云卡（**H100 80 GB** 或 **A100 80 GB**，以及可选 **RTX 4090 / AMD MI300X**）：
     - 跑通被 A30 24 GB OOM 排除的 **`35` 题完整补齐**（消除 14% 选择偏差）；
     - 跑 **BF16 / FP16 Tensor Core 切片**（50 题代表性矩阵/注意力/融合算子，直接对标 `torch.compile(max-autotune)` + `cuBLASLt`）；
     - 跑 **跨代硬件迁移实验**（A30 演化出的硬件参数化规则 → H100/A100/4090 渲染重编译 vs 零样本回放）。
3. **CGO Artifact Evaluation 一次性达标**：
   - 剥离个人路径与远端私有脚本，提供 Docker/uv 一键复现包 + 全部 600-run 冻结轨迹（含 Prompt/代码/NCU/HardGate 审计日志）+ 公开的 **HardGate 红队作弊测试集（50+ 构造作弊核）**，打包上传 Zenodo 冲击 **Available + Functional + Reusable** 三徽章。
