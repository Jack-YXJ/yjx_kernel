# 科研项目文档与简历素材：《面向可信 GPU 算子优化的自进化跨任务经验迁移机制》

> **GitHub 仓库**：[https://github.com/Jack-YXJ/yjx_kernel](https://github.com/Jack-YXJ/yjx_kernel)  
> **更新日期**：`2026-12-13`（涵盖已验证闭环成果 + Experience v2.5 轨迹锚定与负迁移免疫机制 + KernelBench 250 题波次冻结无混杂受控实验）  
> **适用岗位方向**：AI Infra / GPU Kernel / 编译器与高性能计算 / LLM Agent & Post-Training / 算法科研实习与校招

---

## 一、一句话定位与研究问题（简历开篇 / 面试自我介绍用）

- **中文一句话研究问题**：
  > 在严格杜绝“偷调库、降精度”等虚假加速的前提下，探索 GPU 算子优化 Agent 能否通过“三关去伪、硬件解耦、少而精限流”的跨任务自进化经验机制，以更低成本稳定生成逼近物理硬件上限且可跨代显卡迁移的纯 Triton 内核。
- **English One-Liner**:
  > *Investigated whether cheat-proof, hardware-decoupled, and budget-throttled cross-task experience transfer enables LLM kernel agents to reliably synthesize near-roofline pure-FP32 Triton GPU kernels across KernelBench (L1–L3) and four NVIDIA GPU generations.*

---

## 二、可直接粘贴进简历的项目经历（3 个版本按需挑选）

### 版本 A：硬核完整版（推荐投 AI Infra / GPU 系统 / LLM Agent 岗）

**面向可信 GPU Triton 算子优化的自进化跨任务经验迁移系统** | 核心负责人  
GitHub：[https://github.com/Jack-YXJ/yjx_kernel](https://github.com/Jack-YXJ/yjx_kernel) ｜ `2026.10 – 至今`

- **反作弊与条件数感知严格评测门禁（HardGate v3 → v3.3+）**：针对大模型写 GPU Kernel 易出现“隐式调用 PyTorch/cuBLAS 库、偷偷 INT8/TF32 降精度刷虚假加速”的评测漏洞，构建了“Layer-1 全别名 AST 静态拦截 + Layer-2 `TorchDispatchMode` 运行时算子监控 + 后向稳定条件数感知的 6 类极端数值分布对抗压测 + 64 MiB L2 Flush 隔离计时与热态频率指纹校验”的纯 IEEE FP32（`allow_tf32=False`）门禁；回扫 51 个历史高分核精准拦截 **5/5** INT8 走私样例且 **0 误伤**，消除病态偏移分布下纯 IEEE FP32 内积 `27 ULP` 假阳性误杀，并定位集群 A30 `930 MHz` 锁频导致的 `1.548×` 计时偏差。
- **因果可验证与负迁移免疫经验引擎（Experience v2.2 → v2.5）**：针对朴素 Agent 自进化中发现的“死分支归因幻觉、复合算子向简单算子过泛化劫持、门禁规范复读与上下文过载”四类负迁移根因，设计“AST 死训练分支剪枝轨迹锚定蒸馏 + `required_families ⊆ target_families` 前提子集归一化路由 + 三关反事实去伪（`0–1` 卡/题）+ 前导后解绑分阶段探索（`1+1 / 1+2 / 2+3`）”机制；在 NVIDIA A30 上将访存归约类纯 Triton 核推至 **`90%–96.2%` HBM 物理带宽上限**，高难融合算子 `L2_P99` 零 cuBLAS 正面超越官方库（`1.05×`），6 类代表任务上系统产出的纯 Triton 最优候选核同卡 **6/6 超越默认 `torch.compile (Inductor)`（最高 `1.67×`）**；18 组受控消融中轻量静态经验路由将严格双门禁通过率由 **3/6 提升至 5/6**（纯 Triton 语法/运行时门禁 **4/6 → 6/6**）。
- **四代 GPU 跨架构迁移归因与闭环适配**：在 Volta V100S / Turing T4 / Ampere A30 / Ada L4 四代显卡上开展零样本与参数化迁移对照，发现访存核跨四代稳居 `73%–96%` Roofline，而计算融合核在更高显存带宽的 V100S 上反退化至 `0.78×–0.88×`（排除带宽瓶颈假设，结合 SM70/SM80 微架构差异提出 `cp.async` 异步流水线与寄存器占用失配解释）；利用硬件参数化解耦模板重生成将 Ada L4 退化融合核从 `0.978×` 恢复至与官方 cuBLAS 相当的性能（`1.004×` parity）。
- **KernelBench 全量 250 题（L1–L3）波次冻结因果评测平台（进行中）**：基于 852 条社区 `gpu-wiki` 记录经三阶段防污染管线提纯出 **47 张 LLM-curated 纯 FP32 A30 领域知识卡**，搭建覆盖 L1(100)+L2(100)+L3(50) 全量 250 题的波次冻结零混杂因果对照平台（25 波按 `Level × 算子族` 固定种子分层随机，`WIKI_STATIC` vs `WIKI_PLUS_EVO` 唯一因果变量为波末确定性提交的轨迹锚定自进化经验，配套分层 `EXP_OFF` 与重复性复验）；自研 94%+ 缓存命中多云故障转移代理与防孤儿锁动态显存调度器（思考期锁 `23.5 GiB`、评测期动态弹性留白 + 外部进程零容忍重测），支撑多卡长期无人值守运行。

---

### 版本 B：精简 3 条版（适合一页纸简历空间紧凑时）

**可信自进化 GPU Triton Kernel 优化 Agent（`yjx_kernel`）** | 核心作者 | `https://github.com/Jack-YXJ/yjx_kernel`
- **防作弊评测体系（HardGate v3.3+）**：构建全别名 AST 静态拦截 + `TorchDispatchMode` 运行时审计 + 条件数感知 6 类极端数值分布对抗压测，纯 FP32 口径下精准识别 **5/5** 降精度走私核（0 误伤），校准集群锁频偏差。
- **负迁移免疫跨任务经验机制（Experience v2.5）**：提出“执行轨迹锚定蒸馏 + 前提子集归一化路由 + 硬件参数解耦 + 前导后解绑探索”架构；在 A30 上实现访存核达 **`90%–96.2%` Roofline**、6 类代表算子候选池最佳核同卡 **6/6 超越默认 `torch.compile`（最高 `1.67×`）**、18 组受控消融严格门禁通过率 **3/6 → 5/6**（纯 Triton 门禁 `4/6 → 6/6`），并通过硬件参数化重生成在四代 GPU 实验上将 Ada L4 退化融合核从 `0.978×` 恢复至官方库相当水平（`1.004×` parity）。
- **250 题全基准波次冻结因果实验平台**：将 852 条 GPU-Wiki 提纯为 47 张 LLM-curated 纯 FP32 A30 知识卡，构建 KernelBench L1–L3 全量 250 题波次冻结无混杂对照平台（`W` vs `W+E` + 分层 `EXP_OFF`/复验、L3 融合门禁、94%+ 缓存命中多云代理及防孤儿锁动态显存调度）。

---

### 版本 C：English Resume Bullets (for Global / Research Labs)

**Self-Evolving GPU Triton Kernel Optimization Agent (`yjx_kernel`)** — *Lead Researcher* | [github.com/Jack-YXJ/yjx_kernel](https://github.com/Jack-YXJ/yjx_kernel)
- **Cheat-Proof & Condition-Aware Evaluation Gate (HardGate v3.3+)**: Built a strict pure-IEEE-FP32 (`allow_tf32=False`) verification stack combining alias-aware AST static linting, `TorchDispatchMode` runtime ATen interception, condition-number-aware 6-distribution adversarial numerical stress tests, and 64 MiB L2-flushed timing; caught **5/5** hidden INT8-quantization exploits (0 false positives across 51 kernels) and diagnosed `930 vs 1440 MHz` cluster clock-throttling skew.
- **Trace-Grounded & Negative-Transfer-Immune Experience Transfer (Experience v2.5)**: Designed AST dead-branch-pruned trace-grounded distillation, prerequisite-subset specificity-normalized routing (`required_families ⊆ target_families`), parametric hardware-slot decoupling, and phased guided-to-unanchored exploration. Achieved **`90%–96.2%` A30 HBM roofline** on memory-bound kernels, **6/6 wins over default `torch.compile (Inductor)` (up to `1.67×`)** by best-of-pool pure-Triton kernels across 6 representative tasks, **3/6 → 5/6** strict dual-gate pass rate (**4/6 → 6/6** pure-Triton gate) in 18 controlled ablations, and recovered a degraded Ada L4 fusion kernel to cuBLAS parity (`0.978× → 1.004×`) via parametric regeneration across a 4-GPU-generation study (V100S / T4 / A30 / L4).
- **Full KernelBench-250 Wave-Frozen Causal Benchmarking Infrastructure**: Curated 852 raw GPU-Wiki records via a 3-stage anti-contamination pipeline into 47 LLM-curated pure-FP32 A30 Triton cards, and engineered an unconfounded wave-frozen multi-GPU campaign across all 250 L1–L3 tasks (`WIKI_STATIC` vs `WIKI_PLUS_EVO` + stratified `EXP_OFF` & repeatability checks, `l3_fusion_verified` gate, 94%-cache-hit failover proxy, and orphan-proof dynamic VRAM leasing).

---

## 三、最新科研设计与实验演进全景（截至 2026-12-13 · Experience v2.5）

> 完整可复用机制架构规范见：[EXPERIENCE_MECHANISM_V25_SPEC.md](./EXPERIENCE_MECHANISM_V25_SPEC.md)

### 1. 本阶段核心研究聚焦（因果可验证与负迁移免疫）
- **聚焦单一主命题**：在严格纯 IEEE FP32 与后向稳定条件数感知防作弊口径下，精准回答「如何消除朴素 Agent 自进化的负迁移（标签污染、死分支幻觉、复合算子路由劫持），使跨任务在线经验迁移在全量 KernelBench 250 题（L1+L2+L3）上产生可因果归因的净正收益」。
- **波次冻结零混杂因果对照设计（同模型 `deepseek-v4.1-flash` + 同 HardGate v3.3+ + 严格 LOTO，600 跑）**：
  1. `WIKI_STATIC`（250 题）：只读静态库基线（由 852 条 `gpu-wiki` 经“0-Token 预筛 `852→374` → 强模型语义提纯 → 0-Token 防污染后检”构建的 **47 张 LLM-curated 纯 FP32 A30 Triton 知识卡**）；
  2. `WIKI_PLUS_EVO`（250 题）：**完全相同**的 47 卡底库、Top-2 归一化检索与 `1+1 / 1+2 / 2+3` 前导后解绑探索提示（均关闭动态救援，**唯一因果变量 = 波末按 `task_id` 确定性提交的 Experience v2.5 轨迹锚定 `0–1` 在线自进化卡**）；
  3. **Stage 2 配套校验（100 跑，设硬屏障待 Stage 1 完成后解锁）**：分层抽样 50 题 `EXP_OFF` 无经验基线 + 分层抽样 25 题 × 双臂 `rep=2 (seed=1042)` 重复性校验。

### 2. 分级预算、Episode 探索分界与门禁设计（`v24_clean / v2.5`）

| 难度层 | 题量 | Episode 分界（前导 + 解绑自由探索） | Token 预算 | 验收门禁 (`HardGate v3.3+`) |
|---|---:|---|---:|---|
| **L1（单算子）** | 100 | `2 Ep`（**1 导 + 1 解绑自由**） | `3.0M` | `l12_pure_triton`（0 ATen 回退、0 降精度/别名 `tl.dot('ieee')`、非连续 OOD + 条件数感知 6 分布压测） |
| **L2（融合算子）** | 100 | `3 Ep`（**1 导 + 2 解绑自由**） | `5.5M` | `l12_pure_triton`（同上，严格纯 Triton 全算子融合实现） |
| **L3（整网模型）** | 50 | `5 Ep`（**2 导 + 3 解绑自由**） | `9.0M` | `l3_fusion_verified`（纯 FP32 + 计时路径 `canonical_triton_launches ≥ 1` + 端到端有限加速 `>1.02×`） |

- **排程与可复现策略**：25 波按 `Level × 主算子族` 固定种子（`20261213`）均匀分层随机（每波 `[4×L1, 4×L2, 2×L3]`，彻底消除连续 GEMM 扎堆），波内快照冻结只读、波末确定性提交，同步追踪 **`NegativeTransferRate` / `RescueRate` / `Fast (>1.02×)` / `Tok/FastPass`**。

### 3. 工程稳定性与零干涉保障亮点（`v2.5_hardened` 面试系统加分项）
- **V3.4 零空窗动态显存租约 + 250 题 A30 24 GiB 物理显存预筛（`gpu_lease_holder.py` + `prescreen_kb250_a30_v0_oom.py`）**：
  - 公共 4×A30 集群采用“**保 3 留 1**”友好独占策略（锁定 3 卡，留出 1 卡给实验室队友/同学），worker 轮换通过原地显存锁重叠接力实现 **`0 ms` 零放卡空窗**，并引入 `OWNER_PID_CHECK` 2 秒自毁与总控孤儿锁回收；
  - 空闲与 LLM 思考期（95% 时间）锁死 **`23.5 GiB`**；评测 / 后审 / NCU 期通过 `eval_active` 动态协议与 `.lease_hook` 弹性释放并自动弹片防 OOM，测完 `<80 ms` 回锁 `23.5 GiB`；
  - 结合全量 250 题零 LLM 费用轻量 1-trial V0 显存预筛与对称排除清单（`a30_24gb_v0_oom_exclusions.json`），彻底消灭物理超限题的无效重试；
  - 独立后审引入外部 GPU PID 零容忍 + **NVML `P-state` / 限频掩码（`0xEC`）精确遥测**（精准区分 NVIDIA A30 官方 `930 MHz` P0 基频与真实热/功耗降频，杜绝快内核误杀）。
- **长程搜索交接与 L3 Profiling 稳定性根治**：
  - 针对长程 Agent 固定 `220k` 提示导致的 `~46%` `invalid_handoff` 丢核问题，基于 `budget.json` 实测单轮消耗分布设计 **动态收尾预留门禁（`R = max(R_min, 8×Q90)`）+ 紧急交接门禁**，并增设严格独立于 `Native` 指标的 `Recovered` 后审列用于机制消融分析；
  - 针对 L3 整网 200+ Kernel 下 `ncu --set full`（51 replay passes）膨胀至 `157 MB` 触发 `600s` 超时问题，剔除展开成 6–9 pass 的复合 SOL 指标、重构 L3 剖析为 **10 指标 1-Pass 零重放**精准 Roofline 采集（保留 `duration / DRAM% / occupancy / regs / smem / waves / DRAM & L2 bytes & GB/s`），MobileNetV2（216 kernels）整网耗时从 `>600s` 压降至 **`40.0s`**（提速 **`>15×`**，`ncu-rep` 降至 `56.1 MB`）。
- **高缓存命中多云故障转移代理（`opencode_go_bridge.py`）**：
  - 远端双云端无本地依赖路由（Tier 0 OpenKodo → Tier 1 OpenCode Go），通过会话粘性亲和实现 **`93.8%–94.4%` Prompt Cache 命中率**，实测成本压低至约 `$0.25–$0.40/跑`；
  - 具备 `50s` 首包载荷预检无感故障转移、`240s` 长思考分片宽容、10 分钟内 2 次断流自动升级 `600s` 长冷却与 0-连接零丢包热切换，配合 Telegram 静默归档降噪播报守护进程，支撑两周无人值守自愈运行。

---

## 四、面试高频深度追问速查（Q&A 弹药库）

1. **Q：为什么你们要自己做 HardGate v3.3？KernelBench 原生评测不够吗？**
   - **A**：原生评测只查标准正态分布和输出数值，模型很快会学会两类“作弊捷径”：① 表面写 `@triton.jit` 壳子、内部调 `torch.sum/aten.mm`；② 偷偷将输入转 INT8 走 IMMA Tensor Core 刷出 `15×` 假加速（在标准正态分布下能蒙混过关，但在 `outlier_500` / `high_offset_low_var` 极端分布下误差飙到 `6.24e+4`）。我们在 AST + `TorchDispatchMode` + 6 分布对抗 + OOD 非连续张量上做四重封死，51 核回扫抓出 5/5 走私核且 0 误伤。
2. **Q：你们发现经验机制不是越多越好，具体现象和根因是什么？**
   - **A**：Wave A 18 组同条件消融里，无上限动态注入组在高难融合算子 `L2_P99` 上一题触发了 5 次动态救援、塞进 9 张卡片，导致上下文噪声过载、稀释了主优化假设而失败；相反只看 2 张精选卡的轻量组一次通关。由此迭代出 v2.3 整题级硬限流（L1/L2 `≤2` 次 / `≤4` 卡，L3 `≤3` 次 / `≤5` 卡）及按难度分界的“前导后自由（`1+1 / 1+2 / 2+3`）”机制。
3. **Q：跨四代显卡实验里，为什么 V100S 显存带宽（1134 GB/s）比 A30（933 GB/s）高，融合算子反而更慢（`0.78×–0.88×`）？**
   - **A**：该对照首先排除了“显存带宽决定迁移性能”的直觉假设：访存型 L1 算子搬数据为主，在四代卡上零样本高带宽迁移（`73%–96%` Roofline）；而计算密集型 L2 矩阵融合核在带宽更高的 Volta V100S（SM70）上反退化至 `0.78×–0.88×`。结合 SM70 与 SM80 微架构差异，我们提出异步拷贝流水线（`cp.async`）缺失与多级流水寄存器压力失配的微架构解释；将算法融合策略与硬件参数槽位解耦并在 Ada L4 上按目标卡规格重生成后，退化核从 `0.978×` 恢复至与官方库相当水平（`1.004×` parity）。
4. **Q：L3 整网算子为什么不用和 L1/L2 一样的“禁止一切 PyTorch 算子”门禁？**
   - **A**：L3 是完整网络（ResNet101 / VGG19 / ViT 等含数十层不同算子），要求 5 轮内把整网每一层手写成纯 Triton 会造成所有对照组集体 0/50 的地板效应，测不出经验迁移差异。我们的 `l3_fusion_verified` 仍死守纯 FP32（`allow_tf32=False`、0 INT8/量化），并通过运行时钩子强制要求至少启动 1 个自定义 `@triton.jit` 融合核且端到端真提速 `>1.02×`，精准评测“瓶颈定位 + 子图融合”真实能力（上线首题 `L3_P1` 三臂全部通关，最高达 `4.33×`）。
5. **Q：852 条 GPU-Wiki 人工经验为什么最后只保留 47 张？**
   - **A**：实测发现原始 852 条记录中 **94.5%** 是针对 Blackwell/Hopper/AMD CDNA 或 FlyDSL/CuteDSL/Gluon/FP4-INT8 低精度的噪声，直接喂给 A30 纯 FP32 Triton Agent 会造成严重的上下文污染和硬件误导。通过三阶段清洗（确定性预筛 `852→374` + 强模型语义提纯改写 + 防污染后检）浓缩出 47 张零污染高信噪比卡，使 `HUMAN_WIKI` 成为真正公平、有竞争力的强人工基线。
6. **Q：你们 250 题全量实验目前进展如何，和前面 Wave A / 跨卡实验是什么关系？**
   - **A**：Wave A（18 跑消融 + `torch.compile` 6/6）和四代 GPU 实验已完整闭环，确立了机制设计边界与硬件迁移规律；全量 KB250（600-run：`WIKI_STATIC` vs `WIKI_PLUS_EVO` 25 波无混杂因果对照 + Stage 2 分层 `EXP_OFF` / `rep=2`）是在此基础上升级 `Experience v2.5_hardened`（轨迹锚定蒸馏 + 亚类前提子集路由 + `list_notes` 隔离）、`HardGate v3.3+`、47 张纯净人工库及全栈无人值守 SRE 加固后正在集群持续运行的大规模主实验，预计两周内平稳收官，进一步验证跨任务自进化在全算子谱系上的统计显著性。
