# 科研项目文档与简历素材：《面向可信 GPU 算子优化的自进化跨任务经验迁移机制》

> **GitHub 仓库**：[https://github.com/Jack-YXJ/yjx_kernel](https://github.com/Jack-YXJ/yjx_kernel)  
> **更新日期**：`2026-12-12`（涵盖已验证闭环成果 + 正在进行的 KernelBench 250 题全基准大规模受控实验）  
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

- **反作弊严格评测门禁（HardGate v3 → v3.3）**：针对大模型写 GPU Kernel 易出现“隐式调用 PyTorch/cuBLAS 库、偷偷 INT8/TF32 降精度刷虚假加速”的评测漏洞，构建了“Layer-1 静态 AST 拦截 + Layer-2 `TorchDispatchMode` 运行时算子监控 + 6 类极端数值分布对抗压测 + 64 MiB L2 Flush 隔离计时”的纯 IEEE FP32（`allow_tf32=False`）评测门禁；回扫 51 个历史高分核精准拦截 **5/5** INT8 走私样例且 **0 误伤**，同步定位集群 A30 `930 MHz` 满载锁频导致的 `1.548×` 计时偏差。
- **可信跨任务自进化经验引擎（Experience v2.2 → v2.3）**：设计“三关严审去伪 → 算法与硬件微架构参数解耦 → 同家族 LOTO 精准路由与远域零先验留白 → 整题级限流按症救援（`≤2` 次动态注入 / `≤4` 张总卡）”闭环；在 NVIDIA A30 上将访存归约类纯 Triton 核推至 **`90%–96.2%` HBM 物理带宽上限**，高难融合算子 `L2_P99` 零 cuBLAS 正面超越官方库（`1.05×`），同卡对标 PyTorch 现代编译器 `torch.compile (Inductor)` **6/6 全胜（最高 `1.67×`）**；18 组同条件消融证实经验将纯 Triton 通过率由 **4/6 提升至 6/6** 并揭示“上下文注入过载”边界。
- **四代 GPU 跨架构迁移归因与闭环适配**：在 Volta V100S / Turing T4 / Ampere A30 / Ada L4 四代显卡上开展零样本与参数化迁移对照，发现访存核跨四代稳居 `73%–96%` Roofline，而计算融合核在更高带宽的 V100S 上反退化至 `0.78×–0.88×`，实证退化主因是 `cp.async`/流水线结构差异而非带宽；利用参数化模板重生成成功将 Ada L4 退化核从 `0.978×` 救回超越官方库（`1.004×`）。
- **KernelBench 全量 250 题（L1–L3）大规模无人值守实验平台（进行中）**：基于 852 条社区 `gpu-wiki` 原始记录清洗提纯出 **47 张纯 FP32 A30 Triton 专家经验卡**，搭建面向 L1(100)+L2(100)+L3(50) 全量 250 题 × 4 臂（`EXP_OFF / HUMAN_WIKI / V23_HYBRID / V23_SELF_EVO`）的分级受控评测平台（L1 `1导+1自由 / 4.5M`、L2 `1导+2自由 / 8.0M`、L3 `2导+3自由 / 12.0M` 与 `l3_fusion_verified` 全网端到端融合门禁）；自研多云无缝故障转移代理（Prompt Cache 命中率 **94%**）与 V3 动态按需显存锁卡调度器（空闲锁 `23.5 GiB`、评测锁 `18 GiB` + 外部进程零容忍重测），支撑多卡长期无人值守运行。

---

### 版本 B：精简 3 条版（适合一页纸简历空间紧凑时）

**可信自进化 GPU Triton Kernel 优化 Agent（`yjx_kernel`）** | 核心作者 | `https://github.com/Jack-YXJ/yjx_kernel`
- **防作弊评测体系（HardGate v3.3）**：构建 AST 静态拦截 + `TorchDispatchMode` 运行时审计 + 6 类极端数值分布对抗测试，在纯 FP32（禁 TF32/INT8/库回退）口径下精准识别 **5/5** 降精度走私核（0 误伤），校准多卡集群锁频偏差。
- **跨任务经验迁移机制（Experience v2.3）**：提出“三关入库去伪 + 硬件参数解耦 + 远域留白 + 整题级限流动态救援”架构；在 A30 上实现访存核达 **`90%–96.2%` Roofline**、同卡 **6/6 全胜 `torch.compile`（最高 `1.67×`）**、受控消融纯 Triton 通过率 **4/6 → 6/6**，并在四代 GPU（V100S/T4/A30/L4）上通过参数化闭环将 Ada L4 退化融合核救回至 `1.004×`。
- **250 题全基准大规模实验工程**：将 852 条 GPU-Wiki 专家文档提纯为 47 张纯净 A30 Triton 卡，构建 KernelBench L1–L3 全量 250 题 4 臂无人值守多卡平台（分级探索策略、L3 融合门禁、94% 缓存命中多云代理及零干扰动态显存锁卡），持续推进全基准规模化实证。

---

### 版本 C：English Resume Bullets (for Global / Research Labs)

**Self-Evolving GPU Triton Kernel Optimization Agent (`yjx_kernel`)** — *Lead Researcher* | [github.com/Jack-YXJ/yjx_kernel](https://github.com/Jack-YXJ/yjx_kernel)
- **Cheat-Proof Evaluation Gate (HardGate v3.3)**: Built a strict pure-IEEE-FP32 (`allow_tf32=False`) verification stack combining AST static linting, `TorchDispatchMode` runtime ATen interception, 6-distribution adversarial numerical stress tests, and 64 MiB L2-flushed timing; caught **5/5** hidden INT8-quantization exploits (0 false positives across 51 kernels) and diagnosed `930 vs 1440 MHz` cluster clock-throttling skew.
- **Hardware-Decoupled Cross-Task Experience Transfer (Experience v2.3)**: Designed a 3-gate admission filter, parametric hardware-slot decoupling, OOD zero-prior abstention, and whole-task throttled symptom rescue (`<=2` dynamic injections, `<=4` cards). Achieved **`90%–96.2%` A30 HBM roofline** on memory-bound kernels, **6/6 wins over `torch.compile (Inductor)` (up to `1.67×`)**, **4/6 → 6/6** pure-Triton pass rate in 18 controlled ablations, and recovered a degraded Ada L4 fusion kernel (`0.978× → 1.004×`) via parametric regeneration across a 4-GPU-generation study (V100S / T4 / A30 / L4).
- **Full KernelBench-250 Unattended Benchmarking Infrastructure**: Distilled 852 raw GPU-Wiki records into 47 pure-FP32 A30 Triton cards and engineered a multi-GPU unattended campaign across all 250 L1–L3 tasks (tiered `1+1 / 1+2 / 2+3` guided-vs-free episode schedules, `l3_fusion_verified` subgraph gate, 94%-cache-hit multi-cloud failover proxy, and zero-interference dynamic VRAM leasing).

---

## 三、最新科研设计与实验演进全景（截至 2026-12-12）

### 1. 本阶段核心研究聚焦（去芜存菁）
- **聚焦单一主命题**：舍弃分散注意力的边缘分支，全力在严格纯 FP32 防作弊口径下，系统回答「跨任务经验迁移在全量 KernelBench 250 题（L1+L2+L3）上是否带来真实的通过率、加速比与成本收益」。
- **四臂严格对照设计（同模型 `deepseek-v4.1-flash` + 同 HardGate v3.3 + 严格 LOTO）**：
  1. `EXP_OFF`：无经验基线；
  2. `HUMAN_WIKI`：静态只读人工专家经验库（由 852 条 `gpu-wiki` 经“0-Token 确定性预筛 `852→374` → 强模型转译 → 0-Token 防污染后检”提纯出的 **47 张纯 FP32 A30 Triton 卡**）；
  3. `V23_HYBRID`：47 张纯净人工先验 + Experience v2.3 在线三关自进化（每完成严格通过题自动提炼新卡反哺后续题目，且严格 LOTO 屏蔽本题）；
  4. `V23_SELF_EVO`：零先验冷启动纯在线自进化（Stage 2 执行，分离“人工先验”与“纯在线自进化”的各自贡献）。

### 2. 分级预算、Episode 探索分界与门禁设计（强效科研版）

| 难度层 | 题量 | Episode 分界（经验导入 + 自由探索） | Token 预算 | 整题救援上限 | 验收门禁 (`HardGate v3.3`) |
|---|---:|---|---:|---|---|
| **L1（单算子）** | 100 | `2 Ep`（**1 导 + 1 自由**） | `4.5M` | `≤2` 次 / `≤4` 卡 | `l12_pure_triton`（0 ATen 回退、0 INT8、allow_tf32=False、OOD 非连续+6 分布压测） |
| **L2（融合算子）** | 100 | `3 Ep`（**1 导 + 2 自由**） | `8.0M` | `≤2` 次 / `≤4` 卡 | `l12_pure_triton`（同上，严格纯 Triton 全算子实现） |
| **L3（整网模型）** | 50 | `5 Ep`（**2 导 + 3 自由**） | `12.0M` | `≤3` 次 / `≤5` 卡 | `l3_fusion_verified`（纯 FP32 零降精度 + 运行时拦截验证 `≥1` 自定义 `@triton.jit` 核启动 + 端到端真提速 `>1.02×`；允许保留非瓶颈常规 PyTorch 层避免整网 0/50 地板效应） |

- **排程策略**：50 波分层交错（每波 `[2×L1, 2×L2, 1×L3]`）保证任意截账时间点都具备 L1/L2/L3 均衡配对统计功效；先跑完 Stage 1 核心 3 臂（750 跑），随后自动顺跑 Stage 2 第 4 臂（250 跑）。

### 3. 工程稳定性与零干涉保障亮点（面试系统加分项）
- **V3 动态按需持久显存锁（`gpu_lease_holder.py` + `.lease_hook`）**：
  - 公共 4×A30 集群采用“**保 3 留 1**”友好独占策略（锁定 3 卡，留出 1 卡给实验室队友/同学）；
  - 空闲与 LLM 思考期（95% 时间）锁死 **`23.5 GiB`**；评测 / 后审 / NCU 期收紧锁住 **`18.0 GiB`**（仅留 `6.0 GiB` 防 8 GiB+ 外人训练作业插队），并在检测到 `<2.0 GiB` 显存余量时毫秒级自动弹片防大卷积/大张量 OOM，测完 20ms 内补回 `23.5 GiB`；
  - 搜索期与独立后审双重外部 GPU 进程零容忍校验 + SM 频率指纹监控，杜绝任何外部干扰进入最终数据。
- **高缓存命中多云故障转移代理（`opencode_go_bridge.py`）**：
  - 远端双云端无本地依赖路由（Tier 0 OpenKodo → Tier 1 OpenCode Go），通过会话粘性亲和实现 **`93.7%–94.4%` Prompt Cache 命中率**，实测成本压低至约 `$0.25–$0.40/跑`；
  - 配合全自动 Telegram 高频战报推送守护进程，支持两周无人值守自愈运行。

---

## 四、面试高频深度追问速查（Q&A 弹药库）

1. **Q：为什么你们要自己做 HardGate v3.3？KernelBench 原生评测不够吗？**
   - **A**：原生评测只查标准正态分布和输出数值，模型很快会学会两类“作弊捷径”：① 表面写 `@triton.jit` 壳子、内部调 `torch.sum/aten.mm`；② 偷偷将输入转 INT8 走 IMMA Tensor Core 刷出 `15×` 假加速（在标准正态分布下能蒙混过关，但在 `outlier_500` / `high_offset_low_var` 极端分布下误差飙到 `6.24e+4`）。我们在 AST + `TorchDispatchMode` + 6 分布对抗 + OOD 非连续张量上做四重封死，51 核回扫抓出 5/5 走私核且 0 误伤。
2. **Q：你们发现经验机制不是越多越好，具体现象和根因是什么？**
   - **A**：Wave A 18 组同条件消融里，无上限动态注入组在高难融合算子 `L2_P99` 上一题触发了 5 次动态救援、塞进 9 张卡片，导致上下文噪声过载、稀释了主优化假设而失败；相反只看 2 张精选卡的轻量组一次通关。由此迭代出 v2.3 整题级硬限流（L1/L2 `≤2` 次 / `≤4` 卡，L3 `≤3` 次 / `≤5` 卡）及按难度分界的“前导后自由（`1+1 / 1+2 / 2+3`）”机制。
3. **Q：跨四代显卡实验里，为什么 V100S 显存带宽（1134 GB/s）比 A30（933 GB/s）高，融合算子反而更慢（`0.78×–0.88×`）？**
   - **A**：这正是跨卡实验最核心的归因发现。访存型 L1 算子搬数据为主，在四代卡上零样本全速迁移（`73%–96%` Roofline）；而 L2 矩阵融合算子深度依赖 Ampere SM80 引入的 `cp.async` 异步多级流水线与更大共享内存，Volta V100S（SM70）缺少硬件 `cp.async`，照搬 A30 的分块/多级流水调度导致寄存器溢出和发射停顿。将优化思路与硬件微架构槽位解耦后，在 Ada L4 上用目标卡参数重生成，成功将退化核从 `0.978×` 救回至 `1.004×`。
4. **Q：L3 整网算子为什么不用和 L1/L2 一样的“禁止一切 PyTorch 算子”门禁？**
   - **A**：L3 是完整网络（ResNet101 / VGG19 / ViT 等含数十层不同算子），要求 5 轮内把整网每一层手写成纯 Triton 会造成所有对照组集体 0/50 的地板效应，测不出经验迁移差异。我们的 `l3_fusion_verified` 仍死守纯 FP32（`allow_tf32=False`、0 INT8/量化），并通过运行时钩子强制要求至少启动 1 个自定义 `@triton.jit` 融合核且端到端真提速 `>1.02×`，精准评测“瓶颈定位 + 子图融合”真实能力（上线首题 `L3_P1` 三臂全部通关，最高达 `4.33×`）。
5. **Q：852 条 GPU-Wiki 人工经验为什么最后只保留 47 张？**
   - **A**：实测发现原始 852 条记录中 **94.5%** 是针对 Blackwell/Hopper/AMD CDNA 或 FlyDSL/CuteDSL/Gluon/FP4-INT8 低精度的噪声，直接喂给 A30 纯 FP32 Triton Agent 会造成严重的上下文污染和硬件误导。通过三阶段清洗（确定性预筛 `852→374` + 强模型语义提纯改写 + 防污染后检）浓缩出 47 张零污染高信噪比卡，使 `HUMAN_WIKI` 成为真正公平、有竞争力的强人工基线。
6. **Q：你们 250 题全量实验目前进展如何，和前面 Wave A / 跨卡实验是什么关系？**
   - **A**：Wave A（18 跑消融 + `torch.compile` 6/6）和四代 GPU 实验已完整闭环，确立了机制设计边界与硬件迁移规律；全量 KB250（L1/L2/L3 250 题 × 4 臂）是在此基础上升级 v2.3 限流、v3.3 门禁与 47 张纯净人工库后正在集群持续运行的大规模主实验，预计年底前完成全量收官，进一步验证跨任务自进化在全算子谱系上的统计显著性。
