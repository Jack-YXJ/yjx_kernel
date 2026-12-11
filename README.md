# yjx_kernel — 面向可信 GPU 算子优化的自进化跨任务经验迁移研究仓库

> **核心研究问题**：在严格杜绝“偷调库、降精度”等虚假加速的纯 IEEE FP32（`allow_tf32=False`）前提下，GPU 算子优化 Agent 能否通过**三关去伪、硬件参数解耦、整题级限流**的跨任务自进化经验机制，以更低成本稳定生成逼近物理硬件上限且可跨代显卡迁移的纯 Triton 内核？  
> **最新同步口径**：`2026-12-12`（**Experience v2.3 + HardGate v3.3 + GPU-Wiki 852→47 纯 FP32 A30 人工专家库 + 全量 KernelBench 250 题 4 臂无人值守框架**已上线运行；零 GPU 单元测试 **`14/14 PASS`**）  
> **核心导航**：📄 **[项目总结与简历/面试素材 (`docs/RESUME_PROJECT_SUMMARY_20261212.md`)](docs/RESUME_PROJECT_SUMMARY_20261212.md)** ｜ 🗺️ **[全量 35 项演进路线图 (`ROADMAP.md`)](ROADMAP.md)** ｜ 📊 **[4 页极简汇报 PPT](deliverables/GPU_Kernel经验机制与延伸验证_20261211.pptx)** ｜ 📊 **[10+5 聚焦汇报 PPT](deliverables/GPU_Kernel可信经验迁移_聚焦精简汇报_20261210.pptx)** ｜ 🔎 **[全库文档核验台账](docs/DOCUMENT_AUDIT_20261208.md)**  
> **评测核心纪律**：纯 IEEE FP32（`allow_tf32=False`）· `64 MiB` L2 Flush（16M × int32）· 严格 LOTO（Leave-One-Task-Out）· 零外人 GPU 干扰重测守卫 · 零选择性报喜

---

## 一、核心科研成果与最新进展（截至 2026-12-12）

| 阶段 / 维度 | 核心指标与结论 | 代码与证据入口 |
|---|---|---|
| **HardGate v3 → v3.3 防作弊与对抗门禁** | 静态 AST + 运行时 `TorchDispatchMode` + **6 类极端数值分布**（含 `outlier_500` / `high_offset_low_var` / `impulse_2p30`）+ 非连续 OOD + 64 MiB L2 Flush；回扫 **51** 个历史优胜核捕获 **5/5** INT8 IMMA 走私（0 误伤）；新增 `l3_fusion_verified` 整网融合门禁（纯 FP32 + `≥1` `@triton.jit` 启动 + `>1.02×` 端到端真提速） | [`hard_gate_v33.py`](starmind_v22_hg32/hardgate/hard_gate_v33.py) · [`strict_universal_final_eval.py`](starmind_v22_hg32/hardgate/strict_universal_final_eval.py) · [`HARDGATE_V3_V32_SPEC.md`](starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md) |
| **Experience v2.2 → v2.3 可信自进化机制** | 三关去伪入库 + 算法/硬件微架构解耦 + 远域零先验留白 + **跨 Episode 整题级硬限流动态救援**（L1/L2 `≤2` 次 / `≤4` 卡，L3 `≤3` 次 / `≤5` 卡）+ 分级探索分界（L1 `1导+1自由` / L2 `1导+2自由` / L3 `2导+3自由`）；A30 访存归约稳居 **`90%–96.2%` HBM Roofline**，`L2_P99` 纯 Triton 零 cuBLAS 正面超越官方库（`1.049×`） | [`experience_v2_v23.py`](starmind_v22_hg32/experience/experience_v2_v23.py) · [`EXPERIENCE_MECHANISM_DESIGN.md`](starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md) · [`test_v23_hg33_kb250.py`](starmind_v22_hg32/tests/test_v23_hg33_kb250.py) |
| **Wave A 18/18 消融 × 同卡 6/6 胜 `torch.compile`** | 同条件三臂消融（`EXP_OFF / FLAT_LOTO / V22_LOTO × 6 题`）：纯 Triton 通过率从 **4/6 → 6/6**，并暴露“无上限动态注入上下文过载”边界（直接催生 v2.3 节流）；100% 空闲 A30 同卡对标 `torch.compile (Inductor)` **6/6 全胜**：`L1_P44 1.671×`、`L1_P40 1.544×`、`L1_P47 1.167×`、`L1_P48 1.140×`、`L1_P88 1.018×`、`L2_P99 1.004×` | [`results/waveA_3arm_ablation_20261208/`](results/waveA_3arm_ablation_20261208/) · [`fig6_waveA_3arm_ablation.png`](deliverables/assets_20261208/fig6_waveA_3arm_ablation.png) · [`fig7_vs_torch_compile.png`](deliverables/assets_20261208/fig7_vs_torch_compile.png) |
| **四代 GPU 跨架构迁移与锁频归因** | 覆盖 **Volta V100S (`1134 GB/s`, SM70) / Turing T4 (`320 GB/s`, SM75) / Ampere A30 (`933 GB/s`, SM80) / Ada L4 (`300 GB/s`, SM89)**：访存 L1 跨 4 代零样本稳居 `73%–96%` Roofline；L2 融合核在更高带宽的 V100S 退化至 `0.78×–0.88×`，证实根因是 `cp.async` 流水线差异而非带宽；**Ada L4 参数化闭环将退化核从 `0.978×` 救回至 `1.004×`**；同步实锤集群 `930 vs 1440 MHz` 锁频偏差 | [`results/cross_gpu_20261208/`](results/cross_gpu_20261208/) · [`fig5_4gpu_2x2_decoupling.png`](deliverables/assets_20261208/fig5_4gpu_2x2_decoupling.png) · [`fig8_clock_lock_diag.png`](deliverables/assets_20261208/fig8_clock_lock_diag.png) |
| **GPU-Wiki 852→47 纯净人工专家库** | 对 852 条 `gpu-wiki` 原始记录执行三阶段清洗：0-Token 确定性预筛剔除 478 条非 A30/非 Triton/低精度噪声（`852→374`）→ 强模型语义提纯改写 → 0-Token 防污染后检（0 泄露），产出 **47 张纯 FP32 A30 Triton 人工专家卡** | [`curate_gpu_wiki_a30.py`](starmind_v22_hg32/experience/curate_gpu_wiki_a30.py) · [`human_wiki_a30_triton_v1.json`](starmind_v22_hg32/experience/bank/human_wiki_a30_triton_v1.json) |
| **KernelBench 全量 250 题 × 4 臂大规模实验（运行中）** | 覆盖 **L1 (100) + L2 (100) + L3 (50) = 250 题**，50 波分层交错运行 `EXP_OFF / HUMAN_WIKI / V23_HYBRID`（Stage 1，750 跑）→ `V23_SELF_EVO`（Stage 2，250 跑）；分级强化预算 `L1 4.5M / L2 8.0M / L3 12.0M`，配套 **94% 缓存命中**双云故障转移代理、V3 动态按需显存锁卡（空闲 `23.5 GiB` / 评测 `18 GiB` + 零干扰重测）与 Telegram 实时战报 | [`run_kb250_unattended_campaign.py`](scripts/starmind_v22_20261208/run_kb250_unattended_campaign.py) · [`tg_kb250_reporter.py`](scripts/starmind_v22_20261208/tg_kb250_reporter.py) · [`dryrun_250_tasks.py`](scripts/starmind_v22_20261208/dryrun_250_tasks.py) |

---

## 二、仓库目录导航

* **`docs/`** — 项目总结与审计文档：
  * [**项目文档与简历/面试素材总览（2026-12-12）**](docs/RESUME_PROJECT_SUMMARY_20261212.md)
  * [全库文档核验与清理台账](docs/DOCUMENT_AUDIT_20261208.md)
* **`starmind_v22_hg32/`** — 核心算法与门禁模块（**14/14 零 GPU 单元测试全绿**）：
  * `hardgate/` — `hard_gate_v33.py`、`pre_eval_smoke_guard.py`、`strict_universal_final_eval.py`、冻结 v3/v3.2 规格
  * `experience/` — `experience_v2_v23.py`（整题限流 + 250 题 AST 算子分类 + 4 臂统一路由）、`curate_gpu_wiki_a30.py`、`bank/human_wiki_a30_triton_v1.json`（47 张纯净人工专家卡）与 64 张历史净卡库
  * `patches/` — `baseline_pi_extension_v23.patch`（Pi 扩展层节流与 L3 融合提示补丁）
  * `tests/` — `test_starmind_v22_hg32.py`（5/5 PASS）、`test_v23_hg33_kb250.py`（9/9 PASS）
* **`scripts/`** — 大规模实验编排、严格评测与图表/PPT 复现脚本：
  * [`scripts/starmind_v22_20261208/`](scripts/starmind_v22_20261208/) — `run_kb250_unattended_campaign.py`（KB250 多卡总控与零干涉后审）、`tg_kb250_reporter.py`（Telegram 战报守护）、`dryrun_250_tasks.py`、Stage A/B 与跨卡评测脚本
  * [`scripts/deliverables_20261208/`](scripts/deliverables_20261208/) — 统一单卡 `torch.compile` 基准（`warmup=10, trials=100` + 锁频守卫）及全部 PPT/图表复现脚本
* **`deliverables/`** — 组会 / 答辩汇报成品：
  * [4 页极简人话版 PPT（`2026-12-11`）](deliverables/GPU_Kernel经验机制与延伸验证_20261211.pptx) ｜ [4 页口播讲稿](deliverables/GPU_Kernel经验机制与延伸验证_4页极简人话讲稿_20261210.md)
  * [10+5 聚焦精简版 PPT（`2026-12-10`）](deliverables/GPU_Kernel可信经验迁移_聚焦精简汇报_20261210.pptx) ｜ [聚焦讲稿](deliverables/GPU_Kernel可信经验迁移_聚焦精简讲稿_20261210.md)
  * [16 页完整历程终版 PPT（`2026-12-08`）](deliverables/GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx) ｜ [16 页完整讲稿](deliverables/GPU_Kernel进化优化_15页PPT逐页完整讲稿_20261208.md) ｜ [交互式 HTML 看板](deliverables/科研探索与实验汇报看板_20261208.html)
* **`results/`** — 全部结构化实测结果、Wave A 14 个严格合规优胜 Triton 内核源码、四代 GPU 跨卡数据与 Stage A 50-Run 审计归档。

---

## 三、快速复现零 GPU 单元测试

```bash
python -m unittest \
  starmind_v22_hg32/tests/test_starmind_v22_hg32.py \
  starmind_v22_hg32/tests/test_v23_hg33_kb250.py
```

---

## 四、安全与红线规范

* **绝对零凭据入库**：`.gitignore` 强制排除所有 API Key、Telegram Bot 凭据及大体积运行缓存（`docs/Key.txt`、`.secrets/`、`auth.json`、`*.key`、`.env*`、`runs/`、`logs/`、`backups/`、`*.ncu-rep` 等）；每次提交前执行全量敏感字段正则扫描。
* **冻结评测基准零修改**：共享服务器上的外部冻结目录、队友目录及冻结 `hard_gate.py` / `evaluate.py`（SHA-256 校验）均严格只读，零覆盖。
