# yjx_kernel — 大模型进化式 GPU Triton Kernel 优化研究仓库

> **同步与核查口径**：`2026-12-09`（已清理 68 份过时 10–11 月过程文档，全库 37 篇保留文档逐篇核验完毕；远端 SSH ↔ 本地 ↔ GitHub `main` 一致）  
> **核心导航**：🗺️ **[全量 35 项要求映射与演进路线图 (`ROADMAP.md`)](ROADMAP.md)** ｜ 🔎 **[全库文档逐篇核验与清理台账 (`docs/DOCUMENT_AUDIT_20261208.md`)](docs/DOCUMENT_AUDIT_20261208.md)** ｜ 📊 **[15 页终版汇报 PPTX](deliverables/GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx)** ｜ 🎤 **[逐页完整讲稿](deliverables/GPU_Kernel进化优化_15页PPT逐页完整讲稿_20261208.md)**  
> **评测核心纪律**：纯 IEEE FP32（`allow_tf32=False`）· `64 MiB` L2 Flush（16M × int32）· 严格 LOTO（Leave-One-Task-Out）· 零选择性报喜（同步公开全部失败边界与集群锁频排查）

---

## 一、核心成果速览（截至 2026-12-08）

| 阶段 / 维度 | 核心指标与结论 | 原始证据入口 |
|---|---|---|
| **HardGate v3 + v3.2 反作弊体系** | 回扫 **51** 个历史优胜核：**41/51** 严格合规，**5/5** 精准捕获 INT8 IMMA 走私（表面 `2.84×–15.11×`，`outlier_500` 误差高达 `6.24e+4`），良性误伤 **0/6**；经验库清洗提纯为 **64 张纯 FP32 净卡** | [`starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md`](starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md) · [`fig1_hardgate_backscan.png`](deliverables/assets_20261208/fig1_hardgate_backscan.png) |
| **Experience v2.2 & 0 经验自举** | A30 同家族访存归约稳居 **`90%–96.2%` HBM Roofline**；`L2_P99` 纯 FP32（禁 `aten.mm` / 禁 INT8）正面超越 cuBLAS（`1.0492×`）；Wave 3 零先验冷启动 **6/6** 全通，净卡自生长 `0 → 14` 张，首次晋升 Token **`-68.0%`** | [`starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md`](starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md) · [`fig3_l2p99_and_bootstrapping.png`](deliverables/assets_20261208/fig3_l2p99_and_bootstrapping.png) |
| **四代 GPU 2×2 架构解耦** | 覆盖 **Volta V100S (`1134 GB/s`, SM 7.0) / Turing T4 (`320 GB/s`, SM 7.5) / Ampere A30 (`933 GB/s`, SM 8.0) / Ada L4 (`300 GB/s`, SM 8.9)**：访存 L1 跨 4 代零样本稳居 `73%–96%` Roofline；L2 计算融合在无 `cp.async` 的 V100S 全员退化 (`0.775×–0.883×`)，证实退化根因是微架构流水线而非带宽；**Ada L4 `v2.2 [ada/l4]` 闭环将 `L2_P99` 从 `0.9782×` 翻转回 `1.0043×`** | [`results/cross_gpu_20261208/`](results/cross_gpu_20261208/) · [`fig5_4gpu_2x2_decoupling.png`](deliverables/assets_20261208/fig5_4gpu_2x2_decoupling.png) |
| **Wave A 18/18 正式三臂消融** | 同底座严格对照 `EXP_OFF / FLAT_LOTO / V22_LOTO × 6 题`：`FLAT_LOTO` **6/6** PureTriton（5/6 双门禁）综合通过率最高；`V22_LOTO` 拿下 `L1_P40` 最快单核（`1.045 ms`）与 `L1_P88` 最低成本（`3.01M` Token / `9.00×`），同时坦诚暴露 `L2_P99` 5 次动态注入上下文过载与 `L1_P48` OOD 分支缺陷 | [`results/waveA_3arm_ablation_20261208/`](results/waveA_3arm_ablation_20261208/) · [`fig6_waveA_3arm_ablation.png`](deliverables/assets_20261208/fig6_waveA_3arm_ablation.png) |
| **同卡对标 `torch.compile (Inductor)`** | 100% 空闲 A30 GPU 0（40 轮中位数 + `p10/p90`）**6/6 全胜 `torch.compile (default)`**：`L1_P44 1.671×`、`L1_P40 1.544×`、`L1_P47 1.167×`、`L1_P48 1.140×`、`L1_P88 1.018×`、`L2_P99 1.004×`（纯 Triton 零 cuBLAS，达实频算力上限 **`92.79%`**） | [`waveA_gpu0_unified_with_compile_20261208.json`](results/waveA_3arm_ablation_20261208/waveA_gpu0_unified_with_compile_20261208.json) · [`fig7_vs_torch_compile.png`](deliverables/assets_20261208/fig7_vs_torch_compile.png) |
| **锁频破案 × 独立对抗审计** | 实锤集群 A30 `G0/1/3` 满载锁频 **`930 MHz`** vs `G2` 睿频 **`1440 MHz`**（`1.548×` 频差，四卡 HBM 同为 `1215 MHz`），校准满频口径 `L1_P40≈10.3×`、`L1_P44≈4.9×`、`L1_P88 9.00×` 跨频不变；GPT-6.2-Sol 独立对抗审计 6 核 **0 作弊 / 0 违物理**，沉淀 4 项极端边界进入 HardGate v3.3 | [`fig8_clock_lock_diag.png`](deliverables/assets_20261208/fig8_clock_lock_diag.png) |

---

## 二、仓库目录导航

* **`deliverables/`** — 最终汇报成品（可直接用于答辩/组会）：
  * [15 页完整汇报 PPTX（终版）](deliverables/GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx)
  * [15 页 PPT 逐页完整口播讲稿（含高频 Q&A）](deliverables/GPU_Kernel进化优化_15页PPT逐页完整讲稿_20261208.md)
  * [科研探索与实验成果总汇报（Markdown）](deliverables/科研探索与实验成果总汇报_20261208.md)
  * [交互式实验汇报看板（HTML）](deliverables/科研探索与实验汇报看板_20261208.html)
  * [`deliverables/assets_20261208/`](deliverables/assets_20261208/) — 全部 8 张 300-DPI 论文/汇报级高清图表与同步汇总数据
* **`starmind_v22_hg32/`** — 冻结版核心实现制品（HardGate v3/v3.2、Experience v2.1/v2.2、64 张纯 FP32 净卡库、跨卡 Colab 脚本、单测与补丁）
* **`results/`** — 全部结构化实测结果与审计归档：
  * [`results/waveA_3arm_ablation_20261208/`](results/waveA_3arm_ablation_20261208/) — Wave A `18/18` 汇总、manifest、同卡 `vs torch.compile` 基准及全部 **14 个通过严格门禁的 Wave A 优胜 Triton 内核源码**（`promoted_kernels/`）
  * [`results/cross_gpu_20261208/`](results/cross_gpu_20261208/) — Ada L4 扩展 9 核与华为云 Volta V100S 19 核全量结果
  * [`results/stageA_ryan50_audit_20261208/`](results/stageA_ryan50_audit_20261208/) — Stage A 50-Run 只读严格回扫总结
  * 历史 2026-11 矩阵汇总 CSV / JSON 保留在 `results/` 根目录（超大原始运行日志目录由 `.gitignore` 排除）
* **`scripts/`** — 实验编排、严格评测、跨卡同步与图表/PPT 构建脚本：
  * [`scripts/starmind_v22_20261208/`](scripts/starmind_v22_20261208/) — 统一单卡 `torch.compile` 基准、Stage A/B 编排器、L4/V100S 跨卡评测、HardGate v3.2 与 Experience v2.2 源码
  * [`scripts/deliverables_20261208/`](scripts/deliverables_20261208/) — 4 张新 300-DPI 图表与 15 页 PPTX 全自动复现脚本
* **`docs/` · `experiments/` · `agent/` · `harness/` · `integration/` · `memory/`** — 早期（2026-10 至 2026-11）基线架构、文档与试点代码完整留档（敏感凭据与原始大日志已由 `.gitignore` 严格隔离）。

---

## 三、安全与同步规范

* `.gitignore` 强制排除所有密钥与敏感凭据（`docs/Key.txt`、`.secrets/`、`auth.json`、`*.key`、`.env*` 等）以及大体积运行缓存（`runs/`、`logs/`、`backups/`、`vendor/`、`*.zip`、`*.tar.gz`、`*.ncu-rep`）。
* 任何涉及共享服务器上的只读外部目录（如 `/data/weiruiyang2024/starmind/`、队友目录及冻结评测基准）均未做修改或纳入本仓库覆盖。
