# 文档逐篇核验与清理台账（2026-12-09）

> **核验范围**：对 `yjx_kernel` 全仓库全部 `101` 份文档/报告/制品文件逐一核对，清理 **`68`** 份已过时或重复的 10–11 月过程交接/暂停/预检微报告与重复副本（仍完整保留在 Git 历史提交 `51f6af2` 中可回溯），保留并逐篇核验 **`37`** 份直接对应本项目「最初目的、硬性要求、核心架构与实证成果」的权威文档（外加本核验台账与根路径 [`ROADMAP.md`](../ROADMAP.md)）。

---

## 一、全部保留文档逐篇核验表（37 篇 + 2 篇新增导航）

### A. 顶层导航与总路线图（3 篇）
| 文档路径 | 基准日期 | 与当前项目的直接对应关系 | 核验状态 |
|---|---|---|---|
| [`README.md`](../README.md) | 2026-12-09 | 仓库总入口：汇总截至 `2026-12-08 21:00 CST` 六大核心实证结果与完整目录索引 | ✅ 已核验并对齐最新口径 |
| [`ROADMAP.md`](../ROADMAP.md) | 2026-12-09 | **全量要求映射路线图**：逐条映射最初 35 项硬要求（`R01`–`R35`）及跨架构/反作弊目标至代码、数据、图表与下一步行动 | ✅ 新增核心文档 |
| [`docs/DOCUMENT_AUDIT_20261208.md`](DOCUMENT_AUDIT_20261208.md) | 2026-12-09 | 本文：全库文档逐篇对应核验与 68 份冗余文档清理台账 | ✅ 新增核验台账 |

### B. 最初目的、35 项硬要求与文献来源（5 篇）
| 文档路径 | 基准日期 | 与当前项目的直接对应关系 | 核验状态 |
|---|---|---|---|
| [`docs/04-背景与术语.md`](04-背景与术语.md) | 2026-10-22 | **课题最初定义**：确立「跨任务经验迁移驱动的 GPU Kernel 优化智能体」命题、5 字段经验卡规范、严于官方 KernelBench 的纯 FP32 评测口径与术语表 | ✅ 保留为立项原点（注：文末第 8 节 10 月进度仅作历史基线，最新进度以 `README.md` 与 `ROADMAP.md` 为准） |
| [`reviews/requirements-review.md`](../reviews/requirements-review.md) | 2026-11-08 | **最初 35 项硬要求母本（`R01`–`R35`）**：定义 C0–C3 对照、防泄漏闭包、防作弊、双基线（Eager + `torch.compile`）、GM/`fast_p`/单位成功成本与 `$26` 预算护栏 | ✅ 保留为 `ROADMAP.md` 逐条对标母本 |
| [`docs/supplemental-experience-preregistration.md`](supplemental-experience-preregistration.md) | 2026-11-10 | 失败诊断正交消融与配对随机选卡预注册草案（直接对应 `R06`/`R07`/`R11` 及 Wave A / v2.3 后续消融设计） | ✅ 保留为设计依据 |
| [`docs/papers/论文与官方实现证据.md`](papers/论文与官方实现证据.md) | 2026-11-08 | KernelBench / Atrex (AKA) / GEAK 等上游论文与官方实现核实证据（对应 `R01`/`R25` 文献溯源） | ✅ 保留为文献锚点 |
| [`docs/papers/gpt-6.1-sol_模型与分词器核实.md`](papers/gpt-6.1-sol_模型与分词器核实.md) | 2026-11-08 | `gpt-6.1-sol` 模型与 `o200k_base` 分词器来源核实（对应 `R08`/`R10`） | ✅ 保留为工具链依据 |

### C. 早期原型协议、独立工程验收与 11 月因果诊断（11 篇）
| 文档路径 | 基准日期 | 与当前项目的直接对应关系 | 核验状态 |
|---|---|---|---|
| [`experiments/E001-swish-baseline/README.md`](../experiments/E001-swish-baseline/README.md) | 2026-10-27 | 首个端到端 Swish (`L1_P25`) GPU 基线复测样本（`39.10 → 15.60 ms, 2.51×`） | ✅ 保留为历史首例 |
| [`harness/README.md`](../harness/README.md) | 2026-11-08 | Harness v1 评测合同与 API 成本预留账本规范（对应 `R19`–`R23`, `R28`） | ✅ 保留为评测模块文档 |
| [`agent/RUNTIME_REVIEW.md`](../agent/RUNTIME_REVIEW.md) | 2026-11-08 | 静态歧义审核接口规范（对应 `R16` 静态审核） | ✅ 保留为模块文档 |
| [`memory/README.md`](../memory/README.md) | 2026-11-08 | 最小经验库 v0.2.0 结构、血缘闭包与冻结快照机制（对应 `R12`–`R14`） | ✅ 保留为模块文档 |
| [`memory/BACKEND_INTERFACE.md`](../memory/BACKEND_INTERFACE.md) | 2026-11-08 | Memory 后端只读检索与写回接口契约 | ✅ 保留为模块文档 |
| [`memory/FIXED_PROTOCOL.md`](../memory/FIXED_PROTOCOL.md) | 2026-11-08 | **C3 固定长度精确 Token 注入协议 v1**（直接实现 `R07`/`R08` 等长对照要求） | ✅ 保留为核心协议 |
| [`reviews/c3-fixed-protocol-review.md`](../reviews/c3-fixed-protocol-review.md) | 2026-11-08 | C3 固定长度协议独立 10/10 CPU 验收记录 | ✅ 保留为验收证据 |
| [`reviews/fallback-review.md`](../reviews/fallback-review.md) | 2026-11-08 | 历史候选 PyTorch fallback 独立复核（直接催生 `HardGate v3` 的 `TorchDispatchMode` 拦截） | ✅ 保留为立项动机证据 |
| [`reviews/v5-final-review.md`](../reviews/v5-final-review.md) | 2026-11-08 | `L1_P47` v5 独立进程评测、100 轮中位数与双基线工程验收通过记录（对应 `R19`–`R23`） | ✅ 保留为验收证据 |
| [`results/causal_diagnosis_20261110/causal_transfer_report_20261110.md`](../results/causal_diagnosis_20261110/causal_transfer_report_20261110.md) | 2026-11-10 | **关键转折点**：11 月 `72/72` Matrix-v1 因果诊断，揭示空池/缺失败卡/C3 同卡问题，直接驱动后续 **Experience v2.1 → v2.2** 架构重构 | ✅ 保留为核心因果证据 |
| [`results/causal_diagnosis_20261110/causal_transfer_report_20261110.html`](../results/causal_diagnosis_20261110/causal_transfer_report_20261110.html) | 2026-11-10 | 上述 11 月因果诊断的可视化 HTML 版本 | ✅ 配套保留 |

### D. Phase 1–2 冻结核心系统与全量战报（`starmind_v22_hg32/`，11 篇）
| 文档路径 | 基准日期 | 与当前项目的直接对应关系 | 核验状态 |
|---|---|---|---|
| [`starmind_v22_hg32/README.md`](../starmind_v22_hg32/README.md) | 2026-11-29 | 冻结模块化核心包说明与文件清单 | ✅ 对应核心实现 |
| [`starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md`](../starmind_v22_hg32/HARDGATE_V3_V32_SPEC.md) | 2026-11-29 | **HardGate v3 + v3.2 完整规格**（AST + `TorchDispatchMode` + INT8 反走私 + 4 分布极限压测，对应 `R16`–`R18`） | ✅ 核心规格 |
| [`starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md`](../starmind_v22_hg32/EXPERIENCE_MECHANISM_DESIGN.md) | 2026-11-29 | **Experience v2.0 → v2.1 → v2.2 设计文档**（3-Gate 净卡 + 硬件模板渲染 + 4 桶救援 + 主动留白） | ✅ 核心规格 |
| [`starmind_v22_hg32/FINAL_RESEARCH_REPORT_20261129.md`](../starmind_v22_hg32/FINAL_RESEARCH_REPORT_20261129.md) | 2026-11-30 | Round 1–2 + 51-Winner 回扫 + Colab L4/T4 完整研究报告（附 SHA-256 冻结校验） | ✅ 核心里程碑报告 |
| [`starmind_v22_hg32/patches/FROZEN_SHA256.txt`](../starmind_v22_hg32/patches/FROZEN_SHA256.txt) | 2026-11-29 | `hard_gate.py` 与 `evaluate.py` 不可篡改 SHA-256 校验指纹（对应 `R18`/`R31`） | ✅ 核心防篡改凭证 |
| [`starmind_v22_hg32/reports/HARDGATE_V32_BACKSCAN_SUMMARY_20261129.md`](../starmind_v22_hg32/reports/HARDGATE_V32_BACKSCAN_SUMMARY_20261129.md) | 2026-11-29 | 51-Winner 全量回扫明细（41 STRICT_CLEAN / 5 INT8 捕获 / 0 误伤） | ✅ 原始数据证据 |
| [`starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md`](../starmind_v22_hg32/reports/CAMPAIGN_V21_24H_SUMMARY_20261129.md) | 2026-11-29 | A30 `v2.1` 36-run 24h 多卡与 Wave 3 零经验自举汇总 | ✅ 原始数据证据 |
| [`starmind_v22_hg32/reports/CAMPAIGN_V22_OVERNIGHT_SUMMARY_20261129.md`](../starmind_v22_hg32/reports/CAMPAIGN_V22_OVERNIGHT_SUMMARY_20261129.md) | 2026-11-29 | A30 `v2.2` 过夜多卡与 Queue C 20/20 动态救援汇总 | ✅ 原始数据证据 |
| [`starmind_v22_hg32/reports/CAMPAIGN_R2_CLOSURE_SUMMARY_20261129.md`](../starmind_v22_hg32/reports/CAMPAIGN_R2_CLOSURE_SUMMARY_20261129.md) | 2026-11-29 | A30 Round 2 闭合（`L2_P99` 纯 FP32 + `L1_P44` 修复负迁移 4/4 CLEAN） | ✅ 原始数据证据 |
| [`starmind_v22_hg32/reports/COLAB_R2_CLOSURE_SUMMARY.md`](../starmind_v22_hg32/reports/COLAB_R2_CLOSURE_SUMMARY.md) | 2026-11-29 | Colab T4 9/9 零样本与 L4 `v2.2` 配对闭合 | ✅ 原始数据证据 |
| [`starmind_v22_hg32/reports/COLAB_V3_OVERNIGHT_SUMMARY_20261130.md`](../starmind_v22_hg32/reports/COLAB_V3_OVERNIGHT_SUMMARY_20261130.md) | 2026-11-30 | Colab Wave 3 过夜多卡多模型与 L4 `L2_P99 1.0043×` 闭环翻转记录 | ✅ 原始数据证据 |

### E. 2026-12-08 终版实测结果与汇报成品（9 篇）
| 文档路径 | 基准日期 | 与当前项目的直接对应关系 | 核验状态 |
|---|---|---|---|
| [`results/cross_gpu_20261208/V100S_XVAL_20261208_SUMMARY.md`](../results/cross_gpu_20261208/V100S_XVAL_20261208_SUMMARY.md) | 2026-12-08 | 华为云 Volta V100S (`1134 GB/s`, SM 7.0) 19/19 跨卡验证（完成四代 2×2 解耦） | ✅ 最新一手实测 |
| [`results/cross_gpu_20261208/L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md`](../results/cross_gpu_20261208/L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md) | 2026-12-08 | Colab Ada L4 扩展 9 核验证（`L2_P12 1.061×` / `L2_P86 1.037×` 正迁 vs `L2_P99` 全退化） | ✅ 最新一手实测 |
| [`results/cross_gpu_20261208/HIGHEND_XVAL_20261208_SUMMARY.md`](../results/cross_gpu_20261208/HIGHEND_XVAL_20261208_SUMMARY.md) | 2026-12-08 | 高阶 Colab GPU (`A100/G4/H100`) 配额与实测状态记录 | ✅ 最新实测记录 |
| [`results/stageA_ryan50_audit_20261208/STAGE_A_SUMMARY.md`](../results/stageA_ryan50_audit_20261208/STAGE_A_SUMMARY.md) | 2026-12-08 | Stage A 50 候选只读严格重评对照总结 | ✅ 最新一手审计 |
| [`results/waveA_3arm_ablation_20261208/WAVE_A_3ARM_SUMMARY.md`](../results/waveA_3arm_ablation_20261208/WAVE_A_3ARM_SUMMARY.md) | 2026-12-08 | Wave A `18/18` 正式三臂受控消融全量汇总（配套 JSON 与 14 个优胜核及空闲 GPU 0 `vs torch.compile` 基准） | ✅ 最新一手实测 |
| [`deliverables/GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx`](../deliverables/GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx) | 2026-12-09 | 最终 16 页 16:9 汇报 PPTX（涵盖 Phase 0 2×2、主体 5 阶段、8 张 300-DPI 图、锁频破案、对抗审计与极简框架展望） | ✅ 终版汇报成品 |
| [`deliverables/GPU_Kernel进化优化_15页PPT逐页完整讲稿_20261208.md`](../deliverables/GPU_Kernel进化优化_15页PPT逐页完整讲稿_20261208.md) | 2026-12-09 | 对应 16 页 PPT 的完整逐页口播讲稿 + 4 个高压 Q&A 备查 | ✅ 终版汇报成品 |
| [`deliverables/科研探索与实验成果总汇报_20261208.md`](../deliverables/科研探索与实验成果总汇报_20261208.md) | 2026-12-08 | 00:39 阶段深度总汇报（顶部已补充 21:00 终版增量与锁频/`64 MiB` 校准声明） | ✅ 已校准无矛盾 |
| [`deliverables/科研探索与实验汇报看板_20261208.html`](../deliverables/科研探索与实验汇报看板_20261208.html) | 2026-12-08 | 交互式实验数据看板 HTML | ✅ 配套成品 |

---

## 二、本次清理的 68 份冗余/过时 10–11 月文档明细

> 所有清理文件均保留在 Git 历史提交 `51f6af2` 中，仅从当前活跃工作树移除以消除口径冲突与目录冗余：

1. **根目录过期 11 月状态/交接/角色章程（6 份）**：`AGENTS.md`、`HANDOFF.md`、`LEADER_PLAYBOOK.md`、`NEED_FROM_ME.md`、`REPORT.md`、`STATUS.md`。
2. **`docs/` 过期 10–11 月环境探针、一次性执行口径与交接快照（14 份）**：`docs/00-目录检查与写入.md`、`docs/01-实验脚本与启动.md`、`docs/01_环境与选型.md`、`docs/02-负载监测与预算.md`、`docs/02_队友进展.md`、`docs/03-版本控制.md`、`docs/decisions.md`、`docs/execution-clarifications-20261108.md`、`docs/experiments.md`、`docs/peer_pi_direct_request_20261112.md`、`docs/队友差异与纠错.md`、`docs/阶段交接_20261108.md`、`docs/papers/验证与交付记录_20261108.md`、`docs/papers/基线fallback证据与Verifier交接.md`。
3. **子模块 11 月 8 日暂停交接与原始文本日志（11 份）**：`agent/README.md`、`harness/INTEGRATION.md`、`harness/PREFLIGHT_HANDOFF.md`、`integration/PAUSE_HANDOFF.md`、`integration/README.md`、`integration/RUNTIME_REVIEW_HANDOFF.md`、`integration/validation-local.txt`、`memory/PAUSE_HANDOFF.md`、`memory/UPSTREAM_NOTES.md`、`memory/test_results.txt`、`memory/verifier_suite_recheck.txt`。
4. **`experiments/` 过时 10 月 27 日空索引与模板（2 份）**：`experiments/INDEX.md`、`experiments/_TEMPLATE/README.md`。
5. **`results/verification_20261109_1925/` 11 月 9 日重复核查副本（7 份）**：`README.md`、`corrected-experiment-report.md`、`findings.md`、`local-handoff.md`、`local-status.md`、`original-experiment-report.md`、`overview.html`。
6. **`reviews/` 11 月 8 日中间预检 v1–v4 及暂停微复核（20 份）**：`CURRENT_STATUS.md`、`FINAL_HANDOFF.md`、`compile-boundary-fix-review.md`、`contract-resumed-review.md`、`cuda-namespace-probes-review.md`、`freeze-review.md`、`implementation-review.md`、`input-generation-review.md`、`ncu-preflight-review.md`、`persistent-worker-wiring-review.md`、`preflight-sum-20261108-a1-review.md`、`preflight-v1-review.md`、`preflight-v2-review.md`、`preflight-v3-review.md`、`preflight-v4-review.md`、`proc-boundary-fix-review.md`、`profiler-session-v1-review.md`、`trace-hardened-review.md`、`trace-scope-revision-review.md`、`v5-batch-version-review.md`。
7. **`deliverables/assets_20261208/` 与 `results/` 重复的 8 份总结/JSON 副本（8 份）**：`HIGHEND_XVAL_20261208_SUMMARY.md`、`L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md`、`V100S_XVAL_20261208_SUMMARY.md`、`WAVE_A_3ARM_SUMMARY.md`、`l4_extended_l2_xval_20261208_manifest.json`、`v100s_xval_20261208_results.json`、`waveA_3arm_manifest.json`、`waveA_gpu0_unified_with_compile_20261208.json`（均保留唯一权威副本于 `results/`，`assets_20261208/` 专注保留 8 张 300-DPI 图表与 `computed_stats.json`）。
