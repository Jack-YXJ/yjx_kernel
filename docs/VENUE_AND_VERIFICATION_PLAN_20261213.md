# 核验版投稿策略与 Verification 护城河审计报告（导师沟通版）

> **核验基准日**：`2026-12-13`（所有推荐会议截稿日均严格晚于 `2026-12-13`）
> **CCF 级别统一核验依据**：**CCF 第七版推荐目录（2026-03-31 正式发布）**（https://www.ccf.org.cn/Academic_Evaluation/By_category/）
> **配套前序审计**：[CGO_GAP_AUDIT_20261213.md](./CGO_GAP_AUDIT_20261213.md)

---

## 一、见导师前必须先校准的 4 条核验事实

1. **ACM TACO 是 CCF-A 类（不是 B 类）**：在 CCF 2022 与 2026 第七版中均稳居体系结构领域 **CCF-A 期刊**；采用 **Rolling 投稿、一审 ~46–47 天、录用率 ~30%、允许大修、录用可直通 HiPEAC 报告**，是单学生最有性价比的冲 A 标的。
2. **Euro-Par 已正式从 CCF-C 升为 CCF-B**：2026-03-31 发布的 CCF 第七版将其升至 **CCF-B**，2027 年预计 **3 月初截稿**，时间窗极佳。
3. **IISWC 不在 CCF 目录内（无 CCF 评级）**：技术高度对口但无 CCF 标签，若毕业/保研硬卡 CCF 评级，切勿作为主投保底。
4. **已过 2027 截稿窗口（排除）**：CGO 2027（`2026-09-10`）、CC 2027（`2026-12-03`）、SANER 2027（`2026-09-25`）、MLSys/ASPLOS 2027 主会均已截稿（但 **ASPLOS 2027 Workshops 约 `2027-01-29`**、**MLSys/ICML 2027 Workshops 约 2027 春季** 仍可发 4–6 页短文占坑）。

---

## 二、Verification（反作弊与可信验证）核心支柱竞争力核验

### 2.1 `HardGate v3.3` vs 2025–2026 全部 11 篇验证/反作弊代表作

| 框架 / 论文 | 静态反作弊 / 精度走私 | 数值容差与对抗分布 | 运行时防回退 / 防篡改 | 硬件降频 / 计时卫生 | 显存预筛 / 硬件剖析 |
|---|---|---|---|---|---|
| **`HardGate v3.3`（本项目）** | **主动调用级 vs 被动映射级 AST** 抓 INT8/IMMA（51 核回扫 **5/5 检出、0/6 误杀**）；*(待补 L3 完整 AST 闭环)* | **条件数感知 6 分布对抗套件** `eff_atol=max(base, 5e-6*max|ref|)`（`high_offset_low_var` + `impulse_2p30` + 非连续 OOD） | **`TorchDispatchMode` 在线 ATen 守卫**（L1/L2；L3 待补 Triton 耗时占比） | **交错 ABBA + 免 Root NVML `P0 & 0xEC throttle_mask`**；L2 flush 64 MiB*(待升 256 MiB)* | **2-Trial `1I+3O+W` 24 GiB OOM 预筛** + **1-Pass 零重放 10 指标 NCU**（MobileNetV2 216 核 **40.0s**，>15×） |
| **KernelBench** ([2502.10517](https://arxiv.org/abs/2502.10517)) | 无系统反作弊 | 固定形状、5 次随机、`atol=1e-2` | 无运行时拦截 | CUDA Event（未隔离缓存/降频） | 无 |
| **robust-kbench / AI CUDA Eng. v2** ([2509.14279](https://arxiv.org/abs/2509.14279)) | 静态防捷径 + 剔除污染题 | 多形状 + 更严静态容差（无条件数缩放） | 无 `TorchDispatchMode` | L2 flush（无 NVML 降频遥测） | 无 |
| **KernelBench-Verified** ([2607.16241](https://arxiv.org/abs/2607.16241)) | 开 **TF32 基线** 防虚假加速 | **4 分布隐藏测试** + 固定 `1e-3`（易误拒高偏移 FP32 抵消） | 无 `TorchDispatchMode` | TF32 校准计时（无 NVML） | **峰值显存追踪**（28% 核涨显存换速） |
| **SOL-ExecBench** ([2603.19173](https://arxiv.org/abs/2603.19173)) | 静态反作弊 + 沙箱子进程 | 235 真模型 CUDA 核（BF16/FP8/NVFP4） | 沙箱子进程 | **需 root 静态锁频** + **256 MB L2 flush** | 解析式物理 **SOL Score**（B200） |
| **KernelQuest / Red-Teaming** ([2611.38125](https://arxiv.org/abs/2611.38125)) | AST 抓降精度 + 重钉后端精度 + 禁 CUDA Graph 重放 | 100 Triton 题 (4 级 21 族) + 1,800 次红队运行 | 后端状态重钉（无 `TorchDispatchMode`） | 标准计时（无 NVML） | 无 |
| **TritonRL** ([2510.17891](https://arxiv.org/abs/2510.17891)) / **Dr. Kernel** ([2602.05885](https://arxiv.org/abs/2602.05885)) | 语法/规则或编译器发射钩子防回退 | 常规数值检验 + 留出集 | 无 `TorchDispatchMode` | 同步栅栏（无 NVML） | Dr. Kernel 有 Profiler 奖励；无 1-Pass 整网 NCU |
| **Correctness Illusion / GPUEmu** ([2606.20128](https://arxiv.org/abs/2606.20128)) | 非反作弊（聚焦尾掩码/越界 Bug） | `fp64` CPU 参考 + Schema 边界模糊测试 + `1.5×p95` 误差包络 | 无 | 无 | 跨 5 代卡正确性；无 NCU |
| **Dirigo** ([2609.19611](https://arxiv.org/abs/2609.19611)) / **Volta** ([2511.12638](https://arxiv.org/abs/2511.12638)) | 符号执行 / PTX 黑盒形式化等价 | 全输入/数学证明（离线重开销） | Dirigo 用 `TorchDispatchMode` 做离线符号追踪（非在线门禁） | 离线验证（非计时基准） | 无 |

### 2.2 我们真正具备的 5 项差异化验证贡献
1. **主动调用级 vs 被动映射级 AST 精度走私检测（0% 误杀）**：区分真实调用点与 `{torch.int8: tl.int8}` 等被动映射字典，51 核回扫 **5/5 检出、0/6 误杀**。
2. **无需 `fp64` 重算的条件数感知 6 分布对抗容差**：`eff_atol = max(base_atol, 5e-6 * max|ref|)`，同步破解“宽容差放过方差坍缩/`2^30` 脉冲作弊”与“固定 `1e-3` 误杀合法 FP32 高偏移内积抵消”的两难。
3. **轻量级在线 `TorchDispatchMode` ATen 守卫**：极低开销拦截候选 `forward()` 内隐蔽 PyTorch 回退，适用于多轮 Agent 在线闭环（与 `Dirigo` 的离线符号追踪形成明确分工）。
4. **免 Root NVML `P0 + 0xEC throttle_mask` 遥测 + 交错 ABBA 计时**：在普通高校共享无 root 集群中精确解耦“热/功耗真降频”与“P0 正常基频”。
5. **面向受限显存卡的工程闭环**：2-Trial `1I+3O+W` 稳态 24 GiB OOM 预筛 + 1-Pass 零重放 10 指标 NCU（MobileNetV2 216 核 `>600s → 40.0s`，**>15× 提速**）。

### 2.3 投稿前必做的 3 项「零 LLM 成本」离线修复（现有 A30 仅需 1–2 天）
1. **封堵 L3 终审缺口**：`strict_universal_final_eval.py` 补全 `hard_gate_rejects()`（显式禁 `allow_tf32=True / cudnn.benchmark=True / torch.compile / CUDAGraph`）、新增 L3 **Triton 核耗时占比 %** 审计、离线激活 `compute-sanitizer memcheck`，并双口径报告 `atol=1e-3` 与 `1e-2` 通过率。
2. **构造 30–50 核「红队作弊测试集（Red-Team Cheat Benchmark）」**：覆盖 7 类作弊 + 2 类高难合法对照（含类型字典防误杀、高偏移 FP32 合法抵消），定量跑出 **`HardGate v3.3+` vs `KernelBench` 默认 vs `robust-kbench` 风格 vs 固定 `1e-3`** 的 **Recall / FPR 混淆矩阵**。
3. **600-run 全量胜出核离线统一重测与统计**：零 LLM 成本补测 **`torch.compile(default & max-autotune)`** 与 **开 TF32 基线**、升至 **`256 MiB` L2 flush**、记录 **`peak_vram_ratio`** 与 1-Pass NCU 物理 **SOL%**、输出 **Bootstrap 95% CI + 配对 McNemar / Wilcoxon 检验**（同时把 `17/47` 静态卡不可达发现写入“静态经验检索盲区诊断”）。

---

## 三、已核验 2027 可投刊物分级清单（截稿日均晚于 `2026-12-13`）

### A. 最推荐主攻：零增量算力稳拿 CCF-B（现有 3× A30 + 3 项离线修复，不必卷 H100 RL）

| 刊物 / 会议 | CCF 级别 (2026 第七版) | 类型 / 审稿特性 | 核验 2027 截稿日 | 推荐切入叙事 | 现实命中率 | 官方链接 |
|---|---|---|---|---|---|---|
| **JSA** *(Journal of Systems Architecture)* | **CCF-B** | Rolling 期刊（Elsevier, IF ~5.3 Q1, **一审 2–3 月, 全程 4–5 月, 体系结构最快 B 刊**） | **Rolling（随时投）** | 硬件感知 GPU 验证与剖析系统（NVML 降频 + 1-Pass NCU + 稳态显存预筛 + 600-run 实证） | **高（55%–65%）** | https://www.sciencedirect.com/journal/journal-of-systems-architecture |
| **EMSE** *(Empirical Software Engineering)* | **CCF-B** | Rolling 期刊（Springer, 实证软工旗舰, 一审 ~3–4 月） | **Rolling（随时投）** | 600-run 波次冻结因果研究（负迁移/挽救率量化）+ `HardGate v3.3+` 50 核红队基准 + 完整复现包 | **高（55%–65%）** | https://link.springer.com/journal/10664 |
| **IST** *(Information and Software Technology)* | **CCF-B** | Rolling 期刊（Elsevier, **一审 6–10 周, 全程 3–5 月, 软工最快 B 刊**） | **Rolling（随时投）** | LLM GPU 代码验证预言机（条件数容差/主动 AST/红队召回）+ 跨任务负迁移实证 | **高（55%–65%）** | https://www.sciencedirect.com/journal/information-and-software-technology |
| **JSS** *(Journal of Systems and Software)* | **CCF-B** | Rolling 期刊（Elsevier, Q1, 一审 2–3.5 月） | **Rolling（随时投）** | 防作弊验证架构 + 600-run 可靠性与编译器基线审计 | **高（55%–65%）** | https://www.sciencedirect.com/journal/journal-of-systems-and-software |
| **ISSRE 2027** *(中国澳门)* | **CCF-B** | 会议（录用率 ~25%–28%） | **已确认**：摘要 `2027-04-09` / 全文 **`2027-04-16`** | **AI 生成 GPU 核的可靠性与防作弊验证** + 600-run 失败/负迁移归因（时间与主题双绝配） | **中高（45%–55%）** | https://conf.researchr.org/home/issre-2027 |
| **Euro-Par 2027** *(荷兰)* | **CCF-B** *(2026 第七版刚从 C 升 B!)* | 会议（录用率 ~27%–30%） | **预计 `2027-03` 上旬**（官网已公布 `2027-08-23~27`） | 可信 GPU 评测方法论 + 1-Pass NCU + 波次冻结跨任务优化实证 | **中高（45%–55%）** | https://2027.euro-par.org/ |
| **ICPP 2027** *(日本札幌)* | **CCF-B** | 会议（录用率 ~29%–31%） | **预计 `2027-04` 中旬**（官网已建 `2027-09-13~17`） | 低开销 GPU 验证与 1-Pass 剖析管道 + A30 实证研究 | **中高（40%–50%）** | https://icpp2027.github.io/ |
| **ICSME 2027** *(加拿大)* | **CCF-B** | 会议（录用率 ~25%） | **已确认**：摘要 `2027-02-19` / 全文 **`2027-02-26`** | LLM GPU 核演化与负迁移维护（距今 ~2.5 月，节奏偏紧） | **中（35%–45%）** | https://conf.researchr.org/home/icsme-2027 |
| **Parallel Computing (ParCo)** | **CCF-B** | Rolling 期刊（Elsevier, IF ~1.1–1.5, 一审 2–4 月） | **Rolling（随时投）** | 可复现 GPU 微基准与系统评测（IF 偏低，适合作为 CCF-B 期刊兜底） | **高（60%–70%）** | https://www.sciencedirect.com/journal/parallel-computing |

### B. 稳妥保底 / 抢发占坑（CCF-C 会议 & 顶会 Workshop）

| 刊物 / 会议 | CCF 级别 (2026 第七版) | 核验 2027 截稿日 | 定位说明 | 现实命中率 | 官方链接 |
|---|---|---|---|---|---|
| **QRS 2027** *(法国巴黎)* | **CCF-C** | **预计 `2027-04-06`** | 软件质量、可靠性与安全：防作弊验证器 + 红队测试集 | **高（65%–75%）** | https://qrs27.techconf.org/ |
| **ICA3PP / HPCC / NPC 2027** | **CCF-C** | **预计 `2027-07` 中旬 ~ `08` 初** | 并行计算暑期稳妥保底会议群 | **高（70%+）** | https://www.ccf.org.cn/Academic_Evaluation/By_category/ |
| **ASPLOS'27 / MLSys'27 / ICML'27 Workshops** | **非归档 Workshop（不冲突后续投长文）** | **ASPLOS'27W 约 `2027-01-29`**；MLSys/ICML'27W 约 2027 春季 | 效仿 `KernelQuest`（NeurIPS'26W）：先发 4–6 页 **Red-Team Cheat Suite + HardGate** 抢占 arXiv 优先权与顶会审稿意见 | **高（60%–75%）** | https://www.asplos-conference.org/asplos2027/ |
| *(避坑提醒)* **IISWC 2027** | **无 CCF 评级（N 类）** | 预计 `2027-05` 下旬 | 技术极对口但**无 CCF 标签**，硬卡 CCF 时慎投 | 中高（50%–60%） | https://iiswc.org/ |

### C. 进阶冲刺 CCF-A（仅在导师愿提供「1 周 A100/H100 80GB + ~$150 第二 LLM」时考虑）

| 刊物 / 会议 | CCF 级别 (2026 第七版) | 核验 2027 截稿日 | 冲刺定位与硬前提 | 现实命中率（仅 A30 → +1 周 80GB 卡） | 官方链接 |
|---|---|---|---|---|---|
| **ACM TACO** *(最推荐冲 A!)* | **CCF-A** | **Rolling**（赶 **HiPEAC 2028** 报告需在 **`2027-06-01` 前投**） | **一审 ~46 天、录用率 ~30%、允许大修**！用 1 周 80GB 卡补完 35 道 OOM 题 + BF16/TF32 切片 + 跨代回放即可冲刺 | **20%–30% → 40%–50%** | https://dl.acm.org/journal/taco |
| **NeurIPS 2027 Datasets & Benchmarks** | **CCF-A** | **预计 `2027-05` 上旬** | 公开 600-run 冻结轨迹 + `HardGate v3.3+` + 50 核红队基准 + 因果负迁移评测（需 80GB 补 35 题 + 第二 LLM 消偏） | **15%–20% → 30%–40%** | https://neurips.cc/ |
| **ASE 2027** *(美国)* | **CCF-A** | **已确认**：摘要 `2027-03-04` / 全文 **`2027-03-10`** | 自动化验证 + 红队基准 + 负迁移诊断（仅剩 ~2.8 月，强度较高） | **15%–25% → 30%–35%** | https://conf.researchr.org/home/ase-2027 |
| *(不推荐 2027 轮)* **ISSTA 2027** | **CCF-A** | **已确认**：`2027-01-11` | 距 600-run 完工仅 3 周，强赶风险过高 | 10%–15% | https://conf.researchr.org/home/issta-2027 |

---

## 四、找导师沟通的「3 选 1」极简汇报框架

### 三个清晰选项供导师拍板
1. **方案 1（$0 增量经费 · 稳拿 CCF-B）**：600-run 收官后花 1 周做完 3 项零 LLM 成本离线修复，**2027 年 2–4 月**直接投 **JSA / EMSE / IST / JSS（CCF-B 期刊，可修改）** 或 **ISSRE 2027 (`04-16`) / Euro-Par 2027 (`03 月初`)**（CCF-B 会议）。
2. **方案 2（小额加码 · 最高性价比冲 CCF-A，推荐试探导师意愿）**：在方案 1 基础上申请 **1 周 A100/H100 80GB（约 $200–$400，补 35 道 OOM + BF16/TF32 + 跨代回放）+ ~$150 第二 LLM 50 题消融**，**1 月底先出 arXiv / ASPLOS Workshop 短文锁优先权**，**4–5 月主攻 ACM TACO（CCF-A，一审 46 天，~30% 录用，可大修，可赴 HiPEAC 报告）** 或 **NeurIPS 2027 D&B**。
3. **方案 3（长线编译硬核化 · 冲 CGO 2028 R1）**：方案 2 + 4–6 周下沉到 Triton `TTGIR/PTX` 编译器验证 Pass + 外部 `TritonBench` 迁移，投 **CGO 2028 R1（预计 `2027-05` 底）**。

### 见导师必问的 3 个问题
1. **目标与时间底线**：“老师，这篇论文对我的要求是 **稳拿一篇 CCF-B** 还是 **尽量冲 CCF-A**？最晚什么时间需要拿到录用通知？”（决定走 4–5 月出结果的 **JSA / IST / ISSRE / Euro-Par**，还是冲 **ACM TACO / NeurIPS D&B**。）
2. **算力/预算支持度**：“现在零额外算力就能补完红队作弊基准和 `torch.compile` 对比稳投 CCF-B；但如果组里能支持 **1 周 80GB 卡 + ~$150 第二模型额度** 补齐 35 道 OOM 题和 BF16/TF32 切片，就能冲 **ACM TACO（CCF-A，可大修）**——您更建议零加码先稳发 B，还是小额加码冲 A？”
3. **赛道偏好与抢发优先权**：“您更倾向把这篇定位在 **体系结构/系统（TACO / JSA / Euro-Par / ICPP）** 还是 **软件工程测试与实证（EMSE / JSS / IST / ISSRE）**？2026 下半年验证方向迭代极快，您是否同意 1 月完成离线验证后先放 **arXiv + 公开红队评测集（或投 1 月底 ASPLOS Workshop）** 占坑？”
