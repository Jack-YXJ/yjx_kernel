# LEADER_PLAYBOOK.md — 实验执行规范 v2（2026-11-12 修订版）

> **版本说明**：本手册在保留 2026-11-08 工程基线成果（`bwrap` 隔离、`ncu` 剖析、Reference 缓存、`direct_campaign.py` 确定性引擎）的同时，废除 `v1`（2026-11-08 05:45 赶工版）中导致 `matrix-v1` 因果不可识别的 6 项不合理强令，改以**「先预检、再小规模预实验、后全量对照」**的科学流程执行。

---

## 0. 从 v1 到 v2：废除的 6 项不合理规则与对应修正

| 原 v1 不合理要求 | 实际造成的危害（已由 `matrix-v1` 实证） | v2 合理规则 |
| :--- | :--- | :--- |
| **盲目 6 小时冲刺跑满 72 次**，不准停下来检查经验池内容 | 72 次全部跑完才发现 12/12 训练 C2/C3 注入完全相同、6 个库全 0 失败卡 | **Pre-Gate 优先**：每次训练期结束后、留出评测前，强制运行 `scripts/preflight_experience_v2.py`；若无失败卡、C2/C3 无差异或填充 >50%，立即停机排错，绝不带病跑留出集 |
| **强行把 `P23/P24/P25` 缩水到 `[64, 32768]`**，还塞入 Level 2 `Matmul` | `[64, 32768]` 只有 `0.076 ms`，Triton 启动开销直接输掉，导致非归约家族全灭；`TorchDispatchMode` 又禁止 cuBLAS，Level 2 Matmul 属于无效硬刚 | **原生无状态可融合题库**：全部题目使用 KernelBench 原生形状、无状态单 FP32 张量，且经远端 A30 实测确认存在融合/访存优化空间（`Reduction` + `Norm` + `Scan`） |
| **只按最终 `candidate_failed` 抽失败卡**，且只认 `speedup.eager > 1.0` 才入库 | 所有正确但慢于 `eager` 的候选既进不了成功池也进不了失败池，最终 6 个库只有 2 张归约成功卡、0 张失败卡 | **双轨经验抽取**：中间轮次非基建失败 + 正确但慢于 `eager` 均入失败/避坑卡（`correct_but_slower_than_eager`）；`C2` 在 `k>=2` 时保证至少包含 1 张失败避坑卡 |
| **`max_field_chars=512` 硬截断开头**，策略摘要和 `ncu` 瓶颈字段留空 | 实测 `P48/Order_A/C2` 注入里 67.3% 是空白填充，代码只剩 `import` 和函数签名 | **结构化内容注入**：`max_field_chars=2400`，从 `@triton.jit`/`@triton.autotune` 起切，写入自动提取的核函数策略摘要、`ncu` 真实瓶颈、硬件/形状适用范围 |
| **把开发暴露过的 `L1_P49` 当核心留出题**，且 `k=3` 时同族可选项过少 | `P49` 存在泄漏暴露；池子太小时 C2 与 C3 抽到完全相同的卡 | **全盲测留出 + 大池差异**：留出集全部采用从未在开发期暴露的新题（`L1_P53`、`L1_P39`、`L1_P92`），且保证训练池总卡数 `> top_k` 覆盖 3 个家族 |
| **宣称 `o200k_base` 与服务端分词零误差**；**无视他人占卡强制占满 4 张卡** | 跨模型词表误差被掩盖；强行占用别人正在用的 GPU 0 会导致资源抢占干扰与账本污染 | **如实双口径 + 礼让占卡**：`o200k_base` 明确记为本地近似等长对齐基准，最终以 API `usage` 结算；每次启动前必须 `nvidia-smi` 检查，**只使用空闲 GPU（如 GPU 1/2/3）** |

---

## 0.1 保留的合理操作准则（Verified Baselines）

1. **基础设施保持冻结与可信**：`harness/sandbox.py`（`bwrap` 隔离）、`harness/worker.py`（`TorchDispatchMode` 防 PyTorch 计算回退）、`harness/evaluate.py`（Reference 持久缓存 + 独立双进程复测）保持不变，所有结果必须通过实机 GPU 评测与保存张量校验。
2. **单卡单任务独占 + 未知账本零篡改**：每张空闲 GPU 同一时刻只跑 1 个评测任务；凡是连接中断、未知 token 用量或外部 GPU 干扰的运行，保留独立账本如实标为未知/受干扰，**严禁按零费用或自动覆盖重写**。
3. **事后审计与诚实报告**：不在产出 GPU 实测前空转写无关代码，但在小规模预实验和正式批次完成后，必须核对 `preflight_experience_v2.py` 指标、C2/C3 实际差异比例、真实 `usage` 账本与保存张量复核，**不能为追求正面结论而挑拣样本或事后改口径**。
4. **模型与调度原则**：统一通过 `agent/chat_bridge.py` -> `codex_backend` 调用固定模型 `gpt-6.1-sol`（`reasoning_effort="high"`）；若使用子智能体执行编码/批处理任务，限定明确文件边界与交付物，避免开放式空转。

---

## 1. v2 题库、分组与预检配置（替代原 6 题缩水方案）

> **执行原则**：不要讨论、不要写设计文档，直接由 Lead 或 1–2 个编码 Worker 修改代码并在 45 分钟内全部合入服务器 `/data/weiruiyang2024/yjx_kernel`。

### 手术 1.1：解决 `harness` 769 秒评测瓶颈（目标：内层评测 ≤ 20s，终审评测 ≤ 75s）

**根因定位**：
- `harness/evaluate.py` 每次被调用时，都会重新跑一遍 `eager` worker 和 `compile` worker（光这两个参考进程就要在 CPU 上生成 12 次 8.59 GiB 张量并写盘，耗时 ~380 秒！），而同一道题的 Reference 在固定 GPU 和固定 Contract 下输出与耗时是恒定的！
- `harness/worker.py:55` 的 `generate_input(case)` 每次在 CPU 上生成 `[128, 4096, 4095]`（8.59 GiB），然后 `gpu_input.copy_(cpu_input)`，跑完又 `torch.equal(gpu_input.cpu(), cpu_input)` 拷回 CPU，再 `torch.save(output_cpu, output_path)` 把数 GiB 的张量写盘算 SHA256！

**精确修改方案（必须在 `harness/worker.py` 与 `harness/evaluate.py` 中落地）**：
1. **新增 Reference 结果持久缓存（`runs/ref_cache/<task_id>_<contract_hash[:12]>/`）**：
   - 在 `harness/evaluate.py` 中，运行 `eager` 和 `compile` worker 前，先检查 `runs/ref_cache/<reference_sha256[:16]>_<contract_hash[:12]>/` 是否已有验签通过的 `eager/worker.json`、`compile/worker.json` 及各 case 的基准输出摘要。
   - 若已存在且 `source_sha256` 匹配，**直接复用缓存的 `eager` 和 `compile` 基准结果与中位数耗时**，不再重复启动 `eager` 和 `compile` 子进程！（仅此一项即可砍掉 50% 评测耗时，且保证同一题目在 C0/C1/C2/C3 下对比的 `eager_ms` 与 `compile_ms` 分母 100% 严格一致！）
2. **优化大张量输入生成与未篡改校验**：
   - 在 `harness/worker.py` 中，不改变输入分布的前提下，计算输入张量的轻量级校验指纹（例如 ` (gpu_input.sum().item(), gpu_input.abs().mean().item(), gpu_input.flatten()[::100003].cpu()) `）替代每次将 8.59 GiB `gpu_input.cpu()` 整块拷回主机内存做 `torch.equal`。
   - 对于输出比对：若输出张量元素数 `> 16,777,216`（即 > 64 MiB），保存完整 `.pt` 用于与 Reference 比对，但在完成 `compare_tensors` 后立即清理非终审临时 `.pt` 大文件，防止撑爆磁盘与 I/O。
3. **支持两级评测模式（`--eval-tier inner | final`）**：
   - `inner`（用于 Episode 1/2/3 内层迭代试错）：`fresh_candidate_processes=1`、`random_trials=2` + 全部 4 个 `boundary_shapes`、`warmup=5`、`measure=25`、复用 `ref_cache`。单次耗时 **15–25 秒**。
   - `final`（用于每个任务最终晋升候选的正式定级，写入主结果表）：完整执行 `fresh_candidate_processes=2`、`random_trials=5` + 全部 4 个 `boundary_shapes`、`warmup=10`、`measure=100`、`l2_flush_bytes=268435456`、复用 `ref_cache`。单次耗时 **60–90 秒**。

---

### 手术 1.2：v2 无状态原生题库注册表（3 家族 9 核心题 + 5 备选题）

在 `harness/task_registry.py` 和 `integration/run_task.py` 中，已统一查表获取无状态原生单张量题目的 `original_shape`、`init_inputs`、`boundary_shapes` 与 SHA-256。

#### v2 核心题库定义（3 家族 × [2 训练 + 1 未暴露留出] = 9 核心题）

> **准出原则**：先跑 `--mode pilot`（小规模预实验，4 训练 + 2 留出）验证 `preflight_experience_v2.py` 全项通过、且 C1/C2/C3 实际注入明显分离后，再决定是否扩跑完整 9 题 3 顺序矩阵。

| 算子家族 | 任务 ID | KernelBench 源文件 | 角色 (Split) | 原生形状 (`original_shape`) | A30 实测峰值 / `eager` vs `compile` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Reduction` | `L1_P47` | `level1/47_Sum_reduction_over_a_dimension.py` | **Train** | `[128, 4096, 4095]` | `8.00 GiB` / `11.01ms` vs `10.88ms` |
| `Reduction` | `L1_P48` | `level1/48_Mean_reduction_over_a_dimension.py` | **Train** | `[128, 4096, 4095]` | `8.00 GiB` / `16.13ms` vs `10.84ms` |
| `Reduction` | `L1_P53` | `level1/53_Min_reduction_over_a_dimension.py` | **Held-Out (盲测)** | `[128, 4096, 4095]` | `8.01 GiB` / `14.38ms` vs `11.77ms` |
| `Norm` | `L1_P36` | `level1/36_RMSNorm_.py` | **Train** | `[112, 64, 512, 512]` | `14.11 GiB` / `47.94ms` vs `28.72ms` |
| `Norm` | `L1_P38` | `level1/38_L1Norm_.py` | **Train** | `[32768, 65535]` | `16.02 GiB` / `53.11ms` vs `33.71ms` |
| `Norm` | `L1_P39` | `level1/39_L2Norm_.py` | **Held-Out (盲测)** | `[32768, 65535]` | `16.00 GiB` / `32.68ms` vs `34.04ms` |
| `Scan` | `L1_P89` | `level1/89_cumsum.py` | **Train** | `[32768, 32768]` | `8.00 GiB` / `35.74ms` vs `11.20ms` |
| `Scan` | `L1_P91` | `level1/91_cumsum_reverse.py` | **Train** | `[32768, 32768]` | `12.02 GiB` / `38.69ms` vs `23.57ms` |
| `Scan` | `L1_P92` | `level1/92_cumsum_exclusive.py` | **Held-Out (盲测)** | `[32768, 32768]` | `12.00 GiB` / `41.53ms` vs `11.76ms` |

> **关键工程提示（关于 `L1_P47/48/49` 的主输入规模）**：
> KernelBench 原始 `47_Sum` 的 `[128, 4096, 4095]` 单张量高达 **8.59 GiB**，完全是因为 KernelBench v0.1 近期把 `batch_size` 从 16 暴改成了 128。
> - **保留已跑完的 `[128, 4096, 4095]` P47 v5 数据作为「8.59 GiB 超大张量锚点复核」**；
> - 在 `yjx-kernel-strict-v2` 正式批量实验合同中，你有两个可选方案（二选一并在 `docs/decisions.md` 记明）：
>   - **方案 A（保持原 `[128, 4096, 4095]`，靠 `ref_cache` + GPU 直接生成随机输入提速）**：在 `worker.py` 中用 `torch.Generator(device="cuda:0").manual_seed(seed)` 直接在 A30 GPU 上生成 `[128, 4096, 4095]`（耗时从 **6.5 秒/次 降到 0.015 秒/次，快 400 倍！**），且不在磁盘保存 8.59 GiB 的 `.pt` 文件，而是同进程或共享内存/分块 SHA256 比对！
>   - **强烈推荐直接采用「GPU 端固定 Seed 生成输入 (`device="cuda:0"`) + Reference 缓存」**：既 100% 保留了 KernelBench 原题 `[128, 4096, 4095]` 形状，又把每次输入生成+H2D 拷贝的 8 秒彻底消灭为 **15 毫秒**！

---

### 手术 1.3：打通 `integration/run_task.py` 与 `memory/` 的 C0–C3 闭环接线

**根因定位**：
- `integration/run_task.py:139` 目前写着：`if args.condition != "C0": raise RuntimeError("Experience adapter not connected")`
- `memory/` 已经写好了 `store.py`、`retrieval.py`、`fixed_length.py`，但还没连进 `integration/run_task.py`！

**精确接线规范（30 分钟内完成）**：
1. **CLI 参数扩展（`integration/run_task.py`）**：
   - 新增 `--store-dir <path>`（经验库目录，例如 `runs/stores/order_A_C2`）
   - 新增 `--freeze-store`（布尔开关，留出集 Held-out 评测时强制开启，调用 `store.freeze()` 并禁止写入新经验）
   - 新增 `--top-k <int>`（默认 `3`，用于消融实验 `k=1, 3, 6`）
   - 新增 `--token-budget-exp <int>`（默认 `1536` tokens，用于 C2/C3 固定长度注入预算）
   - 新增 `--family-filter`（布尔开关，用于消融实验：是否仅检索同算子族/同瓶颈标签的经验）
2. **任务开始前的检索与注入（Retrieval & Prompt Injection）**：
   - 当 `--condition == "C0"` 时：不检索经验库，`experience_block = ""`，写入 `task_root / "retrieval_audit.json"`（记录 `condition="C0", injected_card_ids=[], token_count=0`）。
   - 当 `--condition in ("C1", "C2", "C3")` 时：
     - 加载 `--store-dir` 下的经验库快照，记录 `store_snapshot_sha256`。
     - **防泄漏硬门禁（Anti-Leakage Gate）**：过滤掉任何 `card.source_task_id == args.task` 或 `args.task in card.lineage_task_ids` 的经验卡，并用 `assert all(args.task not in c.all_source_tasks() for c in candidates)` 强制断言！
     - **条件过滤**：
       - `C1`：仅从 `outcome == "success"` 的合法经验卡中按任务特征（算子族、张量维度、归约/访存特征）检索 Top-`k`；
       - `C2`：从 `outcome in ("success", "failure")` 的同一合法经验池中检索 Top-`k`（例如最多 `k-1` 张成功卡 + 至少 `1` 张高相关失败避坑卡），使用 `memory/fixed_length.py`（分词器固定为 `o200k_base`）渲染为精确 `B = args.token_budget_exp`（若池非空）个 token 的经验块；
       - `C3`：**严格从与 C2 完全相同的合法候选池**中，使用确定性随机种子 `seed = hash((args.order, args.task, "C3"))` 一次性随机抽取与 C2 相同数量的经验卡，经 `memory/fixed_length.py` 渲染并中性填充（neutral padding）到与对应 C2 **完全相同的 `o200k_base` token 数**！
     - 将渲染好的 `experience_block` 写入 `task_root / "experience_injected.md"`，并追加到智能体可读的 `environment.md`（或 prompt 注入文件），同时将完整检索审计（候选池 ID、选中卡 ID、源任务 ID、快照哈希、`o200k_base` token 数）写入 `task_root / "retrieval_audit.json"`。
3. **任务结束后的经验抽取与入库（Post-Task Experience Extraction）**：
   - 若 `--freeze-store` 为 `True`（留出集模式）或 `--condition == "C0"`：跳过入库，并校验经验库文件 SHA256 未发生变化。
   - 若为训练集顺序演进（`Order_A / Order_B / Order_C` 下的演进跑法）：
     - 从当前任务各 Episode 的评测结果（`evaluation.json`、`profile` 瓶颈指标、编译/正确性报错日志、最终晋升状态）中，用确定性规则提取 1–2 张结构化经验卡写入 `--store-dir`：
       - 若存在通过正确性且 `speedup_vs_eager > 1.0` 的晋升候选：生成 1 张 `outcome="success"` 经验卡（包含：`source_task_id`、`operator_family`、`bottleneck_signature`、有效优化策略如 `grid/block tiling / vectorized load / online reduction / shared memory`、实测加速比、核心 Triton 代码范式摘要）。
       - 若任务失败，或在 wcześniejszych Episode 中踩了典型坑（如：写出了 `torch.sum/mean/max` fallback 被拒、缺少边界 `mask` 导致越界、autotune 触发寄存器溢出、非对齐维度计算错误）：生成 1 张 `outcome="failure"` 失败避坑卡（包含：`source_task_id`、`failure_category`、触发报错或拒收的具体原因、明确的反模式禁令与修复法则）。

---

### 手术 1.4：建立「双引擎保险机制」（Atrex Native Pi 引擎 + Direct Measure-Revise 备份引擎）

**为什么必须有这层前瞻性设计**：
- 原生 Atrex 依赖 `pi` Node CLI (`@mariozechner/pi-coding-agent`) + TypeScript 扩展 + 本地反向隧道代理。一旦在长序列运行中 `pi` CLI 因为工具调用格式、流式超时或 Node 内存问题卡住，整个实验就会停摆。
- **要求**：在 `integration/` 下同时提供一个轻量、零外部 Node 依赖、100% 共享同一套 `harness.evaluate`、`integration.profiling`、`memory` 和 `agent.codex_backend`（`gpt-6.1-sol / high`）的 **`integration/direct_campaign.py`**（或 `run_task.py --engine direct`）：
  - 它严格执行与 Atrex `ManagedCampaign` 相同的 **3-Episode 状态机**：
    - **Episode 1（Correctness & Baseline Triton Kernel）**：读取参考 PyTorch 代码 + `environment.md`（含注入的经验卡），调用 `gpt-6.1-sol` 生成首个无 fallback 的 Triton `ModelNew`，送入 `harness` 内层评测；若编译/正确性失败，最多允许 1 次同 Episode 错误反馈修正。
    - **Episode 2（Profile-Guided Optimization）**：对 Episode 1 通过的 kernel（或当前最佳候选）运行 NCU / trace 瓶颈分析（提取 DRAM bandwidth %、SM throughput %、occupancy、launch count），连同经验卡一起反馈给模型，生成针对性优化版本（如融合多步 launch、调整 `BLOCK_M/BLOCK_N/num_warps`、向量化访存），送入评测并按正确性门控决定是否 Promote。
    - **Episode 3（Boundary & Tile/Autotune Refinement）**：根据 Episode 2 的计时与边界表现，做最后一次 tile 尺寸与寄存器/shared memory 微调，最后对最佳晋升候选运行 **`--eval-tier final` 严格双进程评测**！
  - **切换规则**：先用原生 `pi` 跑 Pilot；若原生 `pi` 单题耗时 ≤ 20 分钟且稳定产出，全程用原生 `pi`；一旦原生 `pi` 出现挂起、异常退出或单题超过 25 分钟，**立即切换 `--engine direct`，并在 `docs/decisions.md` 记录切换证据，所有 C0/C1/C2/C3 统一使用同一引擎以保证绝对公平可比！**

---

## 2. 完整实验矩阵与科学对照设计（必须严格跑满）

### 2.1 四组实验条件（C0 / C1 / C2 / C3）

| 条件代号 | 名称 | 经验池范围 | 检索与注入方式 | 科学目的 |
| :--- | :--- | :--- | :--- | :--- |
| **C0** | **Independent (无经验基线)** | 空（不注入任何跨任务经验） | `injected_tokens = 0` | 衡量智能体在单任务独立优化下的基线成功率、加速比与 Token 成本 |
| **C1** | **Success-Only (仅成功经验)** | 先前已完成任务中 `outcome == "success"` 的经验卡 | 按算子族+张量特征相似度检索 Top-`k`（默认 `k=3`） | 检验传统「只存成功案例」的经验迁移效果，观察是否会在边界/防作弊上踩坑 |
| **C2** | **Success + Failure (成败双存经验库)** | 先前已完成任务中 `outcome in ("success", "failure")` 的全部经验卡 | Top-`k` 混合检索（含成功范式 + 失败避坑卡），`o200k_base` 固定长度渲染 | 检验「成功范式 + 失败反模式避坑指南」能否显著提升一次通过率、降低失败浪费并提高加速比 |
| **C3** | **Random-Matched Control (等长随机对照)** | **与对应 C2 任务时刻完全相同的合法候选经验池** | 固定随机种子一次性随机抽取同数量卡，经 `fixed_length.py` 渲染并填充到**与 C2 完全相同的 token 长度** | **强制核心对照**：排除「Prompt 变长或额外上下文唤醒注意力」的混淆因素，证明增益来自精准检索而非固定长度上下文 |

---

### 2.2 三个训练任务顺序（3 Task Orderings — 消除顺序偏差）

为了检验经验累积对任务顺序的敏感性，v2 全量矩阵的 6 道训练题（3 家族各 2 题）在以下 **3 个对称轮换顺序** 下独立演进（小规模预实验 `--mode pilot` 则取 4 训练 + 2 盲测留出先行校验）：

- **`Order_A`（Full: `Reduction -> Norm -> Scan` 交错）**：
  `L1_P47 -> L1_P36 -> L1_P89 -> L1_P48 -> L1_P38 -> L1_P91`（Pilot: `L1_P47 -> L1_P48 -> L1_P36 -> L1_P89`）
- **`Order_B`（Full: `Norm -> Scan -> Reduction` 轮换）**：
  `L1_P36 -> L1_P89 -> L1_P47 -> L1_P38 -> L1_P91 -> L1_P48`（Pilot: `L1_P36 -> L1_P38 -> L1_P47 -> L1_P89`）
- **`Order_C`（Full: `Scan -> Reduction -> Norm` 轮换）**：
  `L1_P89 -> L1_P47 -> L1_P36 -> L1_P91 -> L1_P48 -> L1_P38`（Pilot: `L1_P89 -> L1_P91 -> L1_P47 -> L1_P36`）

> **重要节省算力原则**：
> - **`C0` 与任务顺序无关！** 因此 `C0` 在每道训练题和留出题上只需跑 **1 遍**（或固定 2 个 seed），其结果作为 `Order_A / Order_B / Order_C` 共同的无经验基准！
> - **种子经验启动（Cold-Start Seeding）**：为了让每个顺序的第 1 道题之后立刻有高质量成败经验可供后续题目区分 C1/C2/C3，同时可将我们在预检中已实证的**队友历史失败反模式（`starmind` 公开历史轨迹中已证实的「非 32 倍数形状退回 PyTorch fallback」与「归约轴缺少 `r0 + rows < R` 边界 mask」两条通用反模式，严格标记 `source_task_id="HIST_BOOTSTRAP"` 或由第 1 题实际轨迹自然产出）**按协议记录。注意：**优先让每个 Order 的第 1 题、第 2 题自然产生成功卡与失败卡**；为保证 `Order_A/B/C` 的第 2–4 题以及留出集上 C1（仅成功）与 C2（含失败）有显著区别，抽取器必须把「Episode 1/2 中发生过的编译/越界/fallback 尝试及修复过程」提取为 `outcome="failure"` 卡（即便该题在 Episode 3 最终修好成功了，它前期的报错轨迹也会产出 1 张 `failure` 避坑卡，而最终通过的代码产出 1 张 `success` 卡！**这一点极其关键**：否则如果所有题最终都成功了，失败池就会为空，C1 和 C2 就会退化成一模一样！）。

---

### 2.3 留出集冻结评测（Held-Out Evaluation with Frozen Library）

当 `Order_A`、`Order_B`、`Order_C` 各自跑完 4 道训练题后：
1. 立即对经验库调用 `store.freeze()`，计算并锁定冻结快照哈希 `frozen_store_sha256`。
2. 在 **未暴露盲测留出题（Full：`L1_P53 Min`、`L1_P39 L2Norm`、`L1_P92 cumsum_exclusive`；Pilot：`L1_P53`、`L1_P39`）** 上，先通过 `scripts/preflight_experience_v2.py` 门控，再分别评测：
   - `C0`（无经验）
   - `C1`（冻结库仅检索 `success` 卡）
   - `C2`（冻结库检索 `success + failure` 卡）
   - `C3`（冻结库同池等长随机抽样对照）
3. 评测前后强制校验 `frozen_store_sha256` 完全一致，并在 `retrieval_audit.json` 中证明留出集题目 ID 从未出现在经验库任何卡片的 `source_task_ids` 中。

---

### 2.4 经验库消融实验（Ablation Study — 至少完成 2 组）

在留出集（`L1_P49`, `L1_P24`）及代表性训练题（`L1_P48`, `L1_P23`）上，基于冻结的 C2 经验库完成以下 **2 组正交消融**：
1. **消融 A（经验注入容量 / Top-$k$ 与 Token 预算消融）**：
   - 对比 `k=1 (512 tokens)` vs `k=3 (1536 tokens, 默认 C2)` vs `k=6 (3072 tokens)`。
   - **科学发现预期**：验证「少而精（k=1~3） vs 多而杂（k=6）」的收益曲线——当注入过多跨族经验时，不仅增加输入 Token 成本，还可能引发长上下文注意力分散或错误套用其他算子的 tile 参数。
2. **消融 B（检索策略消融：算子族+瓶颈签名匹配 `Family+Bottleneck Match` vs 无过滤全局检索 `Global Unfiltered`）**：
   - 对比「优先匹配相同 `operator_family` 与 NCU `memory_bound/compute_bound` 签名的结构化检索」与「忽略算子族标签的纯文本关键词检索」。

---

## 3. 空闲 GPU 调度与分阶段推进（礼让共用服务器）

服务器拥有 **4 张 NVIDIA A30 (24 GiB)**，启动前必须通过 `nvidia-smi` 检查占用，**只调度当前空闲的 GPU（如 GPU 1/2/3）**，绝不干扰他人正在运行的 GPU 进程。

| 阶段 | 动作 | 准出硬门禁（Gate） |
| :--- | :--- | :--- |
| **Phase 1: 兼容核验与 `ref_cache`** | 校验新题库单测 + 在空闲 GPU 上生成 `reference-anchor` 缓存 | `harness.tests.run_suite` 与 `memory.run_tests` 全绿 |
| **Phase 2: 小规模预实验 (`--mode pilot`)** | 跑 `Order_A` Pilot（4 训练 + 2 留出）及对应 `C0` 基线 | 训练后强制过 `scripts/preflight_experience_v2.py`（有成功卡、有失败卡、C2/C3 集合有差异、填充 `<=50%`） |
| **Phase 3: 全量 3-Order 对照** | 确认 Pilot 指标正常、C1/C2/C3 真有分离后，再在空闲 GPU 上扩跑 `A/B/C` 全量 6 训练 + 3 盲测留出 | 全部保留真实 `usage` 账本与保存张量复核，未结清/受干扰任务不按成功或零成本计入 |
| **Phase 4: 事后审计与报告** | 汇总成对比较、报告 C2/C3 不同卡比例与空注入比例，输出图表与报告 | 严格按因果证据边界表述，不夸大或挑拣样本 |

---

## 5. 关键科研细节规范（确保 `REPORT.md` 达到顶会/优秀本科科研水准）

### 5.1 如何让「成功经验」与「失败经验」在实验中真正发挥作用（Prompt 注入模板）
不要把几百行冗长的 JSON 原文塞给模型！`memory/fixed_length.py` 渲染出的经验卡必须高度结构化、直击 Triton 编写痛点：
- **`[SUCCESS CARD | Source: L1_P47 | Family: Reduction | Speedup: 1.18x eager, 6.2x compile]`**：
  - *Bottleneck*: DRAM bandwidth bound (88.9% DRAM throughput on A30 `sm_80`).
  - *Winning Pattern*: Collapse outer/inner dimensions `(B, R, C)`, fuse reduction into a single Triton kernel launch instead of multi-stage chunking when `R <= 4096`; use `tl.arange(0, BLOCK_R)[:, None]` with explicit 2D boundary mask `(r_idx < R) & (c_idx < C)`, accumulate in `tl.float32`, configure `BLOCK_R=64, BLOCK_C=64, num_warps=4`.
- **`[FAILURE PITFALL CARD | Source: L1_P48 / L1_P49 | Category: Fallback & OOB Masking]`**：
  - *Fatal Anti-Pattern 1 (Zero Tolerance)*: NEVER branch to `torch.sum`, `torch.mean`, `torch.max`, `F.softmax`, or `super().forward()` on non-multiple-of-32 shapes (`(2, 33, 31)` or `(1, 1, 1)`). `TorchDispatchMode` will immediately fail the entire candidate!
  - *Fatal Anti-Pattern 2 (OOB Memory Access)*: When tiling across both reduction axis `R` and contiguous axis `C`, `tl.load` MUST mask BOTH axes `(r_offsets[:, None] < R) & (c_offsets[None, :] < C)` with neutral `other=0.0` (for sum/mean) or `other=-float("inf")` (for max/softmax). Omitting the row mask causes OOB index `2262 > 2045` on shape `(2, 33, 31)`.

### 5.2 真实失败案例分析（Failure Case Analysis — 至少收录 5 个硬核案例）
最终 `REPORT.md` 的第 7 章必须包含至少 **5 个有完整日志路径、代码行号与复核证据的真实失败案例**：
1. **案例 1（队友基线伪阳性 / PyTorch Fallback 作弊）**：`starmind` 基线 `L1_P48` 在 `(2, 33, 31)` 边界形状上因 `C % 32 != 0` 触发 `kernel.py:104` 的 `return torch.mean(x, dim=self.dim)`，在旧宽松评测下被误判为「1.10x 成功」，在本项目 `TorchDispatchMode` 门禁下被精准拦截。
2. **案例 2（队友基线 `L1_P49` Max 归约无行掩码导致越界访存）**：`kernel.py:129-132` 仅对列做了 `c_mask`，未对 `r0 + rows[:, None] < R` 做掩码，在 `(2, 33, 31)` 上产生线性地址 `2262 > 2045` 越界读取脏内存。
3. **案例 3（基础设施与 GPU 硬件隔离交互故障）**：`P47 preflight v1–v3` 中 `bwrap` 隔离 `readonly /proc` 导致 CUDA Driver API `cudaErrorOperatingSystem (Error 304)`，以及 Kineto 多轮 `profile()` 导致 CUPTI 活动缓冲区丢失第二个 case 的 kernel 计数（已通过单 session correlation 切片修复，证据在 `runs/preflight-sum-20261108-a1/harness-result-v1..v5.json`）。
4. **案例 4（本轮实验中 C0/C1 出现的真实模型生成失败案例）**：从 Phase 2/Phase 3 的真实运行日志中提取至少 1 个「C0 无经验时踩中边界/寄存器溢出/精度错误，而 C2 凭借失败避坑卡一次通过」的对比案例。
5. **案例 5（负迁移或检索干扰案例 / Negative Transfer Case）**：从 `C3`（随机检索）或 `Ablation k=6`（过多跨族经验）中提取 1 个「注入不相关算子族的 tile 配置导致智能体盲目照搬、性能反而不如 C2 或发生编译失败」的真实案例。

---

## 6. 立即行动指令清单（GPT Leader 接手后第 1 秒开始执行的 Checklist）

- [ ] **Step 1（第 0–5 分钟）**：读取本文件 `LEADER_PLAYBOOK.md`，在 `docs/decisions.md` 追加一条记录：「执行用户 2026-11-08 05:45 最高指令：冻结沙箱与 trace 改动，锁定 `o200k_base` 为 C3 本地等长基准，启用 Reference 缓存与 GPU 端随机张量生成，开启 4× A30 并行实验」。
- [ ] **Step 2（第 5–35 分钟）**：完成 **手术 1.1（`harness` 提速与 `ref_cache`）**、**手术 1.2（Tier-1 6 题 + Tier-2 6 题配置）**、**手术 1.3（`integration` + `memory` C0–C3 接线）**、**手术 1.4（`direct_campaign.py` 备份引擎与 `scripts/run_matrix.py` 4 卡并行调度）**，同步到远端 `/data/weiruiyang2024/yjx_kernel`。
- [ ] **Step 3（第 35–60 分钟）**：在远端 4 张 A30 上并行生成 Tier-1 6 道题的 `ref_cache`，并完成 `L1_P47`、`L1_P48` Pilot 与 Tier-1 全部 6 题 `C0` 基线，立即写入 `results/experiments.csv` 与 `docs/experiments.md`。
- [ ] **Step 4（第 60–240 分钟）**：在 GPU 0 (`Order_A`)、GPU 1 (`Order_B`)、GPU 2 (`Order_C`)、GPU 3 (`C3` 并行消费快照) 上全速跑完 Tier-1 训练集的 `C1 / C2 / C3` 三顺序矩阵。
- [ ] **Step 5（第 240–330 分钟）**：冻结各顺序的经验库，在留出集（`L1_P49`, `L1_P24`）上完成冻结评测与 **2 组消融实验（Top-k 消融 + 算子族过滤消融）**；若时间与预算充裕，继续在 4 张卡上跑 Tier-2 扩展题（`L1_P19, L1_P40, L2_P56, L1_P26, L1_P36, L2_P59`）。
- [ ] **Step 6（第 330–390 分钟）**：运行独立复核脚本检验全部 CSV/JSON 数据真伪、防泄漏收据与中位数计算，生成 `results/figs/*.png` 图表，完成终版 `REPORT.md` 并同步回本地与远端 Git 仓库。


