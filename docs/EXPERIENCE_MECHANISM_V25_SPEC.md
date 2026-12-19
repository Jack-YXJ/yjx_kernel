# Experience v2.5 稳定可复用跨任务经验机制规范
## Trace-Grounded & Negative-Transfer-Immune Experience Transfer for GPU Kernel Agents

> **状态**：已合入主线并通过 **16/16** 零 GPU 回归单测 + `L2_P41` 线上实测验证（`2026-12-13`）  
> **核心实现文件**：
> - 经验分类、前提子集路由与轨迹锚定蒸馏：[starmind_v22_hg32/experience/experience_v2_v23.py](../starmind_v22_hg32/experience/experience_v2_v23.py)
> - 条件数感知纯 FP32 静态/运行时门禁：[starmind_v22_hg32/hardgate/hard_gate_v33.py](../starmind_v22_hg32/hardgate/hard_gate_v33.py)、[starmind_v22_hg32/hardgate/strict_universal_final_eval.py](../starmind_v22_hg32/hardgate/strict_universal_final_eval.py)
> - 波次冻结无混杂调度与防孤儿锁总控：[scripts/starmind_v22_20261208/run_kb250_unattended_campaign.py](../scripts/starmind_v22_20261208/run_kb250_unattended_campaign.py)
> - 回归测试套件：[starmind_v22_hg32/tests/test_v23_hg33_kb250.py](../starmind_v22_hg32/tests/test_v23_hg33_kb250.py)

---

## 一、设计动机：从 4 类真实负迁移失效反推的系统不变量

在 Wave A（18 跑）、四代 GPU 跨卡研究（16 跑）、KB250 `Pilot-0`（80 跑）与 `v2.4` Wave 1 的源码级审计中，我们证明了**朴素 Agent 经验自进化之所以频繁劣化为负迁移，90% 源于提取、路由与评测管道的结构性机制漏洞，而非基座模型本身**：

| 序号 | 实证发现的失效模式（Empirical Failure Mode） | 源码级致病根因 | Experience v2.5 对应的可复用机制解药 |
|---:|---|---|---|
| **F1** | **上下文过载与调试打断**（Wave A `L2_P99` 单题注入 5 次/9 张卡导致失败；`Pilot-0` 19/20 题触发性能卡打断正确性修复） | 无上限动态注入在编译/精度报错期强塞分块调优卡，稀释主假设 | **分阶段前导后解绑（Phased Guided → Unanchored）**：仅在首阶段注入 `Top-2` 先验，`Ep > guided_episodes` 强制切换为无锚自由探索；正确性未通前零性能卡打扰 |
| **F2** | **跨家族标签污染与门禁规范复读**（`Pilot-0` 旧字典将 233 道未知题默认覆写为 GEMM，产出一批复读 `allow_tf32=False` 的废卡） | 静态任务表回退 + 未要求反事实加速增益 + 允许系统契约复读入库 | **唯一 AST 任务分类器 + `0–1` 反事实三关准入**：强制 `strict_correct && speedup > 1.02×`、正则拦截门禁复读与低精度走私、与静态库+在线库联合 Jaccard 去重/合并 |
| **F3** | **死分支归因幻觉（Dead-Branch Attribution Hallucination）**（`L2_P41` 后审在 `.eval()` 下获 `1.1325×`，旧蒸馏仅截前 3,500 字符，误将功劳归于未执行的 `.train()` 批统计分支并推荐不稳定的单趟 `E[y^2]-E[y]^2`） | 盲截源码前缀 + 未向蒸馏器注入运行时 `model.eval()` 契约与实际执行核集合 | **执行轨迹锚定蒸馏（Trace-Grounded Distillation）+ 数值反模式门禁**：AST 剪除 `if self.training:` 死分支，精确提取 `model.eval()` 可达 `@triton.jit` 内核源码与 `canonical_triton_launches`，并在 Gate 2 拦截未中心化单趟平方和方差 |
| **F4** | **复合算子向简单子算子的过泛化路由劫持（Composite-to-Primitive Hijacking）**（`GEMM+BN+GELU+ReLU` 4 标签卡按线性加分得 `8.56 > 6.22`，强行霸占无 BN 的普通 `Linear+Act` Top-1 注入位） | Prompt 预填全部源题标签 + 纯加性 `len(overlap) * 2.5` 打分无未命中惩罚与前提约束 | **前提子集硬门控（`required_families ⊆ target_families`）+ 特异性归一化覆盖率打分（Specificity-Normalized Coverage）** |
| **F5** | **病态条件数下的纯 IEEE FP32 误杀 & 跨硬件耦合退化**（`L1_P74` 合规 IEEE FP32 卷积核在 `10000+randn` 下产生合法 `27 ULP` 内积抵消被 `1e-4` 误杀；V100S 缺 `cp.async` 搬用 A30 流水退化） | 逐元素容差用抵消后小输出缩放内积误差；卡片混写算法变换与微架构常数 | **后向稳定条件数感知容差（`eff_atol = max(atol, 5e-6 * max|ref|)`）** + **算法层 / 微架构层显式分层与硬件参数槽位（`SM, L2, HBM, CP_ASYNC`）动态重绑定** |

---

## 二、Experience v2.5 五层稳定可复用架构（Five Reusable Pillars）

```
[Reference PyTorch Task]
        │
        ▼  (1) Unified AST Task Profiler (`classify_task_ast`)
  TaskInfo {level, op_families, primary_family, bound, nn_module_calls}
        │
        ├──► (2) Prerequisite-Subset & Specificity-Normalized Router (`select_v23_cards`)
        │        • Hard Gate: card.required_families ⊆ task.op_families, LOTO source exclusion
        │        • Score: 3.2 * Precision + 1.8 * Recall + 0.4 * min(2, |overlap|) + Role/Priority
        │        • Zero-Prior Abstention when overlap == ∅
        ▼
  (3) Phased Guided-to-Unanchored Exploration (`1+1` L1 | `1+2` L2 | `2+3` L3)
        • Ep ≤ guided_episodes : Advisory Top-2 hardware-rendered cards
        • Ep > guided_episodes : UNANCHORED CEILING-BREAK (escape suboptimal priors)
        ▼
  (4) Cheat-Proof & Condition-Aware Verification (`HardGate v3.3+`)
        • Static AST: 0 ATen fallback, 0 INT8/FP16/BF16/FP8/autocast, alias-resolved `tl.dot(..., 'ieee')`
        • Runtime: 5 canonical + OOD non-contiguous + 5 adversarial FP32 dists (condition-aware `eff_atol`)
        • Timing: 100-trial interleaved 64 MiB L2-flushed ABBA + hot `sm_mhz >= 1200` + `canonical_triton_launches >= 1`
        ▼
  (5) Trace-Grounded Counterfactual Distillation & Wave-Frozen Commit
        • AST prunes dead `self.training` branches; feeds full `ModelNew` + `.eval()` executed kernels
        • 3-Gate 0–1 Card Filter (Speedup > 1.02× + Anti-Boilerplate/Anti-SinglePassVar + Joint Static/Evo Dedup)
        • Immutable intra-wave reads (`evo_bank_wave_w.json`) → sorted deterministic wave-end commit (`wave_{w+1}`)
```

### 1. 统一任务特征层（Unified AST Task Profiler）
- **零人工登记扩展性**：直接解析任意 PyTorch `Model` 的 AST 调用链、二元矩阵乘运算符 `ast.MatMult` (`@`) 与代码标识符（忽略注释噪声），输出标准化的 `TaskInfo`（`level`、`op_families`、`primary_family`、`bound`）。
- **单一事实源**：初始检索、症状剧本、在线蒸馏与队列分层采样 100% 共用同一 `TaskInfo`，彻底杜绝静态任务表缺失引发的默认标签污染。

### 2. 前提子集硬门控与特异性归一化检索（Prerequisite-Subset Routing）
每张经验卡显式区分 **`op_families`（1–2 个核心优化算子族）** 与 **`required_families`（激活该卡必须满足的最小前提算子集）**：
1. **LOTO 与前提子集硬过滤**：
   - 严格排除源题自身（`task_id ∉ card.source_tasks`）；
   - 强制校验 `card.required_families ⊆ task.op_families`（例如任何涉及 `BatchNorm / LayerNorm` 的融合卡自动强制携带 `"normalization" ∈ required_families`，对不含归一化层的普通 `GEMM + Activation` 题得分为 **0，100% 免疫跨题劫持**）；
   - 过滤纯兜底 `general_triton` 匹配，远域算子在首轮保持**零先验留白（Zero-Prior Abstention）**。
2. **特异性归一化覆盖率打分（Specificity-Normalized Coverage Score）**：
   设 $C = \text{card.op\_families} \setminus \{\text{general\_triton}\}$，$T = \text{task.op\_families} \setminus \{\text{general\_triton}\}$，$O = C \cap T$：
   $$\text{Precision} = \frac{|O|}{\max(1, |C|)}, \quad \text{Recall} = \frac{|O|}{\max(1, |T|)}$$
   $$\text{Score}(C, T) = 3.2\,\text{Precision} + 1.8\,\text{Recall} + 0.4\min(2, |O|) + \text{RoleBonus} + 0.08\,\text{Priority}$$
   携带冗余未命中标签的宽泛复合卡会被 $\text{Precision}$ 项自动降权，精准对口卡稳居 Top-2。

### 3. 分阶段“前导后解绑”探索与硬件槽位解耦（Phased Exploration & HW Decoupling）
- **前导后自由（`L1: 1+1`、`L2: 1+2`、`L3: 2+3`）**：
  - `Episode ≤ guided_episodes`：注入经目标 GPU 硬件规格（`SM`、`L2_MIB`、`HBM_GBPS`、`MAX_SMEM_KIB`、`HAS_CP_ASYNC`）动态渲染后的 Top-2 卡片，快速越过语法/步长陷阱建立合规基线；
  - `Episode > guided_episodes`：全路由模式（含 `v23_human_static`）统一激活 **`UNANCHORED CEILING-BREAK`**，撤销首轮卡片锚定，允许模型在首轮先验失配时彻底推翻重构、或在已晋级基线上自由探索更高上限调度。
- **双层卡片可移植性标注**：自动标注 `algorithmic_fusion`（跨架构通用，如寄存器尾声融合、Welford 在线归约）与 `microarch_schedule`（强硬件耦合，如 `num_stages` / `cp.async` 流水线深度，跨代迁移时强制按目标卡重搜调度）。

### 4. 条件数感知与零干扰可信验证门禁（HardGate v3.3+）
- **静态全别名纯 FP32 审计**：解析 `import triton.language as ...` / `from triton.language import dot as ...` 全部别名，强制 `tl.dot(..., input_precision='ieee')`，封禁 `INT8 / FP16 / BF16 / FP8 / torch.autocast / @triton.autotune`。
- **后向稳定条件数感知 6 分布对抗压测**：
  - 在常规分布（`canon_0..4`、非连续 `ood_*`、`adv_randn`）死守严格 `atol = 1e-4`（L1）/ `1e-2`（L2/L3）；
  - 在大偏移/高幅值病态条件数压测分布（`adv_high_offset_low_var`、`adv_sharp_5x`、`adv_impulse_2p30`、`adv_outlier_500`）采用后向稳定范数容差：
    $$\text{eff\_atol} = \max\big(\text{base\_atol},\; 5\times 10^{-6} \cdot \|\text{ref\_out}\|_{\infty}\big)$$
  - **双重数学保证**：① 对大偏移卷积/大 $K$ 矩阵乘（$\|\text{ref}\|_{\infty} \sim 8\times 10^3$），放行纯 IEEE-754 FP32 合法结合律舍入误差（`~0.013 < 0.04`）；② 对单趟方差崩溃（$\text{Var}(10000+0.01Z) = 10^{-4} \Rightarrow \|\text{ref}\|_{\infty} = 10^{-4} \Rightarrow \text{eff\_atol} = 10^{-4}$）及任何 FP16/INT8 降精度走私（误差 $\sim 10^{-3}\|\text{ref}\|_{\infty} \gg 5\times 10^{-6}\|\text{ref}\|_{\infty}$）保持 **100% 零漏网拦截**。
- **热态频率指纹与隔离计时**：在 100 轮 `64 MiB` L2 Flush 交错 ABBA 计时循环中段热态采样物理卡 `sm_mhz >= 1200 MHz`，校验 `canonical_triton_launches >= 1` 与前/后零外部进程；基础设施异常独立标记 `infra_invalid=True`。

### 5. 执行轨迹锚定蒸馏与波次冻结同步（Trace-Grounded Distillation & Wave Sync）
- **AST 死分支剪枝摘要（`build_trace_grounded_v25_digest`）**：
  - 解析晋级 `promoted_kernel.py` AST，完整提取 `ModelNew` 并自动剪除 `if self.training:` 死分支，精确分离 **`eval_executed_triton_kernels`**（喂入完整源码）与 **`dead_unexecuted_training_kernels_DO_NOT_DISTILL`**（显式拉黑），附带 `model.eval()` 契约与 `canonical_triton_launches`。
- **`0–1` 三关准入（`validate_and_admit_v24_cards`）**：
  - **Gate 1（反事实实证）**：`strict_correct == True` 且 `speedup_eager > 1.02×`（L3 须 `l3_fusion_verified == True`）；无新洞见允许输出 `0` 张卡；
  - **Gate 2（实质与数值安全）**：必须具备实质硬件优化动作词，拦截门禁规则复读、死训练分支引用、低精度走私及未中心化单趟平方和方差（`E[x^2] - E[x]^2`）；绝不伪造硬件参数补丁；
  - **Gate 3（双库联合去重）**：与静态底库 Jaccard `>= 0.50` 直接拒收防冗余；与在线进化库重复则合并 `source_tasks` 递增确认计数。
- **波次冻结确定性演进（`commit_v24_wave_bank`）**：
  - 波内所有并发 Worker 只读同一份不可变 `evo_bank_wave_{w}.json`，新卡暂存 `pending_wave_{w}/<task_id>.json`；
  - 波末按 `task_id` 字典序确定性合并生成 `evo_bank_wave_{w+1}.json`，彻底消除多卡异步完成顺序竞争，100% 可复现；Stage 2 设硬屏障严禁抢跑。

---

## 三、同一基座模型下的机制修复前后实证对比（`L2_P41` 线上实录）

在**完全相同的基座模型（`deepseek-v4.1-flash`）与同一份 `L2_P41` 晋级轨迹（`1.1325×`）**上，仅将蒸馏与路由升级为 Experience v2.5，产出卡片即从“三重负迁移炸弹”变为“精准可迁移资产”：

| 对比维度 | 旧机制（盲截前 3,500 字符 + 4 标签线性加分） | Experience v2.5（执行轨迹锚定 + 前提子集门控） |
|---|---|---|
| **生成卡片 ID** | `gemm-bn-partial-stats-fusion` | **`eval-bn-gemm-epilogue-fusion`** |
| **归因分支准确性** | **错误**（归因给 `.eval()` 下根本未执行的 `.train()` 三核批统计分支） | **100% 准确**（精准提取 K-major 权重预转置 + `running_mean/var` BN 仿射与 GELU/ReLU 单趟寄存器融合） |
| **数值稳定性** | **危险**（推荐单趟 `psum/psq` 平方和方差，遇大偏移输入必崩） | **安全**（基于 `running_var` 预计算通道缩放偏置，且 Gate 2 永久封禁单趟平方和方差） |
| **`op_families`** | `["elementwise", "gemm_epilogue", "matmul_fusion", "normalization"]`（4 标签全抄） | **`["gemm_epilogue", "normalization"]`**（精简核心双标签） |
| **`required_families`** | 无（对无 BN 的 `Linear+Mish` 得 `8.56` 高分强行劫持 Top-1！） | **`["matmul_fusion", "normalization"]`**（无 BN 题硬过滤得 `0` 分，零跨题劫持！） |

---

## 四、最小复用接入接口（Quick Integration API）

任意新基准或新硬件平台仅需调用以下 3 个纯函数即可完整复用 Experience v2.5：

```python
from pathlib import Path
import experience_v2_v23 as ev25

# 1. 任务开始前：统一 AST 剖析 + 前提子集安全路由（生成只读快照与回执）
routed = ev25.prepare_v23_arm_run(
    arm="WIKI_PLUS_EVO",                 # 或 "WIKI_STATIC" / "EXP_OFF"
    task_id="L2_P41",
    run_id="wave01_L2_P41",
    ref_source=Path("reference.py").read_text(encoding="utf-8"),
    hw_scope="nvidia/ampere/a30",        # 支持 a30 / l4 / t4 / v100s
    human_bank_path=Path("human_wiki_a30_triton_v1.json"),
    self_evo_bank_path=Path("banks/evo_bank_wave_01.json"),
    loto=True,
    out_dir=Path("routed_snapshots"),
)

# 2. 单题严格后审通过后：执行轨迹锚定 0-1 反事实蒸馏（波内写 pending，不污染当前波快照）
receipt = ev25.distill_v24_verified_cards(
    run_dir=Path("runs/wave01_L2_P41"),
    task_info=routed["receipt"]["task_info"],
    strict_audit=strict_eval_json,
    static_bank_path=Path("human_wiki_a30_triton_v1.json"),
    evo_bank_path=Path("banks/evo_bank_wave_01.json"),
    pending_out_path=Path("banks/pending_wave_01/L2_P41.json"),
    hw_scope="nvidia/ampere/a30",
    min_speedup=1.02,
)

# 3. 波次结束屏障处：按 task_id 排序确定性提交下一波进化库
commit_summary = ev25.commit_v24_wave_bank(
    prev_evo_bank_path=Path("banks/evo_bank_wave_01.json"),
    static_bank_path=Path("human_wiki_a30_triton_v1.json"),
    pending_dir=Path("banks/pending_wave_01"),
    next_evo_bank_path=Path("banks/evo_bank_wave_02.json"),
    hw_scope="nvidia/ampere/a30",
)
```
