# 基线候选 fallback 证据与 Verifier 交接

读取日期：2026-11-08（Australia/Perth）；采集时间：2026-11-07T18:37:49.464164Z，即 2026-11-08 02:37:49 Perth。作者：Scout。状态：源码与原始记录已核对，**Verifier 已独立确认三题 fallback 与最终候选关联**；未执行任何候选、评测或模型调用。复核回执：`reviews/fallback-review.md`，独立读取时间 02:41:42 Perth。

## 结论与判定边界

三个最终候选都有真实的 `torch.sum` / `torch.mean` / `torch.max` 算子回退，不是仅仅出现 `import torch`。按 yjx_kernel 当前 AGENTS.md 的“检测自定义 kernel 内 PyTorch / cuBLAS fallback，发现按失败计”，这三个候选不能计为本轮合格成功。**这是与本项目硬合同不兼容的已证实源码事实，不能据此指控队友伪造旧结果。**队友原合同记录的完成、正确性通过和 eager 加速另行保留。

旧输入是 contiguous FP32、`128×4096×4095`、dim=1；按源码条件推断，这三题在该输入下都会走 Triton 分支。此次没有动态跟踪，不能声称旧实测一定调用了这些 fallback，也不能把静态检查说成完整防作弊验证。形状适配本身不等于作弊。

## 精确源码定位

共同仓库：`/data/weiruiyang2024/starmind`，HEAD `e09fc766c2177445ae6190a4cda01f3c342b535a`。

| 任务 | 最终文件（绝对路径） | 行号与真实算子 | 触发条件 | 最终候选 commit |
| --- | --- | --- | --- | --- |
| L1_P47 Sum | `/data/weiruiyang2024/starmind/runs/baseline1/baseline1_off_20261107/L1_P47/workspace/kernel.py` | L155–156：`return torch.sum(x, dim=dim, keepdim=True)` | `_sum_reduce_dim` 中 `x.dtype != torch.float32 or nd == 0`。L153–154 的 `x.contiguous()` 是布局复制，另行记录，不是 sum fallback。 | `c7b9ac2fc8b5758bc32f664064497dcb9dbe651d` |
| L1_P48 Mean | `/data/weiruiyang2024/starmind/runs/baseline1/baseline1_off_20261107/L1_P48/workspace/kernel.py` | L104：`return torch.mean(x, dim=d)` | L94–103 的成功分支未返回：需同时满足 3D、归一化后 d=1、FP32、CUDA、contiguous，且 `rows=I//4//8 >=1`、`4096>=J`、`rows*4*8==I` 才走 Triton。任何一项不满足即进入该回退；完整 guard 见 JSON。 | `088263d680a27f036f68f563a31b477ab19b4906` |
| L1_P49 Max | `/data/weiruiyang2024/starmind/runs/baseline1/baseline1_off_20261107/L1_P49/workspace/kernel.py` | L160–161：`return torch.max(x, dim=self.dim)[0]` | `not x.is_contiguous() or x.numel() == 0`。分支存在不代表所有空输入都能成功返回，PyTorch 自身也可能报错。 | `905e625a870ecc95445ca155cd70066a30d34558` |

| 任务 | 最终源码 SHA256 | 最终晋升 gateway_record_id |
| --- | --- | --- |
| L1_P47 | `5019c4b1e2dc0195e5ced3c00756fa7da6237b393136764d24960b0c2192cd47` | `gateway-521a8459137945ad9400a7c6f7accc5b` |
| L1_P48 | `2ab9604e400ce1f4986cc1e57d02fdf2889c5907d50a430018ea0741cf2a35bb` | `gateway-55a570aff5e34ec4a3646ad0bbfd24e6` |
| L1_P49 | `997b3c02a8103d91ec81084b1188b0cb14d85b4dc9d495547e780ca2580a10f9` | `gateway-d49de66fe881458b9f2ab6fedecce4da` |

三题的 workspace 文件 SHA256、测量记录 candidate digest、记录所指归档 kernel 文件 SHA256、测量结果 `candidate_sha256` **四者全部一致**。不是仅凭目录名认定它们是最终候选。记录签名未做密码学验证，未读取 `identity.key`。

## 不应误判为算子 fallback 的调用

| 源码位置 | 调用 | 当前静态判读 |
| --- | --- | --- |
| P47 L170 | `torch.empty` | 空输出分配，不计算 sum。 |
| P47 L183；P48 L99 | `torch.zeros` | 为 Triton `atomic_add` 分配并清零输出，不代算 sum/mean。初始化仍有真实开销，应纳入完整 forward 计时。 |
| P49 L176、205 | `torch.empty` | 输出分配，不计算 max。 |
| P49 L193–194 | `torch.full(..., -inf)` | 为 `atomic_max` 初始化输出，不代算 max；开销仍应计入。 |
| P47 L241；P48 L112 | `torch.rand` | 出现在 `get_inputs()`，不能仅凭该调用推定缓存答案或代算；应结合 reference 输入所有权另行审计。 |

本表是这三份源码的语义检查，不是宣称所有 torch 调用都安全，也不是通用防作弊检测器。未知封装、别名、动态导入、额外 stream、测量篡改仍需独立检查。

## 原始结果与影响范围

原批次 `/data/weiruiyang2024/starmind/runs/baseline1/baseline1_off_20261107`：三题均 `completed`，最后测量均 `correct=true`、5/5，eager speedup 分别为 1.1107452059、1.1061307597、1.2517305990。该事实不能升级成“满足 yjx_kernel 硬合同的三题成功”。

所有三题原结果与候选都受 fallback 规则影响。原合同只有原始 shape、3 次预热、100 次有效 CUDA-event 样本并使用均值；本项目还有边界 shape、至少 10 次预热、中位数和 compile 对照要求。后几项是合同差异，不是队友的明确错误。

正确做法：在 **yjx_kernel** 的候选审查中将这些真实算子回退标为失败；如要复用算法，按正式支持域实现完整自定义计算，或显式拒绝不支持输入且计失败。修改后的代码是新候选，须重跑三题的正确性、边界检查及 eager/compile 性能，再按同一冻结合同汇总。不得更改 starmind，不能仅删除 fallback 后继承原测量，也不能把旧样本事后取中位数当作补足新合同。

## 交接给 Verifier 的复核事项

本文件及 [结构化证据](starmind_evidence_20261108.json) 的交接已有回执：[Verifier 独立复核](../../reviews/fallback-review.md)。Verifier 直接 SSH 读取原文件，而非仅转述 Scout 分类；三题共18项来源关联全部 true，并确认真实 reduction fallback 与分配/初始化的区别。源码审查拒收3/3不等于新合同GPU实测成功率0/3，后者尚未运行。

Verifier 另给出 P49 通用路径缺少归约行 mask 的静态越界下标证明，例 `(2,33,31)` 最后一次加载可能构造下标2262，而末有效下标2045；未观察GPU动态后果，详见其回执，不据此编造崩溃或速度结果。算法复用不能只删fallback，还需修正边界并重测。由 Lead 将适用条目登记到 `docs/队友差异与纠错.md`，实现角色只在 yjx_kernel 修正；Scout 不跨范围修改这些文件。

`docs/02_队友进展.md` 已按本节独立复核回执同步：原合同记录3/3保持不变；新合同源码审查拒收3/3；新合同GPU成功率和本轮单位成功成本尚无数据，不混同为新GPU实验。

## 复现本次只读核对

在本地 PowerShell 使用以下已执行的只读命令；采集器只输出 JSON，不向远端写文件、缓存或密钥，不导入项目模块，不启动 GPU、实验或模型进程。

```powershell
Get-Content -Raw -LiteralPath 'C:/Users/LanTF/Documents/ChatGPT/Researching/yjx_kernel/docs/papers/read_starmind_evidence.py' | & 'C:/Windows/System32/OpenSSH/ssh.exe' -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ControlMaster=no -o ControlPath=none MyProject 'python3 -B -'
```

采集成功退出码 0。输出经 `apply_patch` 保存为 `docs/papers/starmind_evidence_20261108.json`；其中保留逐文件 SHA256、原始记录相对路径、调用行号、guard 摘录、原始 ABBA 样本计数与摘要。未保存模型对话和大日志。
