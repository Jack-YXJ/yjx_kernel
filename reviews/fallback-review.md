# 三份队友候选的独立 fallback 复核

独立读取时间：2026-11-08 02:41:42 Australia/Perth（原始输出 UTC 2026-11-07T18:41:42.792786+00:00）。

**已独立确认：L1_P47、L1_P48、L1_P49 的最终晋升候选均含真实 PyTorch reduction 回退路径，按 yjx 当前“发现 fallback 即失败”的候选审查规则不能作为合格成功导入。没有执行候选，没有 GPU 复测，也没有证据表明旧主 shape 的实测使用了这些回退。** 此结论与“队友伪造结果”无关；旧合同的已记录结果保留原义。

## 版本和证据链

直接通过现有 SSH 连接只读原文件；不是仅转述 Scout 的分类。starmind HEAD 为 `e09fc766c2177445ae6190a4cda01f3c342b535a`。实际文件哈希作为版本边界，不能只凭 HEAD 忽略未提交修改。

本次每题分别核实了：workspace源码与封存源码字节完全相同；记录 kernel ID 对应封存文件；记录 artifact digest 与源码哈希一致；测量 `candidate_sha256` 一致；最终晋升的 gateway ID 指向该记录；与 Scout 所报源码哈希一致。三题共18项关联检查均为 true。**没有读取签名密钥，没有验证记录的密码学签名，关联检查不等于重做测量。**

共同批次根路径 `B=/data/weiruiyang2024/starmind/runs/baseline1/baseline1_off_20261107`。以下相对位置均在这个明确原路径下。

| 任务 | 最终源文件 / 关键行 | 最终源码 SHA256 | 记录中的 candidate commit |
| --- | --- | --- | --- |
| L1_P47 | `B/L1_P47/workspace/kernel.py:155–156` | `5019c4b1e2dc0195e5ced3c00756fa7da6237b393136764d24960b0c2192cd47` | `c7b9ac2fc8b5758bc32f664064497dcb9dbe651d` |
| L1_P48 | `B/L1_P48/workspace/kernel.py:94–104` | `2ab9604e400ce1f4986cc1e57d02fdf2889c5907d50a430018ea0741cf2a35bb` | `088263d680a27f036f68f563a31b477ab19b4906` |
| L1_P49 | `B/L1_P49/workspace/kernel.py:158–161` | `997b3c02a8103d91ec81084b1188b0cb14d85b4dc9d495547e780ca2580a10f9` | `905e625a870ecc95445ca155cd70066a30d34558` |

| 任务 | runtime scope / gateway ID / 封存 kernel ID |
| --- | --- |
| P47 | `291671d79855b904` / `gateway-521a8459137945ad9400a7c6f7accc5b` / `kernel-c246a902a6ef5cf0baaaf2d4280e3eff` |
| P48 | `92e66956f23a6ebd` / `gateway-55a570aff5e34ec4a3646ad0bbfd24e6` / `kernel-6622f9d5f6bd59e28260ddc6f51d3d3b` |
| P49 | `7d0a36f1ed224164` / `gateway-d49de66fe881458b9f2ab6fedecce4da` / `kernel-de848149a9845547ae290b5499da4200` |

记录位置：`B/<task>/.atrex-supervisor-runtime/<scope>/measurements/records/<gateway>/record.json`；封存源码：同一 `measurements/kernels/<kernel>/kernel.py`。读取的三个 `B/<task>/result.json` 都记录 `completed`、`promoted`、最后晋升 gate=`PASS`；对应候选测量都记载5/5正确。这里只认证这些字段确实存在及其来源关联，不认证旧速度或新合同有效性。

| 原文件 | 独立读得 SHA256 |
| --- | --- |
| `B/manifest.json` | `afb641f21c5dffeb055c644bf7566fbcc4aee6f72598b450c09923fbf137a57d` |
| P47 record.json | `ed229af566ecbf418f7dfc326094bb429430e780c521acfc939816bf0a4a3dba` |
| P48 record.json | `0eda55d4165a886dbef7eb787dce9f1d7e1d03577b15a1795e8c02903283bbee` |
| P49 record.json | `d11a0e2320a9f18ab1a79f3204112fde93e1c81765f5567afa57197c19393727` |
| P47 result.json | `50002e6cbf0242a30bfe5497d279bc3203e3b7bd712d676831aafbaad40ac28f` |
| P48 result.json | `7d55c50bae566df42ef6d6f163272292d91b63b07266904ffddc02e7511b55da` |
| P49 result.json | `71515b24f209ccdcc728752283b46d4c55ac3853eee7e5ceed9dba70a19af5ab` |

## 逐题可达路径和影响

**P47 Sum**：第232行 `ModelNew = Model`；`Model.forward` 第228–229行调用 `_sum_reduce_dim`。该函数第155–156行在 `x.dtype != torch.float32 or nd == 0` 时直接返回 `torch.sum(x, dim=dim, keepdim=True)`。这确实执行目标归约，不是分配操作。FP32、rank=3 的旧主输入不满足该 guard；新合同当前列出的正数rank-3 FP32边界也不触发此 guard。因此不能称“原主输入用sum兜底得到了加速”；可以确定源码包含被当前整体候选规则禁止的回退。

**P48 Mean**：`ModelNew.forward` 第90–104行仅在3D、dim=1、FP32、CUDA、contiguous且 `rows=I//4//GROUPS >=1`、`BLOCK_J>=J`、`rows*4*GROUPS==I` 时返回 Triton 输出。第30、32行固定 `BLOCK_J=4096`、`GROUPS=8`。其余路径第104行直接返回 `torch.mean(x, dim=d)`。

这是新边界合同上的具体反例：`harness/contract.json:33` 的四个 shape 对应 I=1、1、33、257；I=1时rows=0，I=33时rows=1但32!=33，I=257时rows=8但256!=257。即使其他guard均满足，四者都会进入第104行。**这是源码条件与整数算术推导，未在GPU执行，不虚称动态复现。** 原主shape I=4096、J=4095则满足条件，不能把其旧计时称为已经证实的fallback计时。

**P49 Max**：`ModelNew.forward` 第160–161行在非连续或空输入时返回 `torch.max(x, dim=self.dim)[0]`。可用非连续且归约维非空的输入构造到达该分支的合法情况；并非所有空输入都能成功返回，因为被归约维为空时参考算子也可能报错。旧主输入及当前正数连续边界不满足这个guard；同样只确认有该回退，不推断旧实测实际调用它。

`torch.empty`、原子归约输出初始化 `torch.zeros` / `torch.full(-inf)` 不代算sum/mean/max，不能据这些调用指控目标算子fallback。初始化应纳入完整forward计时；若本项目另行禁止这些初始化API，应明确记录为更严格实现政策，不能混淆其语义。只因shape分支存在也不能认定作弊。

## 修正建议与重跑边界

附加具体风险（静态下标证明，尚未动态执行）：同一P49源码第129–132行的通用 `_max_dim1_kernel` 以步长8遍历归约轴，但 `tl.load` 的mask只有列条件 `mask[None,:]`，没有 `r0+rows<R`。在新合同边界shape `(2,33,31)`、dim=1，forward的aligned_ok因33不是16的倍数而为false，进入该通用路径（第205–209行）。最后一个batch、最后一轮r0=32、rows=7、列j=30时，列mask仍true，线性地址为 `1*33*31 + (32+7)*31 + 30 = 2262`，而输入最后有效下标是 `2*33*31-1 = 2045`。这证明源码构造了越界加载地址；**没有观察到GPU崩溃或具体错误输出，不能编造动态后果。** 独立CPU整数核算输出见本次工具记录`f72f25`。

建议只在yjx的复用副本将归约边界也纳入mask，例如按广播形状联合 `(r0+rows[:,None] < R)` 与列mask，并保留无效值`-inf`的max语义；由实现角色审定后重测新候选。该问题是具体实现缺陷，区别于仅仅“warmup或预算不同”；不能只移除PyTorch回退就声称完成边界支持。

由Lead将本项登记到 `docs/队友差异与纠错.md`，分类为“已证实候选包含回退，与本项目硬合同不兼容”；不改starmind，不将预热/预算差异称为队友错误。

若复用算法，在yjx生成新候选：正式支持域内使用完整自定义归约；不支持输入应显式失败，不用PyTorch兜底。P48须覆盖非32倍数的归约长度及其边界，不能仅删fallback后保留未返回路径。改后源码哈希变化，重新跑正确性、边界、反作弊、新进程、eager/compile的统一合同，原晋升结果不能继承。若本轮搜索预算/模型亦变，旧候选重测仍不能替代新预算下的C0优化成功率和调用成本。

旧manifest实读warmup=3、timing_trials=100、token_budget=12000000、fp32、seed=42、deepseek-flash/thinking=high。它与新合同的差异明确分组，不混算。当前三份候选可标为“新合同源码审查拒收3/3”；**不能把这个数写成新合同GPU实测成功率0/3，后者尚未运行。**

## 可复现命令与范围

已执行命令（PowerShell，退出码0；只输出证据，不写远端）：

```powershell
Get-Content -LiteralPath 'C:/Users/LanTF/Documents/ChatGPT/Researching/yjx_kernel/reviews/read_fallback_sources.py' -Raw | & 'C:/Windows/System32/OpenSSH/ssh.exe' -o BatchMode=yes -o ConnectTimeout=10 MyProject python3 -B -
```

探针仅标准库和白名单路径；不导入候选、torch或项目运行模块，不读取key，不启动GPU/LLM。源函数摘录/完整reference及哈希在该命令stdout（本次工具记录 `289794`）；本文件保留具体结论和关键哈希。复查时若哈希不同，应作为新版本审查，不能沿用此判定。

尚待验证：GPU动态路径、正确性/速度、签名真伪、新合同全部反作弊覆盖、历史美元费用。**没有任何正向性能或迁移结论获认证。**
