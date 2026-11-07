# 输入生成来源与墙钟开销：固定路径为CPU生成，CUDA生成需修订合同

2026-11-08，独立只读源码复核。**固定KernelBench与队友当前P47调用路径均未设置default_device=cuda；原题在默认CPU上rand，再搬到CUDA。可以设计固定CUDA generator的新协议来减少准备与传输开销，但不能以同一seed保证与旧CPU输入逐元素相同，不能作为当前合同的无变化实现优化。** 本轮未改源码、seed或v3，未运行GPU/LLM。

## 固定来源证据

重新读取服务器工作树并核对固定版本，文件hash与既有 `harness/provenance.json` 一致；不是只根据Git HEAD推断源码未变。

- starmind HEAD：`e09fc766c2177445ae6190a4cda01f3c342b535a`。
- KernelBench HEAD：`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`。
- 原始源码与hash：`input-generation-source-evidence.json`；timing及默认设备搜索：`input-generation-supplement.json`；可点击副本在 `input-generation-sources/`，仅复制供阅读，未导入执行。

| 来源 | 精确证据与含义 |
| --- | --- |
| [P47原题](input-generation-sources/p47_reference.py) 30–36行 | `[128,4096,4095]`，`torch.rand(batch_size, dim1, dim2)`，没有device参数 |
| [KernelBench eval](input-generation-sources/kernelbench_eval.py) 65–68行 | set_seed分别设torch.manual_seed和torch.cuda.manual_seed；这不改变默认分配设备 |
| 同文件 750–767行 | 从初始seed生成trial seeds，每例set_seed后先get_inputs_fn，再_process_input_tensor |
| 同文件 370–391行 | `_process_input_tensor`先处理dtype，再`.to(device=device)`；GPU生成不是此函数的行为 |
| [队友evaluate](input-generation-sources/team_evaluate.py) 40–46行 | 设当前CUDA设备，再调用固定KernelBench的5次正确性检查；没有set_default_device |
| [队友task](input-generation-sources/team_task.py) 38–48行 | 构造候选时set_seed，先get_inputs，再_process_input_tensor到CUDA |
| [KernelBench参考计时](input-generation-sources/kernelbench_timing.py) 47–65行 | set_device、set_seed(42)，get_inputs后才`.to(device, dtype)` |

另只读搜索 baseline/kernelbench、baseline/execution.py、固定KernelBench src/kernelbench和scripts，共74个Python文件；`set_default_device`、`set_default_tensor_type`、`with torch.device`、`default_device`均无命中。结论限定为已核对的正常P47调用链，不泛化到任意第三方候选的全局副作用。`torch.cuda.set_device(0)`选择当前CUDA卡，不会把未指定device的torch.rand变成CUDA分配。

关键hash：队友evaluate `375979e6da790e83b4b546252b088b34ce8c2ebd6a2fb950b7f048f0e2401e82`；KernelBench eval `b42ce1268ec64ee7274db307ab98945c1e868792b54689554014b28c41787ee6`；timing `eaabdad5dd042cfaac7159713b5f0c17a9244e65622b504eb3ca909d780854c5`。

## 当前worker多做了什么

`harness/worker.py:58` 明确用 `torch.Generator(device="cpu").manual_seed(case['seed'])` 和CPU float32 rand。147–153行生成后复制到复用的GPU缓冲区；174行把**整个输入**拷回CPU与原输入精确比较，检查模型是否修改输入。185–188行另生成计时输入，计时后再次完整拷回检查。

单个原shape输入为8,587,837,440字节，即7.998046875 GiB，略小于8GiB。

完整成功运行的静态工作量：eager18例、compile18例、candidate_0九例、candidate_1九例，共54个正确性case，其中30个原shape、24个小边界；四个worker各另生成一次原shape计时输入，总计**34次大输入CPU生成**。仅这些大输入的逻辑数据量，H2D约271.934 GiB，输入完整性检查的D2H也约271.934 GiB，合计约543.867 GiB；不含边界、小输出、内部内存访问。这是源码推导量，不是总线计数器或已发生的完整实验实测量；v3提前终止，没有发生全部工作。

随机生成、H2D和D2H检查均在100次CUDA-event计时循环之外，因此主要增加作业墙钟和CPU内存/传输负担，不应直接加到kernel latency。v3 eager实测wall_seconds约236.460秒，100样本median约10.6921毫秒；这提示准备、验证和其他非计时工作值得分阶段测量，但现有日志没有rand/copy/compare的独立墙钟，**不能把236秒全部归因于CPU随机生成**。first_forward_wall_seconds也在CPU生成和初次复制之后才开始记录。

## 固定CUDA generator方案：可行边界

可在后续固定软件/硬件栈中，每个case创建或重置专用 `torch.Generator(device="cuda:0")`，以现有派生seed、相同shape/dtype/layout和同一精确随机API生成。不得只用全局manual_seed，也不得让模型构造、编译或其他调用消耗共享generator状态；不得依速度或正确性选择seed。

保持不变的要求：原shape、float32、均匀[0,1)数学分布、5随机+4边界、现有 `seed:repeat:case_index` 派生规则、两轮独立case、NaN/Inf与容差、单卡隔离、10/100 median、eager+compile、候选独立复测。每个case在所有覆盖它的实现中须输入逐元素一致；各worker计时仍统一r0_case0，candidate_1正确性仍用r1计划。

**同一seed的CPU RNG与CUDA RNG不承诺产生相同序列。** 固定seed只定义各自生成器的起点；跨设备、版本和随机API的bitwise复现不能默认成立。必须记录PyTorch/CUDA/GPU、generator设备与具体API，并在新协议验收中证明跨新进程、各实现的输入一致。`rand(..., out=buffer)`和`buffer.uniform_()`不能未经验证任意互换。

保留当前防缓存/防修改保护：同shape多个case继续覆盖同一GPU分配；不能为了省拷贝删除输入完整性检查。可评估在GPU上保留独立原值，或以相同专用generator重建期望值后精确比较，比较放在计时之外；这会增加临时显存与GPU工作量，需要在A30上验证峰值及释放顺序。只做少量抽样或仅比较seed元数据不能等价替代逐元素完整性检查。验证输入一致与反作弊的证据不能交给候选自行出具。

## 合同变更界线

当前 `contract.json:33` 已明确写 `distribution="torch.rand_cpu_uniform_0_1"`，不能把worker改CUDA而仍保留这个名字和原fingerprint。即便数学分布、shape与seed完全保留，输入样本集及生成设备也已改变。

若采纳，应由Lead与Verifier记录修订理由，更新输入规则/合同版本与canonical fingerprint，准确写明CUDA生成方式；新job/output完整重测eager、compile和两个候选进程，记录新输入证据。受影响的正式对照必须在同一新合同下重评，旧CPU协议结果不混算为同一输入合同成绩。P47原始候选和原生成metadata保持不变。

本报告提供源证据和后续设计边界，不实施或提前认证CUDA随机方案。v3继续保留原CPU合同和原seed；其已发生的终态详见 `preflight-v3-review.md`。更改输入生成不是修复当前compile缺用户名错误的必要条件，应与该设施修复分开记录。
