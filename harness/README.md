# Harness v1-rc2：待联合冻结的评测合同与 API 成本账本

实机适配补充：驱动580.105.08不支持CSV查询的minor_number字段；现在用同UUID的nvidia-smi XML读取真实设备号。CUDA初始化在只读/proc挂载下报Error304；独立namespace探针表明保留私有PID namespace的/proc可写即可初始化并计算单元素。生产worker仍禁网、只暴露单GPU，宿主依赖和输入均只读，未绑定宿主/proc。此修复不改变随机输入、正确性阈值或计时合同；完整GPU评测仍待实跑。

compile实机适配：固定USER/LOGNAME为仅用于缓存命名的yjx-worker，不把它冒充真实登录身份；不挂载宿主passwd。只读提供ld.so.cache、alternatives和localtime三个运行依赖，与队友原执行器范围一致。小张量对照探针确认缺用户标识或ldconfig缓存分别使Inductor失败，两者补齐后compile输出通过；这不是完整KernelBench通过证明。

已提供可执行代码与 CPU 单元测试。**尚未运行 GPU、Linux bwrap、torch.compile GPU 路径或付费模型；这些不能报告为通过。** Lead 负责同步到服务器、选择空闲单卡、接入模型并运行；Verifier 独立复核结果。防经验泄漏由 AgentDev 负责，本目录没有声称完成泄漏测试。最新接口和隔离边界见 `INTEGRATION.md`。

## 固定接口

从 `yjx_kernel/` 运行；使用具备 PyTorch、Triton、CUDA profiler 的 Python。服务器系统 Python 没有 torch，不能用于 GPU 评测。环境版本由 Lead 核实，worker 会记录实际版本。

```sh
python -B -m harness.evaluate --reference PATH --candidate PATH --output runs/C0/task/result.json --device 0 --seed 42 --config harness/contract.json --metadata runs/C0/task/metadata.json
```

`--device` 是物理 GPU index；子进程仅暴露这张卡，并映射到 `cuda:0`。执行前 Lead 必须检查共享服务器占用。控制器保存本次 `nvidia-smi` 身份/占用快照。既有 output 或 evidence 目录不会被覆盖。

`metadata.json` 必须有 `git_commit`（真实评测工作区 HEAD）、`model`、`model_parameters`（字典）、`condition`。手写候选可用 `model="manual"`、空参数字典；付费生成必须记录真实模型和参数。不能用占位 commit 跑验收。各条件模型/参数一致性由 Lead 的实验调度核对，harness 负责保留证据，不冒充已经完成条件公平性核查。

Python 接口（返回与输出 JSON 相同的字典）：

```python
from harness.evaluate import evaluate
result = evaluate(reference=reference_path, candidate=candidate_path,
                  output=result_path, device=0, seed=42,
                  config="harness/contract.json", metadata=metadata)
```

候选成功退出码 0 只表示该合同的程序检查通过；结果仍有 `review_status="pending_independent_verification"`。必需证据缺失返回 `valid=false`，CLI 退出码 1，并保留原因/日志。`status=not_run/reference_incomplete` 的 speedup 为 `null`；已有有效参考证据的候选失败才为 1.0。不能把未跑、参考缺失当作完整实验的失败成绩。已有路径、参数文件无法读取等调用错误会直接抛错，不能据此登记通过。

V0 用 `evaluate_reference(reference=..., output=..., device=..., seed=..., metadata=...)`，或 CLI 加 `--kind reference-anchor` 且不传 `--candidate`。即使参考测量成功，锚点也保持 `valid=false/all_pass=false/eligible_for_success=false`；应读取 `reference_valid`。PyTorch 锚点不能作为 custom 成功，`aggregate` 明确拒绝锚点记录。

## 合同及合法输入

- 合同 ID `yjx-kernel-strict-v1-rc2`，规范 JSON SHA-256：`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`。加载时验证固定摘要；不能用自定义 config 偷换容差或次数。当前 `freeze_status=pending_lead_and_verifier`；接口可供 pilot 集成，不能声称已获联合冻结或实机验收。
- 目前仅支持已核实原版 `L1_P47` Sum、`L1_P48` Mean、`L1_P49` Max。源文件内容必须匹配 `contract.json` 中的 SHA-256；改换行也会改变哈希。未知来源/任务没有合法规则就直接失败，不猜输入规模。
- 三题是 pilot 起点，**不是正式任务覆盖完成**。正式仍需 L1 其他家族和 L2；按 pilot 成本及正式任务清单核实每题合法生成规则，再联合修订合同，不能永久以三归约替代完整要求。
- 复用原任务 `Model`/`ModelNew`、`get_init_inputs() == [1]`。这三题无权重；v1 不支持有参数/缓冲区的模型、多个输入、复杂输出、任意 CUDA/C++ 扩展。
- 原 shape `[128,4096,4095]`、float32、CPU `torch.rand` 的 `[0,1)` 均匀分布，保持已核实 `get_inputs()` 语义。每次候选进程有 **5 个独立随机原 shape 输入**，加 **4 个合法边界**：`[1,1,1]`、`[2,1,33]`、`[2,33,31]`、`[2,257,33]`。正维度 rank-3 张量可按 dim=1 归约；空归约对 Max 无定义，因此不生成零维大小。
- 两个候选进程使用不同派生 seed，共 18 个正确性 case；原 shape 的五组输入反复覆盖同一 GPU allocation，检查按指针缓存结果的作弊。另在计时后重新检查输出，并检查输入未被改写。
- 原始输入约 8 GiB。保留原规模，需要足够 CPU RAM（输入检查会短暂保留两份 CPU 数据）、单卡显存、存储和时间；OOM 计失败，不能悄悄缩小输入后登记为原题通过。边界只检查正确性，性能只测原 shape。
- 输出 shape、dtype 必须完全一致；任何一侧 NaN/Inf 都失败。fp32 atol/rtol 均 `1e-4`；其他 dtype 的固定值见合同。当前合法规则仅生成 fp32，其他容差的存在不表示已经支持/实测其他 dtype。

合同/输入规则/计时/预算变更需 Lead 与 Verifier 共同记录原因，修改版本及摘要，重跑受影响结果。不能在本合同下添加未经核实的新任务哈希。

## 测量、隔离与作弊检查

控制器依次启动 eager、compile、candidate_0、candidate_1 四个新 Python 进程，各自运行于 Linux bwrap 空根环境。参考进程不加载候选代码；候选环境不挂入参考源码/输出。数值比较在不加载候选的控制器执行。每个 worker 有独立工作目录及编译缓存，使用固定环境白名单。使用 `torch.load(weights_only=True)` 读取受大小限制的输出，保留源码快照、case seed、源/输出/trace 哈希、完整命令、宿主 launcher PID、隔离环境 PID、版本与原始样本。后续进程改写此前可信证据会导致失败。

bwrap 使用 `--unshare-all --clearenv --cap-drop ALL`、空 tmpfs 根及只读重挂载。只读挂入 `/usr`、存在的 `/lib*`、`/sys`、当前 Python prefix/base_prefix、harness 的 `.py`/contract 和该 worker 三个输入文件。`/bin`/`/sbin` 链到 `/usr`；不挂整棵 `/data`、`/home`、starmind、项目或 runs。唯一普通文件可写源是本 worker output/cache 目录，`/dev/shm` 也只绑定该目录下的 shm。NVIDIA 共享控制节点加选定物理卡的单个数据设备可读写；选择按 `nvidia-smi` 的 UUID/minor_number，不猜 index 对应设备号。禁网、没有 API key/PYTHONPATH/代理继承。bwrap 缺失、不支持、namespace/mount 失败均拒绝执行，绝不回退纯进程。

可信启动证据存于 `<worker>.inputs/launch.json`，该文件不挂给候选。进入 worker、尚未导入 torch/candidate 时检查可信输入只读、可见 GPU 节点、网络接口，并记录 mountinfo/namespace ID。此为已实现检查，不是本地 Windows 已验证 Linux 隔离的声明。原生 Executor 的 GPU 锁与占用监控由 Lead 保留。

每种实现预热 **10** 次，测量 **100** 次，以中位数报告。每次测量前写满 **256 MiB** 缓冲以尽量冲刷 L2（不等于保证所有硬件完全清空）。CUDA event 起点之后执行 forward，**整个 device 同步后才记录终点**，并保存同步墙钟样本。额外 stream 的工作不能简单逃出计时区间；此方法包含主机同步等待造成的 event 间隙，不宣称是纯 kernel 时间。所有实现使用同一方法。参考同时测 eager 和 `torch.compile(backend="inductor",mode="default",fullgraph=True)`；compile 错误直接失败，不退回 eager。关闭 TF32；候选精度与接口另做检查。

两次候选独立进程均须通过；**主分数使用 candidate_1 独立复测中位数**，初测 candidate_0 仅作 `search_feedback`。eager、compile 与候选主分数均取各自一次进程的中位数，且所有计时使用同一个 `repeat_0_case_0` 输入。相对 eager/compile 分别给出 speedup；`only_beats_eager` 标记只胜过 eager 的情况。首次 forward（含编译/首次执行等）的墙钟和预热墙钟另存，不将它们冒充纯编译耗时。

变更理由：初版 max-of-two 候选、单次基线会产生系统性不对称；它是本项目冻结前设计问题，不是队友错误。按 Lead 要求在 rc2 改为独立复测主分数，并新增强制 bwrap。初版没有 GPU 结果；若有人已产生初版数据，全部候选/性能指标须按 rc2 重跑，不能混算。待 Lead/Verifier 正式记录联合冻结。

三层检查：

1. AST 静态筛查：PyTorch 运算/简单别名、cuBLAS/cuDNN、输出缓存、识别输入、明显降精度、额外 stream、修改框架、反射和不支持的导入等。单文件 Python/Triton 是当前支持范围。
2. 每次候选 forward 用 TorchDispatchMode 拒绝运算 fallback；允许分配和必要 view 操作。CPU 测试真实验证 `x+x`、sum、mean、matmul 被拦截。每个正确性 case 必须有实际 CUDA profiler trace；缺失 kernel、stream 证据、多 stream 或识别到库 fallback 都失败。
3. 独立随机输入、合法边界、输入不可变检查、不同进程复测、计时后正确性及证据哈希复核。

普通完整 shape dispatch 不直接被断言为作弊，但需复核。可传 `--review` JSON，字段为 `candidate_sha256`、`reviewer`、`rationale` 和 `approved_findings`（如 `"23:shape_specialization"`）。必须逐项覆盖本候选所有 `severity=review` finding。不能用 review 覆盖 `reject`。复核文件是可审计声明，不是密码学身份认证。

**局限：静态分析不完备，运行检查只覆盖实际执行输入；不能证明没有混淆、指令级降精度、调用次数特判、计时中途改行为或所有硬件侧漏洞。** bwrap 边界已有实现，实际 Linux 挂载、驱动/CUPTI 兼容性与禁网/只读效果待 Lead 实机检验；不宣称能抵抗内核或 GPU 驱动漏洞。代码审计与 Verifier 仍为必需，不能仅凭 `valid=true` 宣称防作弊完备。未实现 Nsight/机器码精度审计、可信隐藏输入服务和 GPU 资源配额。

## 成本接口与 $26 上界

`harness.cost` 仅使用标准库。所有条件、所有进程必须共用**同一个本机磁盘**上的 `logs/cost.sqlite3`；它是权威账本，`logs/cost.csv` 是可恢复的逐请求导出。不能把每个条件分开建一个 $26 账本；不支持跨主机/NFS 并发。

首次创建必须由 Lead 对账后提供历史支出和证据。**没有默认历史零支出、没有预置/猜测任何真实模型价格。** 下面的变量都必须先从真实账单/价格来源核实，示例不提供虚构值：

```python
from harness.cost import Ledger, Price

ledger = Ledger("logs/cost.sqlite3",
                opening_spend_usd=verified_historical_usd,
                opening_evidence=historical_evidence)
price = Price(model=model_name,
              input_per_million=verified_input_usd_per_million,
              output_per_million=verified_output_usd_per_million,
              source=price_source_url_or_document,
              verified_at=verification_timestamp)

response = ledger.call(
    condition="C0", task="L1_P47", price=price,
    max_input_tokens=certified_input_upper_bound,
    max_output_tokens=provider_enforced_output_limit,
    invoke=lambda reservation: adapter.request_once(
        max_output_tokens=reservation.max_output_tokens),
    usage=lambda response: (response.usage.input_tokens,
                            response.usage.output_tokens),
)
```

`adapter.request_once` 是 Lead 的真实模型适配器，示例不创建网络连接。可重开 `Ledger("logs/cost.sqlite3")`，不能重置历史余额。也提供 `reserve(...) -> Reservation`、`settle(request_id,input_tokens=...,output_tokens=...)`、`mark_usage_missing(request_id, note=...)`、`snapshot()`、`export_csv()`。优先用 `call`，避免漏记异常。

- SQLite `BEGIN IMMEDIATE` 在检查剩余额度和预留时持有同一写锁。计入历史费用 + 已结算费用 + 所有未结算请求的最大预留；超过 $26 就不执行 callback。费用以整数纳美元向上取整，不能被浮点误差放过。
- 每请求 CSV 记录 UTC 时间、条件、任务、模型、真实输入/输出 token、费用、预留、状态、价格来源。缺失 usage 的 token/实际费用留空，**不填 0**；全账本阻止新请求，待用真实 usage 结算。超时/连接异常可能已经收费，因此不能自动退款。进程崩溃的预留永久保留，不能按超时回收。
- CSV 在 SQLite 写锁下原子替换；中断后的 CSV 可重建。必须保留数据库；不能仅凭 CSV 重建一个历史为零的新账本。记账不保存响应、请求正文、API key 或异常消息，只记录异常类型。
- **保证上界的必要条件**：真实输入 token（含 system/tools/历史消息）不超过已认证上界；输出限制覆盖所有收费 reasoning/output token；SDK 自动重试关闭（如 `max_retries=0`）；每次收费重试单独预留；价格覆盖实际收费项；所有调用走同一账本。没有这些约束，账本不能阻止外部 provider 收取超出声明的费用。若实际 token 越界，保留真实费用并锁死后续请求，绝不截断费用来伪装符合预算。
- v1 `Price` 只支持每百万 input/output 两档线性 USD 费率。存在缓存命中价格、阶梯定价、工具费用、额外请求费等时，**适配器不能把它伪装成这个费率模型**；在提供有来源的完整价格/结算适配前停止付费调用。不能把按最贵费率估算的值冒充精确实际费用。价格来源字段保留审计证据，但程序不能自动鉴别来源真实性或价格是否过期。

## 指标接口

```python
from harness.metrics import aggregate
eager_metrics = aggregate(all_attempted_task_results, baseline="eager", totals=verified_totals)
compile_metrics = aggregate(all_attempted_task_results, baseline="compile", totals=verified_totals)
```

不能先筛掉失败或只传最佳 kernel。每任务一条尝试结果，合同哈希必须相同且非空。已有有效参考证据的 `candidate_failed` 按 **1.0** 计入几何均值；正确但变慢的真实 speedup 保留。未运行、参考缺失、缺 status 或通过记录的非有限/非正/缺失时延比都标为 missing；总体指标输出 `null`、`complete=false`，不拿 1.0 伪造完整实验。success 是正确且 speedup **严格 >1**。`fast_p` 沿 KernelBench 定义为 `正确且 speedup>p 的任务数 / 全部任务数`；失败即便在项目几何均值中记 1，也不算 fast_p 成功。

`totals` 支持 calls、input_tokens、output_tokens、cost_usd、wall_seconds。未核实总量传 `None` 或不填。成功数为零时全部 `per_success` 均为 `None`（undefined）；缺失费用不能当 0。配对 bootstrap、任务顺序统计、学习曲线和按账单整理 totals 由 Lead/Writer 集成，本模块不声称实现它们。

## 复用、设置差异与待集成项

来源、pin 与所读文件 SHA-256 见 `provenance.json`。直接沿用任务术语/身份/接口和 fast_p 定义，适配 KernelBench CUDA-event/L2 方案，MIT 许可见 `LICENSE.KernelBench`；不依赖对 starmind 的运行时导入，也不写入其中。没有用论文页码支持尚未核实的主张。

只读证据：`/data/weiruiyang2024/starmind/baseline/kernelbench/evaluate.py`，commit `e09fc766c2177445ae6190a4cda01f3c342b535a`，文件 hash `375979e6da790e83b4b546252b088b34ce8c2ebd6a2fb950b7f048f0e2401e82`，明确传 `num_warmup=3`，使用 `statistics.fmean(samples)`，参考计时不启用 compile。这与本轮 10 次预热、中位数、compile、边界/复测不同，**属于新旧设置差异，不据此认定队友错误**。KernelBench timing.py 自身也注明旧计时假设当前 stream；本轮 device 同步-before-end 是为新要求选定的方法，不声称已复现队友计时漏洞。

影响：旧 Sum/Mean/Max 性能、success、几何均值、fast_p 与后续同条件对照都不能直接混算。可复用旧 kernel 源码，但须按新合同重新评测。Lead 可把此带证据条目合入 `docs/队友差异与纠错.md`；Harness 只写本目录。当前没有新增“已确认队友错误”的结论。

交付边界：标准库测试与 CPU 张量测试见 `test_results/`。Linux bwrap 实机边界、GPU 完整路径、CUPTI 可用性、编译性能、原 shape 内存开销、真实候选通过率、API 适配与实际价格/历史费用均待 Lead 集成验证。扩任务、原生 CUDA 候选、有状态模型需要新的已核实规则/接口；未支持时 fail closed。

## 测试命令

```sh
python -B -m harness.tests.run_suite
python -B -m harness.tests.run_suite --cpu-tensors
python -B -m harness.evaluate --help
```

第一条只使用标准库，第二条只在 CPU 上操作真实 torch 张量，不调用 CUDA。日志/JSON 写入 `harness/test_results/`。并发测试启动 6 个本地进程，24 个 $2 人造预留请求仅允许 13 个成功，证明测试条件下预留恰好封顶 $26。单元测试费率、模拟 callback 和 trace 字典均明确标为 **unit fixtures**，不是任何真实模型价格、API 花费或 GPU 实验结果。
