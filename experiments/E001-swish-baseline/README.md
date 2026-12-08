# E001 · Swish：原版与候选复测

当前进度：已有候选通过 5/5 正确性检查；原版 39.0967 ms、候选 15.6045 ms，本次加速比 2.50548。当前只做「步骤 5」ABBA 顺序复测，检查候选前后耗时变化；此前步骤保留为过程记录。

- 用户已回传环境检查：PyTorch 2.9.1+cu128、CUDA 可用、4 张 GPU、Triton 3.5.1。
- 已准备 `reference_once.py`；这里只准备入口，运行状态以 `runs/*/reference_once.json` 为准。
- 读取原始 `25_Swish.py`，不缩小输入、不调用模型、不修改上游代码。
- 本步没有性能计时，也没有优化候选的正确性结论。不能当作新基线已完成。
- 正式计时沿固定 KernelBench 的原有方法，在后续步骤接入。

在服务器执行：

```bash
/data/weiruiyang2024/starmind/.venv/bin/python /data/weiruiyang2024/yjx_kernel/experiments/E001-swish-baseline/reference_once.py --gpu 1
```

脚本先检查 GPU 1 的计算进程和利用率，运行后保存原题/脚本哈希、环境、输入输出形状和 PyTorch 分配显存峰值。资源检查不是跨用户预约；使用共享 GPU 前遵守组内约定。


## 步骤 2 已完成；当前准备步骤 3：测原版耗时

已核对 `runs/20261027-181204-pid2364886/reference_once.json`：原版完整运行成功；输入输出均为 `[4096, 393216]`、FP32；PyTorch 分配显存峰值 18 GiB。这个记录没有计时，也没有候选正确性结论。

下一步运行：

```bash
/data/weiruiyang2024/starmind/.venv/bin/python /data/weiruiyang2024/yjx_kernel/experiments/E001-swish-baseline/measure_reference.py --gpu 1
```

- 直接加载固定版 KernelBench 的 `timing.py`，使用原有 `time_execution_with_cuda_event` 与 `get_timing_stats`；不重写 CUDA-event 计时循环。
- 原题、原尺寸、FP32、PyTorch eager、seed 42；预热 3 次，101 次测量丢首个，保存 100 个样本。保留原有清缓存行为。
- 调用包装仅运行完整原版 forward，并在下一轮前释放输出：原题单个输出是 6 GiB，不能把上一轮输出继续留到下一轮造成额外占用。上游源码不改；此生命周期选择明确记入结果，后续候选比较必须沿用同一口径。
- 直接加载计时文件，避免包入口额外加载与本步无关的 API 客户端和联网价格表。
- 在测量前、过程中和结束后查看该卡计算进程；检测到外部进程或查询失败时将本次计时标为不可用。轮询不能替代组内预约。
- 每次在独立 `runs/*-timing-pid*/reference_timing.json` 保存原始样本、官方统计、版本/哈希、显存峰值与干扰记录。
- 这里只准备计时入口。实际是否完成以对应 JSON 为准；尚未接入 Atrex、新候选正确性检查或 ncu，不等同于完整新基线验收。

用户自建的 `E001.sh` 仍保留原版单次运行命令；本步骤使用上面的新命令。

## 步骤 3 已完成；当前准备步骤 4：已有候选的正确性与速度复测

已读取 `runs/20261027-182215-timing-pid2379305/reference_timing.json`：状态 `timing_completed`；原版 100 个有效样本平均 **39.0939 ms**，官方统计标准差 0.0396 ms，显存峰值 18 GiB，进程检查未发现其他计算进程或查询错误。仍只是原版参考耗时。

当前只需运行一条命令：

```bash
/data/weiruiyang2024/starmind/.venv/bin/python /data/weiruiyang2024/yjx_kernel/experiments/E001-swish-baseline/compare_swish.py --gpu 1
```

它连续完成：5 次正确性检查 → 本次原版计时 → 同口径候选计时 → 保存本次加速比。正确性不通过则停止；检测到其他计算进程或占用查询失败时不把结果当作有效比较。无需调用模型，也不启动 ncu。

### 候选来源与本步的用途

`candidate_swish.py` 原样复制历史 a1 / L1_P25 的候选，其 SHA256 为 `70b85d494c1479d8aa31bc0ccbc8687df94007cc211d97c5957e3ffa95a9d7b3`，具体来源和旧记录位置见 `candidate_provenance.json`。本步重验代码和测量链路；不把旧 agent 搜索记为本轮新实验，不证明当前新基线或经验机制有效，也不冒充 Atrex supervisor 的 ABBA 晋升验收。

### 使用的检查与测量

- 固定 KernelBench `423217d9` 的原题、原始尺寸、FP32；候选内自带的输入函数不使用，只使用原题输入。
- 直接提取固定版 `eval.py` 的正确性函数及所需定义，避免导入无关 API 客户端。5 个输入 seed 按原函数从 seed 42 产生，`atol=rtol=1e-4`。
- 针对这道大张量题，沿用旧适配器的必要内存处理：每轮检查后释放上轮输入/输出；`comparison_memory.py` 原样保留旧 `bounded_allclose`，分块调用相同 `torch.allclose` 并对所有块取逻辑与。覆盖完整输出，未缩小题目或抽样；原题和候选 forward 仍完整执行，候选看到的 torch 不改。
- 计时仍使用未修改的固定版 `timing.py`，每版预热 3 次、101 次测量丢首个、保留 100 次。两版同样每轮释放输出，保留官方清缓存逻辑，原始样本一并保存；加速比取本次两版未舍入平均耗时的比值。
- 本步按原版后候选顺序完成一次比较；不是正式 supervisor 验收。首次 Triton 编译在正确性检查阶段，不计入候选性能。

每次结果放入新的 `runs/*-compare-pid*/`：`comparison.json` 保存判断、样本和配置，`summary.txt` 提供简短结果，`sources/` 保存此次代码快照。`--check-only` 只检查来源、导入和资源状态，不进行 GPU 计算。

准备脚本不等于运行完成；实际结果以新的 comparison.json 为准。此前的 `E001.sh`、`Test_time.sh` 和所有已有结果均保留。

## 步骤 4 已完成；当前步骤 5：一次 ABBA 顺序复测

已读取 `runs/20261027-183240-compare-pid2395327/comparison.json`：

| 项目 | 本次实测 |
| --- | --- |
| 正确性 | 5/5，通过 |
| 原版平均耗时 | 39.0967 ms |
| 候选平均耗时 | 15.6045 ms |
| 本次速度比 | 2.50548 倍 |
| 原版 / 候选测速阶段 PyTorch 分配显存峰值 | 18 / 12 GiB |
| 检查到的其他计算进程 / 查询错误 | 无 / 无 |

候选标准差约 0.25 ms：最初几次约 16.44 ms，后段约 15.53 ms。存在可见的时间变化，暂时不能把原因归到 GPU 频率或缓存；这些原因未被测量。下一步只针对这项已观察到的不确定性检查一次顺序，不更改预热次数、容差、题目尺寸或候选代码。

```bash
/data/weiruiyang2024/starmind/.venv/bin/python /data/weiruiyang2024/yjx_kernel/experiments/E001-swish-baseline/compare_swish.py --gpu 1 --abba
```

这一条命令先执行固定的 5 次正确性检查，再顺序测量 **原版 A → 候选 B → 候选 B → 原版 A**。每段仍预热 3 次、保留 100 次 CUDA-event 耗时，总计 400 个有效样本。保存每段均值、原始样本、首尾各 10 次均值、两个方向的速度比，以及同实现全部 200 个样本的平均耗时比。

本步骤借用既有 ABBA 的交错顺序来检查顺序影响，未调用或替代 Atrex 的 GatewayABBAValidator，不是正式晋升验收。它仍是同一历史候选复测，不是新的 Agent 搜索或跨任务迁移结论。不启用模型或 ncu，不改变历史结果；旧版 runner 备份在 `backups/swish-step05-20261027/compare_swish.before.py`。

新结果自动写入 `runs/*-abba-pid*/comparison.json` 和 `summary.txt`。未实际运行前，本步骤状态仍为「脚本已准备」。
