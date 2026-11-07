# 给 Lead / Verifier 的接入交付

2026-11-08 03:25 Perth 更新：用户已要求暂停，GPU接线不启动；当前文件、指纹、CPU结果和未完成项以 `PREFLIGHT_HANDOFF.md` 为准。以下接口/命令只供恢复后使用。

代码仅在 harness/。本轮未启动 GPU、LLM 或远端 bwrap。当前合同为 `yjx-kernel-strict-v1-rc2`，canonical SHA-256 `18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`。`pending_lead_and_verifier` 表示待联合冻结，不阻止 pilot 集成，但不能宣称审核通过。

## Native Executor 入口

```python
from harness.evaluate import evaluate, evaluate_reference

# V0：原始 PyTorch 参考锚点，仅供基线，不提交给 custom 检查。
anchor = evaluate_reference(reference=reference_path, output=anchor_result_path,
                            device=gpu_index, seed=seed, metadata=metadata)
assert anchor["kind"] == "reference-anchor"
# 使用 anchor["reference_valid"] 判断锚点执行是否成功。
# 它的 valid/all_pass/eligible_for_success 恒为 False，不能进入 custom 成功率。

# V1+：每个 custom 候选均执行静态检查、隔离评测及独立新进程复测。
result = evaluate(reference=reference_path, candidate=candidate_path,
                  output=candidate_result_path, device=gpu_index, seed=seed,
                  metadata=metadata, review=optional_independent_review)
```

两者默认 `config="harness/contract.json"`（实际默认值按模块绝对路径定位）。metadata 字典必须含实际 `git_commit`（评测工作区 HEAD）、`model`、`model_parameters` 和 `condition`，不要包含 API key。候选完整 API 另外支持 `kind="candidate"`；对锚点只用独立入口，避免角色混淆。

CLI 候选：`python -B -m harness.evaluate --reference PATH --candidate PATH --output PATH --device 0 --seed 42 --config harness/contract.json --metadata PATH`。

CLI V0：同一命令移除 `--candidate`，增加 `--kind reference-anchor`。锚点退出 0 只代表 `reference_valid=true`，不是 custom 成功。

## 返回字段与失败状态

| 字段 | 含义 |
| --- | --- |
| `kind` | `candidate` 或 `reference-anchor` |
| `valid / correct / all_pass` | 候选通过全部程序检查才三者为 true；锚点 valid/all_pass 恒 false |
| `reference_valid` | eager 与 compile 参考证据完整并完成数值比较 |
| `eligible_for_success` | 候选通过程序检查；仍须 speedup >1 才是性能成功，不代表 Verifier 已签字 |
| `status` | `not_run`、`reference_incomplete`、`candidate_failed`、`passed` 或 `reference_anchor` |
| `speedup.eager / compile` | 主分数；未运行/参考缺失为 null，具有有效参考的候选失败为 1.0 |
| `latency_ms.eager / compile / candidate` | 成功时各自中位数；candidate 只取 candidate_1 独立复测 |
| `primary_measurement` | `candidate_1_independent_retest` |
| `search_feedback` | candidate_0 初测中位数，`used_for_primary_score=false` |
| `workers.<name>` | 原始 100 次 samples_ms、median、同步墙钟、预热数、首次 forward 墙钟、逐例结果、trace 审计、命令及 PID |
| `only_beats_eager` | eager>1 且 compile<=1 |
| `failure` | 类型、原因；相应 worker stdout/stderr 保留，不能吞异常 |
| `contract_sha256 / harness_sha256 / git_commit` | 固定合同、实际源码、工作区版本证据 |
| `isolation / workers.<name>.isolation` | bwrap 版本、完整命令、mount/env 清单；`isolation_observed` 为 worker 的只读/device/net/namespace 检查 |

不替 Atrex 旧 wrapper 填 `reference_runtime_stats["mean"]` 为本合同 median；那会混淆统计口径。若 Native Executor 需要微秒单位，从 `latency_ms` 乘 1000，并保留 `statistic=median` 和合同 ID。失败、缺失和锚点要分别传给 agent，不能统一变成一个伪造时延。

## 主分数方案与冻结

已按 Lead 意见移除 max-of-two：eager 一次、compile 一次、candidate_1 独立复测一次，各 10 次预热/100 次测量取中位数。candidate_0 是初测反馈，不能取两次中的最好或最坏。三者计时固定使用同一 plan[0][0] shape/seed；正确性复测另用独立随机输入。请 Verifier 确认 rc2 再记录冻结。

旧设置差异不是队友错误。初版 max 聚合是本项目冻结前设计问题；本轮尚无 GPU 数字需要重跑。若其他执行者已经用初版产生结果，应全部在 rc2 下重评；不同合同不得混算。

## bwrap 空根与宿主范围

复用来源：`/data/weiruiyang2024/starmind/baseline/execution.py::Executor.worker_command`，HEAD `e09fc766c2177445ae6190a4cda01f3c342b535a`，文件 SHA-256 `d5dbd183c92f54fed7d07b4f15afd76bd8760809c714d42eaccdb530a6ab7c1e`。只读检视，没有复制它的宽 task mount，也未写 starmind。

- 仅 Linux；`require_bwrap()` 缺失/版本命令失败就拒绝，实际 namespace/mount 失败也拒绝；没有纯 process fallback。
- 空 tmpfs 根，`--unshare-all` 禁网与隔离 PID 等 namespace，清空环境，drop ALL capabilities。根、proc、dev 目录只读重挂载。
- 只读 host 树：`/usr`、存在的 `/lib` `/lib64` `/lib32`、`/sys`、当前 `sys.prefix` / `sys.base_prefix`。过宽或包含本项目 output 的 prefix 拒绝。依赖若是 starmind 的 `.venv`，只挂 `.venv` 本身且只读，不挂 starmind 根。
- harness 仅 `.py` 和 contract 文件映射到 `/harness_src/harness/`。本 worker source/contract/request 三文件分别只读映射到 `/input/`，request 存在输出目录的兄弟 `.inputs` 目录，防止通过 `/work/request.json` 获得可写别名。
- 唯一可写普通文件树是该 worker output/cache，映射 `/work`。`/tmp` 指向 `/work/tmp`；`/dev/shm` 绑定该目录的 shm 子目录。host 其他 runs、参考答案、用户 home、密钥配置均不挂载。
- NVIDIA：`nvidia-smi -i INDEX` 核实 UUID 与 minor_number，只绑定该单卡 `/dev/nvidiaN` 及必需的共享 `nvidiactl` / `nvidia-uvm`（可选 uvm-tools）；`CUDA_VISIBLE_DEVICES=GPU-UUID`。不提供 MIG 猜测映射。
- environment 为代码固定白名单；API key、PYTHONPATH、HTTP_PROXY、SSH agent fd 不继承；stdin=DEVNULL，close_fds=True。完整 launch.json 在 `<worker>.inputs/`，候选看不到。
- 候选和参考各有独立 bwrap/解释器/cache；宿主控制器不加载候选。候选中的 PID 可能每次相同（新 PID namespace），因此同时保存并比较宿主 `launcher_pid`，不能用 namespace PID 相等误判复用进程。

进入 GPU 前 Lead 实机要检查：bwrap/user namespace 权限、Python/CUDA 动态库和编译工具在只读依赖范围内可用、可信输入写打开被拒绝、network 只有 lo、仅目标 GPU 节点、其他 runs 和 starmind 根未暴露。worker 会保存 mountinfo 与 namespace ID。若依赖缺失，应记录具体库路径再精确加 allowlist，不能用 `--ro-bind / /` 或挂整个项目来绕过。

原生 Executor 的单卡锁、共享 GPU 占用监控、干扰测量作废机制仍由 Lead 保留；本模块只保存选定卡的测前快照。bwrap 不是 GPU 驱动/内核漏洞的完整防护，科学防作弊也仍需独立代码复核。

## 账本与后续扩题

`from harness.cost import Ledger, Price`；`Ledger.call(invoke=..., usage=..., condition=..., task=..., price=..., max_input_tokens=..., max_output_tokens=...)` 在调用前预留。共享 `logs/cost.sqlite3` 和同目录 `cost.csv`；先核实历史 spend 和价格。模型未知时没有默认单价。当前只支持两档线性 token 费率；缓存/阶梯/工具收费须补有来源的完整结算适配后才能付费，不能冒充已支持。

P47/48/49 是 pilot 起点。正式阶段 L1 其他家族及 L2 仍是待完成项；需要任务清单、原题 hash、init/weight/输入约束证据后扩规则并修订合同。本次不凭算子名字猜题面/合法 shape。

## 本地验证

`python -B -m harness.tests.run_suite` 和 `python -B -m harness.tests.run_suite --cpu-tensors` 输出到 `harness/test_results/`。第一套验证真实本地多进程账本并发与算术/静态/命令边界；bwrap 命令使用标明为 fixture 的路径，不是假装已运行 bwrap。第二套只操作真实 CPU torch 张量。GPU 和 API 成本数字仍为空。
