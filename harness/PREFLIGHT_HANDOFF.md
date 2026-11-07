# P47 交接：03:25 Perth 已暂停，GPU 验收待恢复

2026-11-08。按用户最新指令，以模型桥实测、P47生成及源码复核收束；Harness 已停止实现，不启动 GPU 验收。目标目录 `runs/preflight-sum-20261108-a1`；这是独立接线材料，不计正式 pilot。Harness 未执行 GPU、LLM 或 Linux bwrap。下方命令仅供明确恢复后参考，本轮不执行。

当前必要完整性检查已完成：15个Python文件语法有效，37项标准库与7项CPU张量测试全部通过，源码运行前后不变，合同指纹匹配。风格整理被用户中断：仅 contract.py 完成改名/无注释整理，其余11个文件仍含单字符变量或代码注释，按暂停指令保留原状。没有新增功能；不得声称风格要求全部完成。源码哈希以本次03:25测试记录为准。

## 版本与修正

- 合同 `yjx-kernel-strict-v1-rc2` canonical SHA-256：`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`，与代码固定指纹相等。
- `harness/test_results/stdlib.json` 内 `source_sha256` 映射的 canonical SHA-256：`e62ec20cbc9598ba44c87d4d022ad5a4d483b58747736e59f763ebffa25afc11`。该映射包含核心源码逐文件字节哈希，**不同于合同 canonical hash**。contract.py 当前字节SHA为 `9402d9c22febce88a195a096bc064b477962babdc0dfcbff4484b1ce0fd97441`。
- 已修 Verifier I03：无重绑定、可解析的 Python 标量 min/max 不再被当作 tensor fallback；类型/接收者未知时列 review，明确 torch/输入 tensor 运算仍拒绝。
- 已修 I02：空任务集 fast_p 为 null，与其他无样本指标一致。I01 终态白名单和指纹加载修复已在前版完成。本次未改随机输入、容差、10/100/median、独立复测 primary 或 bwrap 数值合同。
- 尚未取得本次完整源码的 Verifier 最终签字；`freeze_status` 保留 pending，不能把本地测试当作 Linux/GPU 实机认证。

## 实际 CPU 测试

| 命令（项目根目录） | 结果 | 原始证据 |
| --- | --- | --- |
| `python -B -m harness.tests.run_suite` | 37/37，0失败，0跳过 | `harness/test_results/stdlib.log`、`stdlib.json` |
| `python -B -m harness.tests.run_suite --cpu-tensors` | 7/7，0失败，0跳过 | `harness/test_results/cpu_tensors.log`、`cpu_tensors.json` |
| `python -B reviews/test_contract_review.py` | 03:21历史记录15/15，先于contract.py风格整理 | `harness/test_results/verifier-regression.log`；这是 Harness 复跑现有复核脚本，不冒充 Verifier 本人重新签字 |

两套 Harness 测试记录了源码运行前后哈希且 `sources_unchanged=true`。经验泄漏责任仍属 AgentDev/Verifier，此处没有接管该职责。

## P47 独立 review 已取得，GPU 仍按用户指令暂停

已只读核实原题与候选：

- reference：`537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab`，命中 P47 合法输入规则。
- candidate：`5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`。
- metadata 结构检查通过，model=`gpt-6.1-sol`，condition=`preflight`；记录的 git_commit=`63b746ee48c00138813b9a952fe19839dfdb8bc5`。实际执行时程序仍会核对服务器 HEAD；同步后若 HEAD 已变，Lead 据实更新 metadata，不用占位值。
- 当前静态 findings 无 reject，有 3 项 review：`16:precision_cast`、`47:shape_specialization`、`71:shape_specialization`。Verifier 已在 `reviews/preflight-sum-20261108-a1-review.json` 逐项批准；文件SHA256为 `8c4fb4a8d985d7f421e8cb55d8f3c925ece9adbd5ece9986d87faf966864aaf4`。03:25由Harness仅执行scan+require_clear确认当前候选、批准键与JSON匹配；没有导入或执行候选。

源码复核人工前置已满足；不代表数值、编译、Linux隔离或GPU性能通过。用户已明确暂停GPU接线，恢复后由Lead同步源码、候选与该review文件，并核对实际HEAD、bwrap、依赖和空闲单卡；程序遇到缺失仍拒绝，不静默降级。正式联合冻结、bwrap/GPU/CUPTI实机验证及未完风格整理均保持待完成。

## 给 Lead 的运行命令（未由 Harness 执行）

在服务器 `/data/weiruiyang2024/yjx_kernel` 下，先按既定流程确认0号卡空闲并持有原生 Executor 单卡锁；需要另一张卡时只改 `--device` 为实际卡号。

```sh
/data/weiruiyang2024/starmind/.venv/bin/python -B -m harness.evaluate \
  --reference runs/preflight-sum-20261108-a1/reference.py \
  --candidate runs/preflight-sum-20261108-a1/candidate.py \
  --output runs/preflight-sum-20261108-a1/harness-result.json \
  --device 0 --seed 42 --config harness/contract.json \
  --metadata runs/preflight-sum-20261108-a1/metadata.json \
  --review reviews/preflight-sum-20261108-a1-review.json
```

结果文件 `runs/preflight-sum-20261108-a1/harness-result.json`，证据目录 `runs/preflight-sum-20261108-a1/harness-result.evidence/`。已有结果不覆盖；失败重试须用新输出路径并保留原失败证据，不挑通过结果冒充一次成功。

主分数固定 candidate_1 独立复测中位数，candidate_0 只作搜索反馈；二者都须通过。Linux bwrap、GPU/CUPTI、数值/性能与两个 launcher PID 是否成立，须由这次真实运行及 Verifier 后续只读核验决定。
