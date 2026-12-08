# 远端实验结果核查

核查时间：2026-11-09 19:25，Australia/Perth。服务器：SSH 别名 `MyProject`，工作区 `/data/weiruiyang2024/yjx_kernel`。本次只读取远端已有实验与回执，在服务器 CPU 上重算保存张量；没有启动新的 GPU 实验或模型调用。

## 结论

实验确有远端工件支持，但原 `EXPERIMENT_REPORT.md` 的部分数字和结论不成立，或没有足够证据支持。已修订本地报告，并将原稿原样保存在 `docs/EXPERIMENT_REPORT_20261108_原稿.md`，其 SHA-256 为 `ec4a02a108010b0b8c99dea6fc1085afea4576b2b5f29451c9b382263350d593`。

| 待核实内容 | 远端核查结果 |
| --- | --- |
| “56 项正式完成” | 远端 63 行旧账本中有 56 行 `completed`，但其中 6 行属于 pilot；正式矩阵实际完成 50 项。部分 pilot 的 `completed` 没有选中候选，不能一概称为成功 GPU 结果。 |
| 当前进度 | 57 个正式矩阵任务目录中，50 个 `completed`，7 个中断或用量未结清。旧 CSV 只收录了其中 3 个未结清任务；另 4 个 P24 任务在 CSV 生成后终止。原计划为 72 个单元，当前不能称矩阵完成。 |
| 正确性 | 本次重新读取 50 个完成任务的保存张量，按各自合同在 CPU 上完成 2,000 组比较，全部通过；并对案例输出进行了 2,750 次文件哈希核对。每任务 40 组比较包括候选、compile 和计时后输出，并非全部是候选与参考值的比较。 |
| 时间与速度比 | 旧 CSV 的 63 条记录都与对应远端 `result.json` 哈希及状态一致；其中 54 条有选中候选，选中候选源码、harness 记录、18/18 和相应 100 次计时样本的主中位数及速度比均匹配。正式 50 条均有选中候选。 |
| 与 `torch.compile` 的比较 | 50 个正式完成候选中，40 个在各自记录的合同下比对应 compile 基线快，10 个慢；后者均为 P25。因此不能写成全部或全面超越 compile。 |
| P49 与迁移 | 7 个已完成 P49 候选的 eager 速度比几何均值为 1.1886×，其中包含 C0；该观察不能证明经验迁移导致加速。P49 在开发期间有暴露，不能称绝对未见。 |
| 经验对照 | 12 组已完成训练 C2/C3 配对的注入文本完全相同，其中 9 组均为空，3 组注入相同非空文本；非空配对的实际注入事件也与对应收据一致。这些配对不能识别相关检索相对于随机检索的效果。 |
| 失败经验 | 6 个当前经验库均处于冻结状态，快照内容哈希与状态记录一致；每库各有 2 张成功卡、0 张失败卡。没有证据据此判断失败卡缺失的具体原因，或证明失败经验带来收益。 |
| 用量与美元 | 从当前 57 个正式矩阵任务的预算账本读取到 322 次已结算调用、5,650,899 个已知 tokens，另有 7 次未知用量回执。其中 50 个完成任务为 5,264,489 tokens，7 个未完成任务的已知部分为 386,410 tokens；pilot 未计入。历史 `usage-summary.json` 的 5,404,272 tokens / 309 次是较早快照。美元金额为 `null`，既不能写成 $0.00，也不能据此验证 $26 美元上限。 |
| 评测提速 | P47 预检 v5 和 GPU-v2 的四个 worker 记录耗时之和分别为 765.9878 秒和 37.7297 秒；均记录 18/18 通过。两次生成输入的合同不同；这不是 kernel 本身的加速倍数，也不是完整端到端耗时。 |

## 正式训练组的分层统计

以下从 50 条正式完成记录中仅选训练组及其合格候选，速度比为记录值的几何均值。C0 的四个基线由三个顺序共享，不是三个独立基线重复。未做统计显著性检验。

| 条件 | 已完成训练任务 | 已知 tokens | 相对 eager 几何均值 | 相对 compile 几何均值 |
| --- | ---: | ---: | ---: | ---: |
| C0 | 4 | 410,418 | 0.6978× | 3.2958× |
| C1 | 12 | 1,253,363 | 0.7050× | 3.2428× |
| C2 | 12 | 1,248,740 | 0.7020× | 3.2186× |
| C3 | 12 | 1,246,472 | 0.6963× | 3.1890× |

## 证据与可复核入口

- 本地与远端以下 9 个工件逐项 SHA-256 一致：`results/experiments.csv`、`results/matrix-summary.json`、`results/task-usage.csv`、`results/usage-summary.json`、`results/memory-coverage-audit.json`、`reviews/matrix-artifact-audit.json`、`reviews/matrix-saved-output-recheck.json`、`runs/preflight-sum-20261108-a1/harness-result-v5.json` 和 `runs/preflight-sum-20261108-a1/harness-result-gpu-v2.json`。`experiments.csv` 的 SHA-256 为 `a9b9b0179ee00182df268e97918b22e33096c1e6902fbd4612f3ccb12a721f78`。
- 本次逐条记录、当前任务状态、预算回执统计、快照与配对收据检查保存在 `results/remote-verification-20261109.json`，采集脚本为 `scripts/verify_remote_records_20261109.py`。
- 本次数值复算逐任务结果保存在 `results/remote-tensor-recheck-20261109.json`，采集脚本为 `scripts/recheck_remote_tensors_20261109.py`。旧 `reviews/matrix-saved-output-recheck.json` 的 1,960 组比较覆盖当时 49 个任务；此次覆盖 50 个任务。
- 成果副本另存于服务器 `/data/weiruiyang2024/yjx_kernel/results/verification_20261109_1925/`，内含说明、修订报告、原稿、JSON、概览页面、脚本与 `SHA256SUMS`。该目录是新的独立目录，未覆盖服务器原实验工件。
- 本次脚本通过 SSH 标准输入运行，并将 JSON 写回本地；远端没有写入或覆盖原始实验文件。示例命令，在项目本地根目录运行：

```powershell
Get-Content -Raw -Encoding UTF8 .\scripts\verify_remote_records_20261109.py |
  ssh -o BatchMode=yes MyProject 'python3 -B -' |
  Set-Content -Encoding UTF8 .\results\remote-verification-20261109.json

Get-Content -Raw -Encoding UTF8 .\scripts\recheck_remote_tensors_20261109.py |
  ssh -o BatchMode=yes MyProject '/data/weiruiyang2024/starmind/.venv/bin/python -B -' |
  Set-Content -Encoding UTF8 .\results\remote-tensor-recheck-20261109.json
```

## 范围与限制

此次核查验证的是保存记录、样本中位数、部分源码与输出的哈希，以及保存张量在合同下的数值一致性；它不是新的 GPU 重跑，也不能证明所有输入上都正确、测量可以泛化、所有潜在回退均被发现、或实验具有因果显著性。7 个未结清任务不能按零成本或完成任务处理；本次没有重试这些任务。旧的独立审查与 GPU 复现状态不因本次机械复核自动改变。
