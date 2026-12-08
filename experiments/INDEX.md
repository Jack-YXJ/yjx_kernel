# 实验与证据索引

> 核对：2026-10-27。当前新基线尚未有已核验的端到端运行记录。本轮没有启动任何模型或 GPU 实验。

## 1. 新基线记录

目前为空，**不预填示例成功记录**。有真实运行后再复制 [_TEMPLATE](_TEMPLATE/README.md) 并填写来源、实际参数和证据。

## 2. 历史 a2：流程完成不等于三题全部最终核验

批次：`/data/weiruiyang2024/starmind/runs/continual20_route_20261020_a2/`。

- `state.json`：stopped，reason=prefix_checkpoint；3 finished、17 pending。
- `run-scope.json`：comparison=false；P25/P26 复用 a1，只有 P19 列入本次 coding_tasks_to_start。
- 旧 plan：每题 2,000,000 coding tokens、2 episode、1800 秒；不能当当前新配置。
- 下面来自本轮直接读取的 `baseline.csv`，不是重跑。

| 题 | 任务状态 | 有正确正式候选 | 最终候选 / 部署核验 | CSV 中可引用的性能 |
| --- | --- | --- | --- | --- |
| L1_P25 / Swish | finished | True | verified_candidate=False，deployment=unverified | anchor=39.1ms；candidate_ms、speedup 为空 |
| L1_P26 / GELU | finished | True | verified_candidate=False，deployment=unverified | anchor=15.5ms；candidate_ms、speedup 为空 |
| L1_P19 / ReLU | finished | True | verified_candidate=True，deployment=accepted_candidate | 15.5→15.3ms，speedup≈1.0131 |

旧文引用 Swish 2.52×、GELU 约 1.01× 等观察，需要回到各自原始测量记录说明身份与口径；不能用它们补填本 CSV 空值，或把三题统称已核验的新基线。P19 的证据也只支持对应旧条件下的候选，不证明跨任务收益。

## 3. 历史预算

a2 的实际 study_ledger 指向 a1/budget，读取时 accounted=5,609,096、remaining=4,390,904；a2 自身 budget 文件是另一组数字。详见 [预算说明](../docs/02-负载监测与预算.md)。不要把历史余额作为新实验授权。

## 4. 其他历史目录

`continual20_route_20261014_a1`、`fivefield_chain_20261013` 和 v1–v8 的 baseline/continual 目录仍存在，但本轮没有逐个审计其有效比较条件。目录名含 baseline 不等于有可用对照；也不继续沿用旧文“所有 baseline 从未运行”的绝对说法。

原始记录不改写；与新基线分开。旧索引完整保存在 `../backups/docs-before-20261027-flowus-sync/experiments/INDEX.md`。
