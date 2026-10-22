# 实验索引

每次实验一行。详细记录在 `experiments/<日期>-<名字>/README.md`。

| 日期 | 实验名 | 题数 | 模式 | 预算 | 状态 | 结论 | 记录 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-10-22 | （示例）smoke-001 | 1 | continual | 2M | — | — | [模板](_TEMPLATE/README.md) |

---

## 历史批次（来自 `starmind/runs/`，非本目录发起）

这些是 `starmind` 仓库里已有的批次，仅作参考，**没有**本目录的记录。

| 批次 | 状态 | 完成/总数 | 已计 tokens | 说明 |
| --- | --- | --- | --- | --- |
| `continual20_route_20261020_a2` | stopped | 3/20 | 5,609,096 | **最新**，前三题闭环，`prefix_checkpoint` |
| `continual20_route_20261014_a1` | stopped | 2/20 | 3,662,666 | a2 的前身 |
| `fivefield_chain_20261013` | stopped | 1/2 | 1,928,284 | 五字段接口验证 |
| `continual20_20261009_v8_continual` | stopped | 2/20 | 52,333 | 旧版本 |
| `continual20_20261009_v8_baseline` | prepared | 3/20 | 0 | 未启动 |
| `continual20_20261009_v1..v7` | stopped | 0–3/20 | 0–928,773 | 集成调试期，多次重跑 |

完整列表：`cd /data/weiruiyang2024/starmind && ./experiment list`
