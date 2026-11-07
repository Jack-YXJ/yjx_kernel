# 实验台账

当前尚未启动本轮实验；不得把旧 Swish 或队友结果记作本轮 pilot。

工程接线实机记录已开始，仍不计正式pilot或C0–C3对照。

| 实验 | 假设 | 设置 | 命令 | 结果路径 | 结论 | 独立复核 |
| --- | --- | --- | --- | --- | --- | --- |
| pilot（待启动） | 现有平台能在预算内完成两题独立优化 | C0 × 2 任务；模型与任务待环境核实 | 未运行 | 无 | 未运行 | 未复核 |
| P47 preflight v1 | 已生成候选可经严格harness进入评测 | 原题8GiB；GPU0；合同18f4995c | runs/jobs/preflight-sum-a1-v1/job.json完整command | runs/preflight-sum-20261108-a1/harness-result-v1.json | 设施失败：minor_number不是当前驱动支持的query字段；worker未启动，不计候选失败 | Verifier已独立确认 |
| P47 preflight v2 | 以XML设备映射修复同一执行链 | 相同候选/输入/计时合同，新源码commit1f3d71a | runs/jobs/preflight-sum-a1-v2/job.json完整command | runs/preflight-sum-20261108-a1/harness-result-v2.json | 已启动，待结果及复核 | 待复核 |
