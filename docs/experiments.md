# 实验台账

pilot和正式矩阵已实际运行。当前终态以results/experiments.csv、各任务result.json及STATUS最新检查点为准；下表旧“待启动/进行中”行是历史记录，不作为最新状态。

工程接线样本、原生pilot、direct pilot与正式三轮条件分层，不相互重标。

| 实验 | 假设 | 设置 | 命令 | 结果路径 | 结论 | 独立复核 |
| --- | --- | --- | --- | --- | --- | --- |
| matrix-v1首批两任务 | 正式3轮无经验与首题空库C1 | P25 adapted；C0 GPU3、Order_A/C1 GPU0；后续队列仍运行 | integration.run_matrix，见scripts/matrix-four-gpu-v1.json | results/experiments.csv | 两候选18/18，eager比分别0.495407/0.515630；均更慢。首题C1无经验，不归因迁移 | 主控证据汇总，独立复核待完成 |
| C0两题pilot02 | 原生Atrex在1episode/512k预算内完成优化 | P47 GPU0/P48 GPU1；同模型high；v2 final合同 | scripts/run_remote_with_bridge.py --job scripts/pilot-two-gpu.json，模型及CLI参数见manifest | results/experiments.csv；远端runs/integration/09dee66a2f950292dc2b1e00和91b5ec9c033820d56a57f523 | 两题失败，528567/532039 tokens超边界；仅参考GPU数据与静态拒收；无候选成功；已保留不可合入正式预算层 | 待批次复核 |
| C0两题pilot03 | 反馈闭环及预算预留修正后能进入真实候选GPU验收 | 相同模型、1episode、GPU0/1；新run IDs，不覆盖pilot02 | scripts/run_remote_with_bridge.py --job scripts/pilot-two-gpu-repair.json | runs/jobs/atrex-c0-p47-e1-pilot03及p48对应目录 | 06:32启动，进行中，不计完成 | 未完成 |
| P47 GPU输入v2验收 | GPU直接生成且完整输入比较可消除CPU往返瓶颈 | 原形状、GPU2、新v2合同、5随机+4边界×2新进程、10预热/100计时 | python -B -m harness.evaluate，完整参数见结果command | runs/preflight-sum-20261108-a1/harness-result-gpu-v2.json | valid=true，18/18；四worker合计37.7297s，旧v5为765.9878s；candidate10.6732ms/eager10.7668ms/compile64.3620ms；不同随机生成合同，不属于正式C0 | 主控核对原始JSON；待批次独立复核 |
| pilot（待启动） | 现有平台能在预算内完成两题独立优化 | C0 × 2 任务；模型与任务待环境核实 | 未运行 | 无 | 未运行 | 未复核 |
| P47 preflight v1 | 已生成候选可经严格harness进入评测 | 原题8GiB；GPU0；合同18f4995c | runs/jobs/preflight-sum-a1-v1/job.json完整command | runs/preflight-sum-20261108-a1/harness-result-v1.json | 设施失败：minor_number不是当前驱动支持的query字段；worker未启动，不计候选失败 | Verifier已独立确认 |
| P47 preflight v2 | 以XML设备映射修复同一执行链 | 相同候选/输入/计时合同，新源码commit1f3d71a | runs/jobs/preflight-sum-a1-v2/job.json完整command | runs/preflight-sum-20261108-a1/harness-result-v2.json | 已启动，待结果及复核 | 待复核 |
