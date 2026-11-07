# P47 v1 独立结果复核：设施失败，候选未运行

2026-11-08 03:40:53 Perth 通过只读 SSH 收取 state、result、stdout/stderr 和 evaluation metadata，并独立复现设备查询错误。原始响应与逐文件 SHA256 保存在 `reviews/preflight-v1-remote-evidence.json`；采集程序为 `reviews/read_preflight_v1.py`。未启动 GPU 计算、LLM 或新实验，未修改远端文件。

**裁决：infrastructure_not_run，不是 candidate_failed。不能计入候选失败率、不能填 speedup=1，也不能据此评价正确性或性能。合同 CPU 15/15 的工程运行许可继续有效；正式冻结仍未完成。**

## 已独立确认

- wrapper PID 2778476，child PID 2778477；03:38:44.526633 启动，03:38:45.527107 结束，约 1.001 秒，退出码 1，job state=failed。
- result `status=not_run`、`workers={}`、`reference_valid=false`、`isolation.executed=false`、eager/compile speedup 均 null。尚未启动第一个 eager worker，更未进入候选执行。
- 评测 HEAD=`ae1f99cdc81618bcf1b40af606f9ad0ec71a722b`；metadata 保留 generation HEAD=`63b746ee48c00138813b9a952fe19839dfdb8bc5`，工程 preflight 用途明确。
- 候选 SHA256=`5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`；合同 canonical SHA256=`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`；结果记录的全部 8 个 harness Python 哈希均与本次本地核对相同。
- bwrap 版本查询为 0.6.1，但未实际进入隔离 worker，不能视为隔离通过，也不能归因于 bwrap/loader 失败。

## 具体阻塞及修正依据

`harness/evaluate.py` 在设备身份查询使用 `--query-gpu=...,minor_number,...`。该服务器命令退出码 2，stdout 原文：`Field "minor_number" is not a valid field to query.`，stderr 为空。这解释了 job stderr 空但 result 失败的现象。

独立只读复测：去掉该字段后 query 成功，GPU0 是 NVIDIA A30，UUID=`GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837`；`nvidia-smi -i 0 -q -x` 同时成功，XML 返回相同 UUID、minor_number=0。故可以以 XML 读取 minor 并交叉验证 UUID，不猜测 index 等于 minor，也不扩大 GPU 暴露范围。

给 Lead/Harness 的修正要求：解析 XML 时只接受一个目标 GPU，UUID 与 query 完全一致，minor 是非负整数且 `/dev/nvidia<minor>` 为真实字符设备；查询失败、缺字段、UUID 不一致应明确报设施错误并保留 stdout/stderr。保持现有 canonical 合同、输入、容差、10/100/median、独立复测与隔离要求不变。新源码与评测 HEAD 必须另行记录，v1 文件不可覆盖。

Lead 随后已通知采用上述 XML 验证设备映射修复并准备新 job/output v2。该通知与独立诊断一致；本报告尚不认证修复实现或 v2 执行结果。

## 本次动态检查覆盖

| 验收项 | v1 状态 |
| --- | --- |
| 5 随机 + 4 边界、两轮候选共18例 | NOT_RUN |
| eager + compile 基线 | NOT_RUN |
| 各10次预热、100样本中位数 | NOT_RUN |
| candidate_1 独立新进程复测 | NOT_RUN |
| bwrap 实际隔离、mount/env/network/GPU边界 | NOT_RUN；仅版本查询成功 |
| 原始 GPU trace、fallback/stream 核查 | NOT_RUN |

这些是此次设施故障造成的缺失证据，不是阻止 v2 运行的前置条件。v2 按 `contract-resumed-review.md` 的完整清单验收；若修复后出现新的 bwrap/loader 问题，继续明确区分设施故障与候选错误。
