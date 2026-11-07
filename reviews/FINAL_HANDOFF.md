# Verifier最终交接：v5有限核对完成，本轮停止

按用户最新要求，仅对已经结束的P47 v5做最后一次只读/CPU核对。没有新GPU、模型或profiler运行，没有新增门槛、新调查或正式pilot。本轮工作在保存本交接后停止。

**最终结论：v5作为工程接线样本通过独立复核；它不是正式pilot、C0–C3对照或经验迁移结果，未声明正式冻结。**

## 原始结果与本次复算

v5于2026-11-08 05:20:54.421158 Perth完成，exit0，wall=769.1325489400188秒。候选18/18正确，两轮各5随机+4边界；两个候选宿主launcher PID为2841554、2843073。

| 实现 | 100样本中位数/ms |
| --- | ---: |
| eager | 10.692095756530762 |
| torch.compile | 64.37171173095703 |
| candidate_1，固定独立复测主分数 | 10.666543960571289 |
| candidate_0，仅初测反馈 | 10.664463996887207 |

四个worker均保留10次预热与100样本，本次重新从原JSON样本计算median和比值：eager/candidate_1=`1.0023955084284024×`，compile/candidate_1=`6.034917398635026×`。没有事后选择更快的candidate_0。

**对eager约0.24%的优势近乎持平；单个工程样本不证明稳健收益。** compile数值仅适用于当前Inductor、mode=default、fullgraph=True及本次测量流程，**不代表最佳编译器性能上限**。不得将6.03×转述为对所有PyTorch实现或最佳编译器的普遍提升。

## 本次有限完整性核对

- 重新只读取得已结束v5的state/result及已有证据；与上次独立采集相比，所有既有文件字节hash和输出artifact hash未变。
- 58份已有输出字节身份一致，因此此前CPU数值比较结论保持适用；本次没有重复生成输入或运行候选。
- 重新确认两个candidate各9case、各9份audit，合计18case/18audit；两份full raw、逐case slice文件hash、label、correlation和kernel映射一致，跨case关联不交叉，范围顺序正常。
- 两新进程、正确性计数、四组100样本median、固定主轮和速度比均与原JSON一致。

未改变任何运行设置、输入、seed或原始v1–v5结果。旧失败和调查记录保留，最新状态以本交接为准。

## 可交接证据

- 最后有限核对：`v5-closure-review.json`；本次只读收取：`v5-closure-evidence.json`。
- 完整v5复核：`v5-final-review.md/.json`；原完整证据：`v5-final-evidence.json`；此前CPU输出比较：`v5-cpu-artifacts.json`。
- 服务器原结果：`runs/preflight-sum-20261108-a1/harness-result-v5.json`；job状态：`runs/jobs/preflight-sum-a1-v5/state.json`。
- eval commit：`e46a6a37acb94b4a5611f8c1e3b0bc0323a9a340`。
- candidate SHA256：`5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`。
- canonical合同：`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`。

团队调整后的正式pilot尚未由本Verifier执行或认证；已记录的同模型/high/512k、显式e1是后续实验设置，不应回填为本工程样本的科研成果。**本轮已收尾停止，不继续监控、诊断或启动后续任务。**
