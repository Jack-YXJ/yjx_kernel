# 持续session接线独立复核通过：允许Lead启动v5完整工程验收

2026-11-08 05:00 Perth。**当前worker/evaluate接线可用于v5完整GPU工程验收。** 源码审查与10项独立CPU接线检查通过；不代表完整GPU已通过、v4根因已确定、候选变快或正式冻结。Verifier没有启动GPU、LLM、候选、profiler或bwrap，未跨范围改源。

受审版本：

- worker.py：`099e15d365042cdb9559a239a99dc912dcf4f1ae8f876ac45f4c03eb7caeaefd`
- evaluate.py：`04b0d5dda3ca8a8edd8f21188eab276ce2065cff0afcdab8400cab67224c8798`
- trace.py：`42f04da2b6c16a0f3e0e0c481ba0c895abbc96fa534581b103226449427888f9`
- contract.json字节hash仍为 `d3160f91d26a5f1fbe40ad5cbf47623fda23c5d0911fb3fbef2cde9fcd4ef73f`；canonical仍为 `18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`。

## 源码与范围核对

candidate正确性循环外建立一个profiler上下文；每case在生成/复制输入并同步后才进入 `yjx_case_<case_id>` marker。marker内仅候选forward、dispatch guard和同步；输入未修改、输出shape/dtype/finite、CPU保存等检查均在marker之外。它们虽然被持续session采集，但不应归为候选计算。

退出capture上下文后才export完整 `full.trace.json`，逐case由已审helper切片并写入full_trace_sha256；随后释放正确性输入、重建固定计时输入，再调用原timing函数。**profiler在10次预热和100次计时前关闭。** 计时仍保留同步及L2 flush，post_timing检查保留。

CPU generator、uniform输入、派生seed、原shape、float32容差、NaN/Inf、输入完整性、same-allocation连续case保护、每轮5+4与两候选进程不变。eager/compile仍各覆盖两轮18case，candidate_0/1各9case；计时输入仍统一r0_case0；主分数仍只取candidate_1，不取两次最优。

controller对成功退出worker逐项检查full raw hash、slice文件hash和case身份，然后**从raw独立调用case_trace重建**，比较整个slice JSON内容，再执行trace_audit并核对kernel_count、streams、kernel_names。单纯伪造slice自己的hash不能绕过原始trace绑定。

## 独立CPU检查

实际命令：`C:/Users/LanTF/miniconda3/python.exe -B reviews/test_persistent_wiring_review.py`；项目根目录；10项通过、0失败/0错误、退出0；源码前后hash一致。日志 `persistent-wiring-cpu.log`，结构化结果 `persistent-wiring-cpu.json`。

测试只使用先前已保存的小型真实raw作为解析输入。进程、时延、tensor接口使用明确的CPU单元夹具隔离，未执行系统命令或模型；临时假数据均在reviews临时目录并已清理，未产生实验run或GPU成绩。

| 检查 | 实际结果 |
| --- | --- |
| raw/slice/摘要一致的结构证据 | 接受 |
| 修改slice，即使同步更新其文件hash | 拒绝：不等于独立重建内容 |
| case0 slice替换case1 | 拒绝 |
| 伪造kernel_count | 拒绝：审计摘要不一致 |
| 改变full raw而不匹配其hash | 拒绝 |
| raw删除case1 kernel，但保留旧slice和其他case | TraceCaptureError；不会借其他case |
| 源hash匹配的结构化采集失败 | 按TraceCaptureError传播 |
| 错误源hash的failure.json | 不予重分类 |
| runtime_audit_incomplete聚合 | measured=0、missing=1，GM/fast_p不定义 |
| evaluate在参考有效后遇采集异常 | status=runtime_audit_incomplete，valid/eligible=false，eager/compile speedup均null |

实现方另有55项标准库通过记录，本轮已读取其hash信息，但不冒称Verifier重新跑了那55项。本轮独立证据是上述10项接线测试以及此前已通过的helper真实/负例复核。

## 失败分类的准确含义

worker仅在TraceCaptureError时写入source绑定的failure.json并重抛；controller非0退出时核对该类型与source hash，再传播TraceCaptureError。evaluate明确覆盖先前临时candidate_failed/1.0为runtime_audit_incomplete/null，aggregate按未收齐证据处理。已证明的fallback/多stream等普通EvidenceError仍保留原失败路径，没有被一概改成incomplete。

需区分两条路径：成功返回时controller真正独立重建raw；非0退出时是根据结构化错误和源身份传播“不完整”状态，并未自行证明错误的底层根因。这个区分不阻止v5，但后续报告不能把状态传播称为采集设施根因已独立确认。其他非TraceCaptureError采集异常也不在本次已验证的分类保证内，若实机出现需按日志具体归因。

## v5后续验收

Lead核对同步后的实际版本/HEAD及已有任务终态后，可用新job/output启动v5，不需要额外等待一个先行GPU成功结论。不要覆盖v4，原candidate_failed与历史复核分类继续保留。

v5必须产出两轮各5随机+4边界、两参考与两个候选的原始100样本、固定candidate_1主分数、独立宿主launcher PID、raw全文/hash及每case对应slice/correlation、实际隔离和只读探测。持续采集增加了正确性阶段的观察范围，因此记录这些worker/helper hash和capture_protocol，不能只写“canonical合同未变”而遗漏观测实现变化。

目前小型restart/persistent对照没有严格复现v4窄范围和原shape，v4根因仍不作断言。v5完整case、性能与runtime审计实机结果收到后再独立认证；CPU测试及小例不会替代这一步。
