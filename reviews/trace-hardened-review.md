# T01–T03独立复验通过：可推进完整worker工程接线

**结论：当前harness.trace已通过本轮要求的独立复核，关闭T01–T03，可由Lead/Harness推进完整worker持续采集接线及真实GPU验收。** 每case真实kernel/stream/fallback审计不取消；本结论不是完整worker已经通过、候选正确性/速度比认证或正式冻结。

受测helper SHA256：`42f04da2b6c16a0f3e0e0c481ba0c895abbc96fa534581b103226449427888f9`。

实际命令：`C:/Users/LanTF/miniconda3/python.exe -B reviews/review_trace_hardened.py`，项目根目录执行，退出0。证据：`trace-hardened-review.json`、`trace-hardened-cpu.log`；源码导入前至结束hash一致。Verifier没有运行GPU、LLM或profiler，没有改其他角色源码，只写reviews。

## 三组检查分别通过

1. **既有11项CPU测试全部通过**，0失败/0错误。CPU/GPU同名annotation按category区分，真实重复CPU范围继续拒绝；fallback与多stream测试验证了具体错误，未因前置字段缺失而假通过。
2. **六个已存在真实case离线重解析通过**：restart三例、persistent三例，均为2个_reduce_rows、stream7，实际launch/kernel correlation与前一轮独立原始事件检查完全一致。每份raw bytes SHA256保持不变。
3. **七项独立CPU负例按预期具体错误拒绝**，见下表。这些是合成夹具或已有trace内存副本的故障注入，不是新GPU观测，原证据没有修改。

| 独立负例 | 当前实际拒绝原因 |
| --- | --- |
| 原T02 runtime启动有两次但活动只覆盖一次 | Some CUDA launches lack correlated GPU activity |
| 原T03借前case的旧kernel | Correlated kernel lies outside the synchronized case range |
| 删除真实persistent case1活动、保留case0/2 | CUDA launches exist but correlated GPU activities are absent |
| 把真实case1启动事件移至其他CPU线程 | Case has no attributable CUDA kernel launch evidence |
| 复制真实CPU case范围 | Expected one unique trusted case range |
| 相同correlation新增在case范围外的launch | Launch correlation is reused outside the trusted case scope |
| case1活动混入不同GPU context | Case contains multiple GPU device/context identities |

删除case1活动的负例中，case0和case2依然分别通过各自2个kernel审计，因此确实没有用其他case补足case1缺失。

## 修复范围

源码已限制唯一CPU user_annotation且要求pid/tid；只取该CPU线程范围内launch；所有runtime/driver correlation必须被GPU活动覆盖；同correlation在范围外launch时拒绝；相关GPU活动必须处于已同步的case区间，device/context证据存在且唯一。之后原trace_audit继续检查真实kernel、单stream与禁用fallback。

当前证明范围是固定单线程候选forward的同步case语义及上述真实/负例数据；不扩大为任意多线程或多GPU框架的普适正确性。小restart上下文涵盖输入/参考计算，与v4窄范围不同，仍不能断言v4根因就是重复start/stop。

## 下一步接线与证据边界

worker.py本次仍为 `5fbaf0766b407df871a4e251dcca2bc88b1cfd846492559624cec26e507251c1`，尚未启用新helper；contract.py与contract.json仍为既有受审版本。Lead/Harness接线后应记录新的worker/helper/评测HEAD，并以新job/output运行，旧失败证据保留。

完整持续session要保存raw全文/hash及逐case标记、launch/kernel correlation关联；将候选forward范围与输入生成、参考及检查操作分开，不能将这些辅助kernel算入候选或误报为候选fallback。每例缺活动继续失败为审计incomplete，记录与候选违规的区别。profile在正式10/100计时前结束，不在benchmark旁并行启动Ncu。

验收仍需两轮各5随机+4边界、eager+compile、固定100样本median、candidate_1独立新进程、全部逐case审计。输入生成、seed、shape、容差和测量合同不变。无需先有完整GPU通过结果才能开始这一步工程实跑；Verifier只读复核后续实际结果。
