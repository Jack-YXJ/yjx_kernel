# 当前批量审计版本复核通过：允许v5完整工程验收

**结论：按本次最新hash复核通过，可由Lead启动v5。** 范围仅为现有T01–T03、同case重复correlation、全case顺序/非重叠及既有worker/controller接线，不增加扩展性门槛。完整GPU正确性、速度比和正式冻结仍以v5实际证据为准。

## 受审版本

| 文件 | SHA256 |
| --- | --- |
| harness/trace.py | `4762687fc14e219ba114a717550e7fa47183558ca3179064933f4bdd8bdea61c` |
| harness/worker.py | `b10565d0d00c8454eadc68ad6405b9f3d728167e31693c98fefcbaf67016f14c` |
| harness/evaluate.py | `b72c474faaed0506f200e3a1c04add84965685dc177f974d4d1bd48c8f29ad37` |

contract.py、contract.json、metrics.py保持既有hash，数值合同未变；完整hash清单在 `v5-batch-version-review.json`。测试导入前至结束源码一致。

## 独立验证结果

实际命令：`C:/Users/LanTF/miniconda3/python.exe -B reviews/review_v5_batch_version.py`，项目根目录，退出码0。

- **23项CPU测试全部通过**：13项trace回归加10项既有独立controller接线检查，0失败/0错误。
- **6个已保存真实case通过当前case_traces离线解析**：restart各单例、persistent三例批量；每例恰2个_reduce_rows、stream7，原trace字节hash不变。
- **7项既有独立负例全部按原定具体原因拒绝**：T02 runtime部分活动、T03前case活动借用、真实case1活动删除、foreign thread、重复CPU范围、范围外重复correlation、多context。
- 删除case1活动后，批量校验不会用case0/2补足；单独批量检查保留的case0/2仍能通过。

日志：`v5-batch-version-cpu.log`；结果、事件关联与具体错误：`v5-batch-version-review.json`。CPU控制器测试使用明确的单元夹具隔离进程/张量接口，不生成实验run；临时文件限reviews并已清理。本轮未运行GPU、LLM或profiler。

## 接线核对

worker与controller均调用case_traces处理完整请求case列表。每case继续由case_trace校验可信CPU范围、全部launch活动覆盖、device/context和时间归属；同case重复launch correlation拒绝。批量函数检查label唯一、跨case correlation集合不相交、范围按请求顺序且不重叠。随后各slice仍逐项trace_audit，controller仍从raw重建并比较内容/hash/核计数。

持续采集范围、计时前关闭profiler、full raw保存、TraceCaptureError的runtime_audit_incomplete/null处理与既有缺测聚合保持。v4原始记录未改。

本次认可绑定上述版本；Lead同步相同代码并记录实际评测HEAD后即可实跑。不以已有小例或CPU测试代替全量5随机+4边界、eager/compile、两个候选进程、10/100median与每case真实审计，也不在启动前增加“必须已有GPU通过”的循环门槛。
