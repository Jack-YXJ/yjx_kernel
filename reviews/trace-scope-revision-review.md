# CPU范围选择修订：T01关闭，六例raw重解析确认，T02/T03仍待修

复核对象：`harness/trace.py` SHA256 `c755df3f67257b73d1fbfcc47f03926d5466b508d70f833d51214d4c170cead3`；Lead的 `runs/environment-probes/profiler-session-v1/reparsed-cpu-scopes.json`。**认可只选择CPU user_annotation的修订，关闭T01；独立确认既有六个真实case各有自己的两个_reduce_rows kernel。T02/T03合成负例仍未关闭，尚不认证整个审计helper的完整性。**

Verifier只在CPU解析已有trace、执行测试，未重跑GPU或profiler、未改源。证据为 `trace-scope-revision-review.json`、`trace-scope-revision-cpu.log`；复现命令 `C:/Users/LanTF/miniconda3/python.exe -B reviews/review_trace_scope_revision.py`，在项目根目录执行。

## 本次已确认

- 现有8项CPU测试全部通过，0失败/0错误；包含GPU同名annotation不误判，以及真实重复CPU范围仍拒绝。导入前至结束源码hash一致。
- 六条重解析记录中的parser hash均与当前受测helper一致，raw_trace_sha256均与先前独立保留的原trace完全一致，确实无需重跑GPU。
- Verifier重新调用当前helper和trace_audit：restart/persistent各3例均得到kernel_count=2、kernel_names=[_reduce_rows]、streams=[7]，与Lead重解析文件相符。
- persistent的case0/1/2依次使用correlation78/99、415/427、731/743，互不重叠。
- 额外对**已有原trace的内存副本**删除case1关联的GPU活动、保留全部其他case事件：case1明确抛出 `CUDA launches exist but correlated GPU activities are absent`，case0和case2仍各有2个kernel。这个离线故障注入证明当前数据的case1缺失不能被case0/2掩盖；它不是新的GPU实验，也未更改原trace文件。

## 归因限制

小型restart实验的profile上下文覆盖输入、参考计算和校验，与v4只围住候选forward的窄profile上下文不同；shape/工作量也不同。其restart全有活动，不能据此排除v4的设施采集问题，也不能断言“反复start/stop本身就是v4根因”。

目前成立的是：持续session在本小例确实记录完整独立GPU活动，按CPU范围和correlation可从现有raw正确抽取；不是原8GiB输入、全量5+4或两个候选进程已通过。完整worker仍需实际运行后独立核验，不能发布speedup。

## 尚未关闭的两项合成负例

用此前保存的相同合成CPU夹具复验当前修订，结果仍为误接受：

1. **T02：部分runtime启动缺GPU活动。** launch correlations=[1,2]而kernel correlations=[1]时仍通过，因为只检查cuda_driver子集。应确保本case每个实际启动都有活动证明，runtime/driver重复包装需显式映射，不能默默丢弃未匹配启动。
2. **T03：重复correlation借前例活动。** 当前case时间窗10–20、launch在12，但helper可接受ts3的old_kernel。应核查trace/上下文身份、CPU pid/tid、活动与当前同步范围及启动之间的关系，遇重复或跨case歧义返回incomplete。

这些是健壮性负例，不是指称本次六条真实trace发生错配；其目的正是防止未来case0成为case1的替代证据。夹具与原始失败见 `trace-helper-additional-cpu-findings.json`，本版结果见 `trace-scope-revision-review.json`。建议Lead/Harness在审计门控定稿前修复并加入回归，Verifier不跨范围修改。

## 工程接线边界

当前worker hash仍为 `5fbaf0766b407df871a4e251dcca2bc88b1cfd846492559624cec26e507251c1`，尚未启用新helper。数值contract.py/json保持原hash。

Lead可以继续准备持续采集的工程接线与真实验证；本次签字仅覆盖T01和六例重解析，不把T02/T03或正式冻结写成完成。接线后需保留完整raw及hash、逐case范围/correlation证据，profile在正式10/100计时前停止，输入/seed/shape/容差不变，采集不完整与候选违规分别记录。不得以“还没有完整GPU通过”为理由禁止收集下一轮工程证据。
