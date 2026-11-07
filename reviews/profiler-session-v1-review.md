# profiler session对照：真实活动可逐case归属，helper尚不可激活

复核对象：`runs/environment-probes/profiler-session-v1/`。**restart和persistent两个小型对照均实际记录了每个case自己的两个_reduce_rows kernel；persistent三个case的correlation集合互不相交，没有借case0给case1补证据。** 但当前harness.trace helper在真实trace上所有case都报范围不唯一，且另有两项CPU负例归属漏洞；**不认可将这个版本直接接入worker**。

这是对已存在日志/trace的独立CPU核查，未启动GPU、profiler、模型或LLM，未修改harness。原始文件与hash在 `ncu-and-profiler-session-evidence.json`，精确原trace副本在 `profiler-session-v1-traces/`；逐case事件/关联在 `profiler-session-v1-review.json`。复现入口 `python -B reviews/review_ncu_and_session.py`。

## 真正观察到的GPU证据

探针使用固定候选hash5a26d509…，小shape `[2,257,33]`、CPU generator seed42/43/44，每例参考sum和输入未修改断言均在case标记之外；候选forward及同步在 `yjx_case_N` 标记内。result记录六例numerical_check=true，最大绝对差分别约2.2888e-5、3.0518e-5、3.0518e-5。没有保存这些小张量供本轮独立数值重算，所以数值项称“运行时断言记录”，不扩大为Verifier重算输出。

Verifier独立选择唯一CPU `cat=user_annotation, ph=X` 标记，结合其pid/tid、时间范围找到launch，再以correlation关联同一份原trace中的GPU活动；每例两个kernel均位于该例同步范围内、stream7，且没有把外面的参考sum/验证操作算入候选。

| 模式 | case | launch和kernel共同的correlation |
| --- | --- | --- |
| restart | 0 | 78、99 |
| restart | 1 | 421、433 |
| restart | 2 | 741、753 |
| persistent | 0 | 78、99 |
| persistent | 1 | 415、427 |
| persistent | 2 | 731、743 |

不同trace/process间相同数字不代表同一事件，必须连同原trace身份使用。persistent同一trace内三组集合互不相交；每个关联均有对应的本caseCPU启动、真实GPU kernel、时间戳和stream，详细事件保存在JSON。每个restart raw文件共22个kernel，persistent全文件66个kernel，其中候选分别只有2/6个；剩余为探针输入、参考和校验计算，不能照单计入候选或据此误报候选PyTorch fallback。

**本次小型restart对照没有复现v4第二次profile缺GPU活动。** 因而不能从此实验断言v4已被证明由反复start/stop导致，也不能说persistent已经在原8GiB输入上修好。v4仍保持runtime_audit_incomplete、归因待定；这里说明持续session能够承载所测三个小case的独立真实活动。

## 必修问题与证据

### T01：真实CPU/GPU同名标记被误判为重复范围

当前 `case_trace` 用name和ph=X选择标记，未限制category。真实Kineto同时导出同名CPU `user_annotation` 与GPU `gpu_user_annotation`。每个case恰好两个匹配，因此restart和persistent六例都记录 `Expected one unique trusted case range`；Verifier在原始trace离线调用同一helper全部复现。

建议只选可信CPU user_annotation，并验证唯一、有效时间、pid/tid；不要简单取第一个同名事件。应加入包含CPU/GPU同名标记的真实trace回归。当前探针退出0只说明execute流程完成，result.records仍有audit_error，不能写成“审计通过”。

### T02：仅runtime启动时可能漏验部分GPU活动

独立合成CPU负例包含两个cuda_runtime launch（correlation1/2），只有correlation1的kernel。当前helper只要求driver_correlations被覆盖，driver集合为空时仍接受。输出甚至明确launch_correlations=[1,2]、kernel_correlations=[1]。

建议对所有属于本case的真实kernel launch建立完整覆盖关系，处理runtime/driver对同一launch的重复包装时显式关联，不能仅检验driver子集。无法建立归属时返回TraceCaptureError，不静默忽略。该负例是软件健壮性证据，不是断言实机已经发生这个缺失模式。

### T03：全局correlation匹配可能误借其他case活动

另一合成CPU负例保留前一case的kernel（ts3、correlation2），当前case范围ts10–20、launch ts12也写correlation2，但本case没有GPU活动。当前helper从整份trace按correlation字符串取kernel，错误接受old_kernel。它没有核实活动属于当前同步范围或correlation在来源上下文中是否唯一。

建议结合trace身份、CPU范围/launch归属、设备/上下文及同步完成的时间约束，拒绝跨case/重复correlation歧义；在当前单线程forward假设下至少约束可信CPU pid/tid。若允许其他线程启动，需要显式因果关系，不能把同时间窗口中的无关launch归入本case。必须加“前case活动存在但当前case活动缺失/重复correlation”回归，不能用case0给case1补证据。

两项负例的完整夹具、实际接受结果和helper hash见 `trace-helper-additional-cpu-findings.json`，明确标为synthetic CPU，不是GPU数据。

## CPU测试与激活边界

已独立复跑原有7项helper CPU测试，7/7通过，源码前后hash一致，日志 `trace-helper-cpu.log`。这些测试未覆盖T01真实双标记，也未覆盖T02/T03负例；通过7项不等于helper可直接激活。受测hash详见JSON，本次远端worker仍为5fbaf076…，仍按case分别创建profiler，未启用新helper。

请Lead/Harness修正T01–T03后先用现有原trace离线复核六例，另验证删除case1的GPU活动时仍失败而case0不会掩盖缺失。然后由Lead进行必要的原协议GPU验证；Verifier不代跑。真实worker接线必须将采集完整性失败记为incomplete，保留原trace与case映射，并在计时前停止profile；不能取消每case kernel/stream/fallback检查，不能挪用NCU单forward或CPU夹具作为缺失case的证明。

全量5随机+4边界、两个候选进程与候选100样本计时尚未完成，不能发布speedup或正式冻结。修复源文件、合同适用范围与版本必须另记，本轮不改输入、seed、数值或计时设置。
