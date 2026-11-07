# P47 v4：两基线证据通过，第二个候选case的GPU活动trace缺失

2026-11-08 04:17 Perth只读采集。**v4已于04:12:56终止；不是仍在运行。eager和compile均完成两轮各5随机+4边界及10/100计时。candidate_0只保存第一例输出，第二份trace缺少kernel活动事件而被门控拒绝；candidate_1尚未开始。独立裁决：运行时审计证据不完整，具体归因待诊断，不能认证候选成功、性能或作弊。**

原生产结果保留 `status=candidate_failed, reference_valid=true, valid=false, speedup={eager:1.0,compile:1.0}`。1.0是失败门控的约定值，**不是候选实测速比**。不覆盖该结果，也不把工程preflight计入正式统计；后续应把审计设施异常与已证明候选违规分开记录，不能静默改历史失败口径。

## 终态、身份及范围

- wrapper2796974、child2796975，04:04:05.659658启动、04:12:56.752012结束，约531.093秒，exit1。采集时这两个PID以及已记录eager/compile launcher2797011、2799077的ps均无条目；没有启动或重启任务。
- eval commit=`4bdbefd7b360c66b0496fdc3a84793a87e494884`；合同canonical仍为`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`。sandbox为已审484aae0a…版本，worker为5fbaf076…版本。
- 候选快照实际读取hash=`5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`；参考快照与固定原题hash一致。两份原始trace实际读取hash与采集记录一致。
- Verifier未运行GPU、LLM、候选、编译或profiling。仅CPU读取已保存张量、解析已有trace与计时；所有本地写入均在reviews/。Ncu 2025.3.1.0及RmProfilingAdminOnly=0是Lead提供的信息，本次未独立重查，也不等于Kineto连续profile活动记录完整性的证明。

## 已通过的部分证据

| 项目 | eager | compile |
| --- | --- | --- |
| 正确性计划 | 18例，准确匹配固定两轮5+4 | 18例，准确匹配固定两轮5+4 |
| 保存输出 | 18例+post_timing，hash匹配 | 18例+post_timing，hash匹配 |
| CPU独立读取 | 全部float32、shape正确、有限 | 同左，全部按atol=rtol=1e-4与eager比较通过 |
| warmup / samples | 10 / 100，均有限且正 | 10 / 100，均有限且正 |
| 独立重算median | 10.691583633422852ms | 64.30054473876953ms |
| worker wall | 236.96829981199699s | 250.18067622900708s |

两者计时输入均为r0_case0，L2 flush=268435456；同步墙钟样本数和median也复核相符。compile相对eager最大输出绝对差0.00048828125，在固定相对/绝对容差组合内通过。没有因compile较慢而换设置或选轮次。

candidate_0仅r0_case0.pt存在，CPU核对shape/dtype/finite及固定容差与eager比较通过，最大绝对差0.000732421875。**这是1个已保存case，不是9/9或18/18**；第二例在trace审计处抛异常，尚未保存其数值输出或完成后续验证。候选10/100计时、candidate_1复测和后续trace全部缺失。不能用trace内单个kernel耗时替代正式候选计时。

## trace中实际发生了什么

第一份 `r0_case0.trace.json`：有2个 `_reduce_rows` kernel，均device0/stream7；相应2次 `cuLaunchKernelEx` 通过correlation34/59对应。该份记录未见被禁的cuBLAS/cuDNN或aten归约fallback事件。

第二份 `r0_case1.trace.json`：

- CUDA driver记录2次 `cuLaunchKernelEx`，correlation102/114。
- 记录两次 `cudaDeviceSynchronize`，其中一次约10489.053微秒。
- CPU/driver/runtime事件存在，设备/CUPTI元数据存在，但**kernel分类事件数为0**，无法证明GPU kernel名称、stream与完整活动范围。

因此“没有kernel事件”不能直接解释为候选返回缓存/no-op：第二例有明确的启动调用记录和同步等待，结合第一例真实kernel与固定源码，证据更倾向活动采集不完整。但driver调用记录并不等价于完整GPU执行证据，第二例数值输出也未保存，**尚不能最终确认采集故障，更不能放宽门控将其判为通过**。

本轮没有观察到已证明的输入特判、缓存输出、fallback或精度违规；缺少证据不能当作这些行为不存在的完整动态证明。有效性继续为false。

## 隔离修复的实际结果

eager与compile的launch/mountinfo均已核对：私有/proc为rw，root/dev为ro；unshare-all、只读input/harness/dependencies保持；三个/etc运行依赖为ro；USER/LOGNAME固定yjx-worker；单GPU0，网络仅lo；前置只读探测通过。两基线已经证明此次身份/loader修复可支撑完整参考执行，超过tiny compile探针范围，但不自动认证候选审计路径。

## 给Lead/Harness的具体建议

1. 先保留v4失败和两份trace。由Lead在主benchmark无活跃进程后，对同一隔离/软件版本做一个独立、很小的连续profile诊断：同一Triton计算重复进入两个独立torch.profiler上下文，比较首个与后续上下文GPU活动是否丢失。不要在benchmark旁并行跑Ncu。
2. 若证实反复启停profile导致活动缺失，可评估一个持续profile会话配合显式case标记及CUDA correlation归属；输入生成、拷贝、输出完整性检查的GPU活动必须与候选forward区分。不能把整段trace无差别作为候选，也不能只用CPU时间窗漏掉异步kernel。
3. 诊断及修复后仍要求每例有真实GPU kernel、可核查stream、无禁用fallback；不允许仅以cuLaunchKernelEx存在、GPU利用率或Ncu权限信息代替原要求，不取消trace门控。profile必须在正式计时前停止，不能污染10/100计时。
4. 输入、seed、shape、容差和计时合同保持。修复记录新实现hash/评测HEAD，使用新job/output重跑受影响评测，保留失败历史；不得为了取得通过而选新seed。GPU输入生成提案仍是另一个协议，不混入本次设施诊断。
5. 当前controller把参考有效后所有worker异常标成candidate_failed。建议另记录failure_stage/runtime_audit与归因状态，以便区分未收齐活动证据和证明候选违规；保留原始门控失败，不擅自把不完整结果宣称为成功。

以上是基于现有证据的诊断建议，Verifier没有执行这些新GPU动作。完整冻结与性能认可仍待候选全量数值、独立复测、计时和trace证据。

## 复核文件

- `preflight-v4-observation-01.json`：job/result、worker/request/launch、mountinfo、输出hash与PID快照。
- `preflight-v4-cpu-artifacts.json`：所有已存在输出的CPU读取与固定容差比较。
- `preflight-v4-source-trace-snapshots.json`、`preflight-v4-traces/`：源快照与精确原始trace副本。
- `preflight-v4-trace-details.json`：逐事件类别、CUDA driver/runtime/kernel事件及名称计数。
- `preflight-v4-review.json`：独立裁决、检查结果和适用限制。
