# P47 v5完整工程验收独立通过

**结论：v5在原CPU输入/seed/数值/计时合同下完整执行并通过独立复核。** 两轮候选各5随机+4边界，eager/compile参考、10次预热/100次中位数、两个不同候选进程、18份逐case raw关联审计与隔离证据均通过。该结果只属于原始P47候选的工程接线验收，**不计正式两题pilot或C0–C3科研结果，不证明经验迁移有效，未声明正式冻结**。

## 实际完成与版本

- job=`preflight-sum-a1-v5`，wrapper2835836、child2835837；2026-11-08 05:08:05.289262至05:20:54.421158 Perth，exit0、status=completed，总墙钟769.13255秒（约12分49秒），在25分钟上限内。
- 结果：服务器 `runs/preflight-sum-20261108-a1/harness-result-v5.json`；证据目录同名 `.evidence/`。只读收取时wrapper/child及四个已记录worker launcher均无ps条目，没有重启或新建GPU任务。
- eval commit=`e46a6a37acb94b4a5611f8c1e3b0bc0323a9a340`；generation commit保留`63b746ee48c00138813b9a952fe19839dfdb8bc5`。
- candidate SHA256=`5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`，实际候选快照与原样本一致；reference SHA256=`537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab`。
- canonical合同=`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`；运行时trace/worker/evaluate及其他已审源码hash与最新v5放行版本完全一致。base seed=42，GPU0/单A30。

## 实测中位数与独立复算

| 实现 | 100样本中位数/ms | 角色 |
| --- | ---: | --- |
| eager | 10.692095756530762 | 参考基线 |
| torch.compile | 64.37171173095703 | 参考基线 |
| candidate_0 | 10.664463996887207 | 初测/search_feedback，不用于主分数 |
| candidate_1 | 10.666543960571289 | 预先固定的独立复测主分数 |

每个worker均有10次预热、100个有限正CUDA-event样本、100个同步墙钟样本和256MiB L2 flush记录；独立重算两类median均与原记录一致。四者使用同一r0_case0计时输入。candidate_0/1宿主launcher PID分别2841554、2843073，不同；不能以namespace内都显示PID2误判复用。

由固定candidate_1独立复算速度比：

- eager / candidate_1 = **1.0023955084284024×**，仅约0.24%的比值优势。
- compile / candidate_1 = **6.034917398635026×**。

两者与result完全一致，没有选取较快的candidate_0。对eager约0.24%的优势近乎持平，单个工程样本不证明稳健收益。compile数值仅适用于当前Inductor、mode=default、fullgraph=True及本次测量流程，不代表最佳编译器性能上限。这是此工程样本的一次固定合同结果，不推断普遍加速或迁移收益。NCU的profiling时长没有混入本次速度比。

## 数值与输入证据

eager、compile各覆盖r0/r1共18例，两个candidate各覆盖本轮9例。逐例id、seed、shape、kind和dtype与冻结计划准确相同；每轮5个原shape `[128,4096,4095]`，4个边界为 `[1,1,1]`、`[2,1,33]`、`[2,33,31]`、`[2,257,33]`。未换seed或使用CUDA generator。

Verifier仅用CPU读取保存结果并按原容差比较：共58份输出（参考正确性36、候选正确性18、post_timing四份），全部输出hash匹配、float32、shape正确且有限；compile和两候选均通过对eager的atol=rtol=1e-4比较，post_timing也通过。compile最大绝对差0.00048828125，两候选最大绝对差均0.000732421875；判断使用完整绝对/相对容差组合，不仅比较最大绝对差与atol。

没有在Verifier侧重新生成大输入或运行参考/候选GPU程序；数值独立复核针对已保存输出及固定source/plan证据，不冒称重新执行了整个GPU实验。

## 持续采集、逐case重建和隔离

两个候选分别保留完整raw trace，实际SHA256为：

- candidate_0/full.trace.json：`b7bcef4050c46519e212b983b0db6e2ca70963d324d1137248075994654fbf54`
- candidate_1/full.trace.json：`615e97aa72cc8a1758b589791f4e1de3be1aeb6d0d4624ec2d9fa7a119493cab`

Verifier从这两份raw独立调用受审case_traces，按完整9例请求顺序重建，逐份比较slice内容、文件hash、full_trace hash、case身份和kernel/stream摘要。**18例全通过，没有借其他case活动。** 每轮kernel计数按case为 `[2,2,2,2,2,1,1,1,2]`，均为_reduce_rows、stream7；关联覆盖、同步范围、device/context与批量范围/correlation约束均通过，所审候选范围未出现被禁fallback。

worker源码及实际启动版本对应已审实现：输入准备/校验在marker之外，完整raw保存；profiler在正式预热/计时前关闭。持续采集在原shape及完整两轮中现已取得有效证据；这不反向证明v4的根因仅是start/stop，v4原失败和待归因记录仍保留。

四个worker的launch/mountinfo/运行时记录一致：私有procfs可写、root/dev只读，input/harness和必要依赖只读；固定缓存身份、输出与缓存各自独立；仅GPU0节点、网络仅lo、只读探测通过。双项目锁和25分钟监督由Lead运行安排，本轮没有获取锁或启动并行profiling。这里认可已有工程隔离证据，不扩写为任意恶意原生代码的全面安全证明。

## 证据与下一步

- `v5-final-evidence.json`：完整state/result、requests/launch、worker、raw/slice trace、输出hash、已记录PID快照。
- `v5-cpu-artifacts.json`：58份保存输出的CPU独立读取与原容差比较。
- `v5-final-review.json`：各项布尔核查、逐case审计和独立重算结果。
- 复核入口：`C:/Users/LanTF/miniconda3/python.exe -B reviews/verify_v5_final.py`；仅解析本地证据，不运行GPU。

原metadata中的生成信息原样保留；其中继承的executed=false不用于判断本次执行，真实完成由v5 state/result/worker及原始证据确认。本轮没有发LLM请求，不能从生成时usage推算新增美元费用。

后续正式两题pilot的同一实验模型/high/512k及显式e1设置已记录；本次没有执行或认证该pilot，也不把已有P47原候选当作原生C0答案。按用户最新要求，最后有限核对与最终交接已保存在 `FINAL_HANDOFF.md`、`v5-closure-review.json`；本轮收尾停止，不继续后续任务。
