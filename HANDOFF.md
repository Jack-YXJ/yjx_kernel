# 接续入口

用户现要求已有进展收尾，随后调整智能体团队框架。停止新增实验/功能，不启动pilot；本次只固化现有结果、源代码和交接。总览见docs/阶段交接_20261108.md。

## 最终收束点

- v5已完成：05:20:54 Perth退出0，wall769.13秒；18/18规定case、fresh_process_verified=true。主候选10.6665439606ms、eager10.6920957565ms、compile64.3717117310ms；比值1.0023955/6.0349174。用途仍engineering preflight，不计C0或经验迁移效果。原结果已下载本地，原始数据不改写。
- NCU已完成，GPU0空闲：原目录profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1；见阶段交接及独立NCU复核。
- 两题e1 pilot job已准备但未启动；没有常驻模型broker/反向隧道。正式C1-C3接线、L2任务支持、真实token等长依据仍未完成。
- 已知待实跑核对：Pi shell默认120秒与长GPU评测的等待/异步路径；不能仅凭默认值断言必失败。原生完整任务、ABBA GPU和长任务恢复未认证。
- Source snapshots与当前架构交给用户重新安排；不要自行恢复已关闭子智能体。框架新指示到来后，再核对本地/远端Git版本与真实进程接续。

## 最新运行点（05:08 Perth）

- v5已启动：runs/jobs/preflight-sum-a1-v5/state.json，wrapper2835836；结果runs/preflight-sum-20261108-a1/harness-result-v5.json；eval commit e46a6a37acb94b4a5611f8c1e3b0bc0323a9a340。原CPU输入、5+4、两候选进程和10/100 median不变；本次持有双项目GPU锁并有25分钟上限。先检查真实状态，不能重复启动。
- 新harness.trace已解决CPU/GPU同名annotation、遗漏runtime launch、跨case误归属等已证实问题，含批量不重叠/不复用检查；worker持续采集，计时前停止，controller独立重建每case片段。独立复核见reviews/v5-batch-version-review.md。采集缺失用runtime_audit_incomplete和null speedup，不改旧失败记录。
- 两题pilot已显式设为1 episode，默认正式入口仍3；同gpt-6.1-sol/high/512k请求边界。文件integration/pilot-p47.json、pilot-p48.json；见integration/RUNTIME_REVIEW_HANDOFF.md。等v5结果与必要复核后串行启动，不再新建测试框架。
- Native源按integration/sync-manifest.json的一致快照同步，另需agent/runtime_review.py。模型审核经同任务BudgetProxy入账，不免费另开LLM，也不覆盖硬reject。

## 本次暂停的最新事实

- v4已终态：eager与compile均完成18case及计时；candidate_0首case数值通过固定容差，最大绝对误差0.000732421875。第二trace有2次cuLaunchKernelEx但无GPU kernel活动，当前应记runtime_audit_incomplete、归因待定，不计科研candidate失败，不能发布speedup。见reviews/preflight-v4-review.md。
- Lead新增harness/trace.py及7项CPU测试，拟用单次profiler session和case/correlation切片解决采集问题；尚未改worker启用，也未做真实GPU验证。不得把CPU夹具通过记为修复已实测。
- 真实NCU profiling已由Integration报告完成：退出0、45.79秒、上限600秒；PID2812245/2812246已退出，GPU0空闲且锁释放。结果目录runs/profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1/，state.json/controller.log/stdout.log/stderr.log及原始报告；完整forward有2次kernel launch、每次1701项metrics。此项尚待Lead/独立Verifier读取原始证据；不是correctness或比较速度比通过。
- Integration在profiling执行中有新修复，详见integration/PAUSE_HANDOFF.md；恢复时核对当前文件/哈希和远端差异，不盲目覆盖。logs/gpu-lease.json为旧委派记录，不是活跃进程证明。
- Runtime审核helper已在agent/runtime_review.py交付，14项CPU测试通过；调用必须经同任务BudgetProxy、同模型/high、任务内缓存，尚未完成实际接线。helper本身未发LLM/GPU请求。
- 下一步：核对NCU原始证据；在单卡上小型复现持久profiler方案；修正观察失败分类并重跑完整门控；接通已通过原生build/Pi检查的C0两题pilot。正式比较仍未启动。

## 04:10后的当前运行点

- v3已终止reference_incomplete：eager实际完成18case、10warmup、100样本、中位10.6920957565ms；compile因隔离环境缺getpass用户名而失败，候选未运行。不是候选成功/失败成绩。
- 小编译探针对照：runs/environment-probes/compile-namespace-v1。固定USER/LOGNAME后通过用户名问题但ldconfig失败；再只读提供ld.so.cache/alternatives/localtime后torch.compile小张量输出1.0。已将最小依赖修复纳入sandbox，数值合同未变。
- 当前v4：runs/jobs/preflight-sum-a1-v4/state.json，wrapper2796974、child2796975，04:04:05 Perth启动、25分钟上限；eval commit4bdbefd7b360c66b0496fdc3a84793a87e494884。结果runs/preflight-sum-20261108-a1/harness-result-v4.json。先核实真实状态，不重复启动。
- 静态资源prepare已成功，manifest schema2保留Wiki两空gitlink精确pins；远端integration.run_task --check返回problems=[]，GPU_or_model_called=false。现正在执行integration.check_native的CPU/Pi离线组装检查；若有返回的exec session需继续轮询原handle。
- Nsight Compute实测--version为2025.3.1.0（路径仍2025.3.1.4/ncu），RmProfilingAdminOnly=0。不要在benchmark计时同时抢同一卡做profiling；等待v4终态后执行真实候选profile。
- 官方及队友原输入确实为CPU rand后搬GPU，见reviews/input-generation-review.md。CUDA generator若用于降墙钟必须另修订协议、证明一致、重跑，不冒充不改变输入；当前保持原CPU合同。

## 最新实机接续点

- v1：设备CSV不支持minor_number，worker未启动；已改为CSV UUID与XML minor配对。v2：reference_incomplete，私有/proc被挂为只读导致CUDA304。两者都不是候选成绩，不填失败speedup来补样本。
- 受控探针runs/environment-probes/cuda-namespace-v2表明：仅保留私有/proc可写就能cuda init并算出torch.ones(1)=1；宿主依赖/输入仍ro，禁网且单GPU。诊断v1本身路径替换错误，不能用于CUDA结论；保留记录。
- 当前v3作业：runs/jobs/preflight-sum-a1-v3/state.json；wrapper PID2786789、child PID2786790，2026-11-08 03:49:22 Perth启动；eval commit58ad9ce8fc70490259ff331d16f7dbd9bb4ce188；结果目标runs/preflight-sum-20261108-a1/harness-result-v3.json。最后一次实际观察：worker eager已写12个case输出，GPU0进程2786800使用8478MiB，尚无worker.json。此观察不是当前存活证明。
- GPU识别与proc修复已在远端提交；本地同名源已更新，部分本地变化尚未提交。数据/日志不覆盖旧版本。Reviewer已确认v1为设施失败，v2/v3继续按新证据复核。
- Integration的新resources.py已经在本地交付，尚未同步。实际是Wiki有两个未初始化空gitlink，Triton无gitlink；新manifest schema2保留精确pins和materialized=false，而非删除静态资源。旧prepare在创建目标前退出，可核对目标不存在后重新prepare。
- 恢复后先同步integration/resources.py，运行python -B -m integration.resources --prepare，再verify，再integration.run_task --check。其余common/adapters等变动见git diff及integration/README；原生端到端未认证。
- 标准速度保持；协作子智能体可按难度调整模型/强度。实验内层仍gpt-6.1-sol/high，不随协作角色变化。

## 本次暂停检查点（2026-11-08 03:26 Perth）

- 最新本地基础提交63b746e；收尾提交将在Git log中记录。服务器原有staged/unstaged修改保留，绝不能整体提交/reset。
- 模型桥agent/：真实结构化通道及隧道健康检查已通过；现有10项本地协议测试通过。后续命令固定gpt-6.1-sol/high、官方provider、service_tier=default、fast/ultrafast=false。
- 模型生成的原始候选：runs/preflight-sum-20261108-a1/candidate.py，sha256=5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f。不要改写该原始样本或给原生C0当答案。独立源码review：reviews/preflight-sum-20261108-a1-review.json。GPU尚未执行。
- 原始metadata.json的git_commit是生成时本地版本，不覆盖。恢复时另建evaluation_metadata.json，记录实际服务器评测HEAD及generation_git_commit，保留两端版本关系。
- 内层调用证据：runs/model-requests/req_c78ee2a5223e42f2a6f332049bbd7450（生成）；req_539a36770ef84fb791b9323eb30952d9（桥接就绪）。前者input13246/output2172，62.406秒；没有由此推算实际美元账单。
- Harness当前模块harness/，看README与test_results/及reviews/freeze-review.md；恢复后先核对定稿hash与独立复核，再同步GPU单卡实跑，不跳过bwrap。
- 原生Atrex接入模块integration.run_task：看integration/README.md。当前只有CPU检查，资源准备、原生build/Pi和完整凭据捕获审计待完成。
- 经验库memory/：看memory/PAUSE_HANDOFF.md。固定长度协议已实现，但gpt-6.1-sol的真实tokenizer映射未核实；C0pilot可先行，不能用夹具分词器发布C3精确token结论。
- 本地重连PID57868：用有权限的Get-Process确认，日志logs/reconnect.jsonl。沙箱内进程不可见不等于退出；先前重复启动被文件锁拒绝，确认仍只有原实例。
- 模型桥health-only进程已经正常退出，没有后台模型broker；正式后台remote_job尚未启动。将来用scripts/run_remote_with_bridge.py --job <本地任务JSON>，它持有临时桥key、维护反向隧道，重连间隔300秒；remote_job在服务器nohup式独立进程运行。命令/资源仍需先做真实接入检查。
- 速度切换事实：官方文档说子智能体service tier跟随根会话；工具没有现有子智能体的独立热切换参数。不要虚报已对每个旧子智能体单独设置；本次关闭旧子智能体，后续按关闭Fast的根会话重新派发。


先读 AGENTS.md、STATUS.md、docs/decisions.md。项目目标及硬要求源于用户 2026-11-08 附件；最终裁决权归用户。

## 当前进行中

- Lead：连接服务器、确认环境与内层模型通道，建立可复现独立工作区。
- 已连接 SSH alias MyProject；远端 /data/weiruiyang2024/yjx_kernel。
- starmind 严格只读。已有本地旧快照 ../snapshot_all.txt 以及 ../starmind_design_20261107/，它们只是 11-07 证据，需核对当前状态。
- yjx_kernel 远端存在旧 staged / unstaged / untracked 修改。不得 reset、stash、删除或整体提交；仅提交本轮明确路径。
- 后台实验：尚未启动，无 PID。

## 下一步具体操作

1. 用 SSH 只读核对当前 starmind 配置、运行结果键和实际版本。
2. 检查 GPU、Python/PyTorch/Triton、环境变量是否设置；绝不打印凭据值。
3. 同步本地 yjx_kernel 下本轮新文件，保留远端旧文件。
4. 完成 Harness 与预算单元测试，再在一个空闲 GPU 运行 pilot。

## 受阻重试

网络/服务器故障记录发生时间、错误类别、最近一次可用状态和下一次重试时间。在当前任务中定时重试并做可离线工作。认证失效、额度不足等需用户动作时写 NEED_FROM_ME.md；不得绕过授权、无界花费或改用未经确认的账号。

本地 scripts/connection_watch.py 每300秒执行 BatchMode SSH 探测，最长到 2026-11-11 23:59 Perth。PID和下一次尝试时间读取 logs/reconnect-state.json，并用操作系统核实PID仍存活；锁/状态文件本身不证明运行。它不会重新启动任何实验，也不能恢复退出的 Codex 主进程。

## 02:46更新

- GPU 环境 smoke 已结束，logs/torch-environment.json 已下载。不是 KernelBench/pilot。
- 固定上游与队友代码已复制到 vendor/，sources.json 记录来源哈希；原 starmind 只读。
- 官方订阅通道在 HTTP_PROXY/HTTPS_PROXY=http://127.0.0.1:7897 下可用。CLI使用 --ignore-user-config、--ephemeral、read-only、project_doc_max_bytes=0，禁止自带工具调用以免跨任务读文件。
- gpt-5.4 日期版与别名均不被当前订阅账号支持；省略model的CLI启动信息显示实际默认 model=gpt-6.1-sol、provider=openai、reasoning=high。下一步显式固定 gpt-6.1-sol 做就绪检查，交给 Backend 配置；不能默默保留自动默认值。
- Backend 正在 agent/ 实现文本模型到 Chat Completions 的桥；Lead 正在将队友 Atrex ManagedCampaign 接入新 harness。未启动正式实验。
- 用户允许必要时自行使用两张重置卡，尚未使用；不寻找或读取 pass.txt。
