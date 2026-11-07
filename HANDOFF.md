# 接续入口

用户已关闭Fast并恢复目标。当前接续单卡GPU验收及Atrex原生接线，不重复生成已有preflight候选。协作子智能体可按难度调整模型与思考强度，实验内层仍固定以保持对照一致。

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
