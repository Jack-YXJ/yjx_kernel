# 当前进展

## 2026-11-08 03:26 Perth｜按用户要求收尾暂停，准备切换标准速度

- 当前收束点：模型桥真实调用和SSH隧道检查完成；P47真实Triton候选已生成并通过独立源码歧义复核。GPU评测尚未启动，正式两题pilot尚未运行。
- 已验证：模型桥10项本地协议测试通过；经验库53项测试及10项独立用例重跑通过；Harness角色报告37项标准库、7项CPU张量测试通过；原生接入7项CPU测试通过。Lead对当前47个Python文件语法检查通过。Verifier对已测版本的合同15项、C3的10项检查通过，但后续contract.py版本尚待独立复测。测试不代表GPU、性能或经验有效性结论。
- 速度：实验内层CLI已显式设为service_tier=default，Fast与Ultrafast均关闭。官方子智能体文档说明service tier跟随根会话；当前子智能体收束关闭，恢复时遵循用户关闭Fast后的根会话设置。
- 待恢复：评测合同最终复核与单卡GPU验收；Atrex原生build/Pi/隔离/密钥捕获审计；两题pilot；真实tokenizer依据；正式C0–C3三顺序及留出/消融/报告。完整目标保留，未宣布完成。
- 后台：没有正式GPU或模型任务；仅保留已授权的每300秒SSH连接监视器（PID57868），不执行推理，不重启实验。
- 用户动作：关闭主会话Fast，准备好后恢复目标。其余普通工程问题已写入各模块交接，不需要现在回复。

速度来源：[官方Subagents说明，Custom agent file schema](https://learn.chatgpt.com/docs/agent-configuration/subagents)。

## 2026-11-08 03:13 Perth｜模型桥已实测，进入 Atrex 接线与评测验收

- 做到哪了：固定 gpt-6.1-sol/high 的结构化桥返回 YJX_BRIDGE_READY；8 项桥接协议测试通过。经验库已有34项测试，正在补齐可实际运行的C3等长注入。
- 最新发现（已独立源码复核）：队友三份最终候选均含当前合同禁止的 fallback；Max 通用归约路径另有缺少归约轴mask的越界地址证据。尚未GPU复现这些历史问题，不报告新合同成功率。
- 下一步：使用队友原生 Atrex ManagedCampaign 接上新harness、固定模型和静态Wiki，完成C0两题pilot。候选与基线的单边max聚合问题正在冻结前修正。
- 卡住了 / 需要用户做什么：当前无需用户操作。gpt-6.1-sol真实tokenizer映射未公开给本机tiktoken，C3长度控制的来源核实在继续；C0pilot不受此项影响。
- 重连：Windows本地PID57868已在有权限的进程查询中确认存活；SSH探测已成功3次，间隔300秒。它只重连SSH，不把状态文件冒充实验健康证明。
- 花费：内层付费API未启动；结构化桥本次订阅调用 input=14767、output=24、10.109秒。真实美元费用未由订阅回执披露，分账保留未知，不拿API标价冒充实付。没有正式GPU实验结果。
- 证据：runs/model-requests/req_539a36770ef84fb791b9323eb30952d9/；logs/codex-pinned-model-check.jsonl；logs/reconnect.jsonl；reviews/fallback-review.md；reviews/freeze-review.md。

## 2026-11-08 02:43 Perth｜环境实测通过，正式 pilot 尚未开始

- 做到哪了：固定上游及队友 35 个源码文件已复制到 yjx_kernel/vendor，并记录版本与文件哈希。四个工程/核查角色及一个模型桥接角色正在并行工作。
- 最新发现：A30 上 PyTorch 2.9.1+cu128、Triton 3.5.1、CUDA runtime 12.8 的 torch.compile 环境检查通过；首次编译与核对约 8.67 秒。该测试不是 KernelBench，也不是 pilot；暂无迁移有效性结论。
- 模型：官方登录通道经本机系统代理已返回真实 usage；日期版 GPT-5.4 被 ChatGPT 通道拒绝，正在验证固定别名。cpa-gui 由用户确认可能混合计费，不接入当前正式实验。
- 下一步：接上固定模型、Atrex 原生控制流程和独立评测，运行 C0 两题 pilot。
- 卡住了 / 需要用户做什么：无；模型桥接与评测集成在处理。
- 花费：本轮付费 API 调用尚未启动；订阅通道一次成功就绪检查记录 input=17799、cached_input=12800、output=9，失败请求用量未提供；订阅剩余额度未知。GPU 环境检查已结束，正式 GPU 实验未启动，完整 GPU 占用时长尚未测量。
- 证据：logs/codex-channel-proxy-check.jsonl、logs/codex-fixed-model-check.jsonl、logs/torch-environment.json、vendor/sources.json；上述环境实测待 Verifier 独立复核。

## 2026-11-08｜已重新连接服务器，开始独立工作区摸底

- 做到哪了：已读完整要求、starmind 当前状态和 yjx_kernel 旧项目说明。正在建立续跑记录和多角色分工。
- 最新发现：服务器有 4 张 NVIDIA A30，每张 24576 MiB；本次 nvidia-smi 快照均为 0% 利用率、14 MiB 显存占用。只是瞬时状态，运行前会重查。未经过独立 Verifier 复核。
- 队友进展：当前文档记载基线三题 Sum/Mean/Max 已有首题真实 GPU 结果，经验实验正式端到端验收待完成；具体结果仍需逐文件核对。
- 下一步：确认模型通道、复用评测代码，建立预算预留和经验检索，启动两题 pilot。
- 卡住了 / 需要用户做什么：无。
- 花费：本轮尚未调用内层付费 API；累计账本尚待建立，不能据此断言历史花费为零。订阅额度用量无法从本会话可靠读取；本轮 GPU 实验尚未启动。

以上均为摸底记录，不是经验有效性结论。
