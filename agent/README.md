# 固定模型文本桥（暂停交接）

已验证模型调用、结构化输出和SSH反向隧道健康检查；尚未完成Atrex原生端到端验收。只在用户恢复目标后继续。

本机 Codex 0.166.0、官方 ChatGPT 登录、固定 `gpt-6.1-sol`、`high`。调用使用 `--ignore-user-config --ephemeral`；不继承 cpa-gui 动态代理。后续显式 `service_tier=default`、Fast=false、Ultrafast=false。主会话子智能体的服务档随根会话，见[官方说明](https://learn.chatgpt.com/docs/agent-configuration/subagents)。

`codex_backend.py` 每次请求新会话，关闭内层工具并审计JSONL；任何工具调用、缺失usage、模型不符或异常退出都会拒绝输出。条件标签等transport metadata不传给模型。完整模型输入和输出在 `runs/model-requests/<request_id>/` 保存，环境秘密会脱敏；不要把未披露的订阅美元费用填0。

`chat_bridge.py` 只绑定127.0.0.1:18723，密钥仅从环境变量 `YJX_BRIDGE_KEY` 读取。提供 `/v1/chat/completions`、`/v1/models`、`/health`；支持JSON和SSE，等待时每10秒发送heartbeat。一次只允许一个模型请求。HTTP headers不进入日志。

已有真实证据：

- `req_539a36770ef84fb791b9323eb30952d9`：结构化就绪回复，input14767/output24，10.109秒。
- `req_c78ee2a5223e42f2a6f332049bbd7450`：生成P47接线候选，input13246/output2172，62.406秒。候选在 `runs/preflight-sum-20261108-a1/`，尚未GPU执行，不计正式pilot。
- `scripts/run_remote_with_bridge.py --health-only`：实际反向隧道返回远端ready及相同模型名，已正常退出，没有常驻模型服务。
- `python -B -m unittest discover -s agent/tests -v`：10项通过。HTTP测试需允许localhost连接；沙箱禁止回环网络时应按权限流程重跑，不改测试标准。

后台运行设施：`scripts/run_remote_with_bridge.py` 持有临时桥key、反向SSH隧道和模型服务，并将key经stdin交给远端 `scripts/remote_job.py` 的环境；文件只存非秘密job定义。断线每300秒重试。同job ID重复启动先查旧状态，不无依据重跑。此设施的真实实验启动/断线恢复尚待验收，不能把health-only等同完整续跑通过。

限制：`max_tokens`只是CLI提示及事后检查，没有provider级输出硬上限；订阅usage与付费API账本分开。CLI隐藏系统上下文计入usage。服务端日期快照与真实tokenizer映射尚未核实。当前桥有usage不明后的阻断，恢复须读证据，不能通过重启悄悄丢掉未知用量。
