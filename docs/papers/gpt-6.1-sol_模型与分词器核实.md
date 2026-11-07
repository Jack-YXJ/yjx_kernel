# gpt-6.1-sol 模型与分词器来源核实

读取：2026-11-08 03:15 Perth。范围：官方文档、`openai/tiktoken`、`openai/codex` 的公开源码；**模型调用 0、auth/凭据读取 0、分词词表下载 0**。

**结论：模型名已获官方来源确认；精确 tokenizer 映射在本次已查官方来源中未公开，尚不能认证 C2/C3 实际注入 token 数精确相等。不得猜用 `o200k_base` 并标为模型真实编码。C0 pilot 不等待此项。**

| 核实点 | 官方证据与边界 |
| --- | --- |
| 模型身份 | [官方模型页](https://developers.openai.com/api/docs/models/gpt-6.1-sol) 明列 `gpt-6.1-sol`；[官方 Codex/Work 模型指南](https://learn.chatgpt.com/docs/models#recommended-models) 明列 `codex -m gpt-6.1-sol`。用户/Lead 已报告 CLI 真实 banner 和显式调用通过，Scout 未重跑；账号可用性与公开文档分别记证据。 |
| tiktoken 0.14.0 | [model.py](https://github.com/openai/tiktoken/blob/0.14.0/tiktoken/model.py) 的精确表没有该 ID，前缀表也无匹配；`encoding_name_for_model` 因此抛 KeyError，`encoding_for_model` 委托该函数。[发行记录](https://github.com/openai/tiktoken/blob/0.14.0/CHANGELOG.md) 只说明增加 GPT-5 系列查找，不是 GPT-6 映射公告。 |
| 当前 tiktoken 源码 | main 固定到 `4e71bbe0c078468e00fefbf94b39849389f346e5`，其 [model.py](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken/model.py) 与上述 tag 文件 SHA256 相同；[openai_public.py](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py) 虽提供 `o200k_base/o200k_harmony` 构造器，但没有把目标模型关联到它们。手工 `get_encoding(...)` 只选一个编码，不证明模型使用它。 |
| Codex 官方源码 | 固定 `2bc8e7f5459b084afa482c7aac3f56fef36286b3` 的 [模型目录](https://github.com/openai/codex/blob/2bc8e7f5459b084afa482c7aac3f56fef36286b3/codex-rs/models-manager/models.json) 含目标 slug，但该条目没有 tokenizer/encoding 字段。`truncation_policy.mode="tokens"` 不是映射证据；[工具输出截断辅助函数](https://github.com/openai/codex/blob/2bc8e7f5459b084afa482c7aac3f56fef36286b3/codex-rs/utils/string/src/truncate.rs#L94) 是 UTF-8 字节数约除以 4 的 `approx_token_count`。这只证明该公开版本的这一条截断路径是近似值，不证明用户安装版或服务端采用同样计数。 |

官方另提供 [Counting tokens](https://developers.openai.com/api/docs/guides/token-counting)：`POST /v1/responses/input_tokens` 用与 Responses 请求相同的 payload 返回输入计数，含角色/边界等结构 token。它是后续核实候选路径，**本次未调用**；未验证订阅通道权限、目标模型支持、收费或与 Codex 隐式提示词包装的一致性，不能宣称已解决本项目问题。

对 C2/C3：保留最终注入原文、包装、模型 ID、哈希，并把真实计数标为 `unverified`；字符数、任意指定编码的代理计数、CLI 工具截断预算或整轮 usage 都不能单独证明“经验注入部分真实 token 精确相等”。待取得目标模型官方映射，或验证能计量同一实际输入边界的权威计数方法后，再由 Lead/Verifier冻结口径。此缺口不阻塞不注入跨题经验的 C0 pilot，也不授权更换模型或放宽 C2/C3 要求。

源码核查使用 `ast.literal_eval` 读取两个公开映射字典，检查精确键与所有前缀，未导入或运行 tiktoken、Codex。两版结果均为 `exact_mapping=null`、`matching_prefixes=[]`，检查 PASS；模型目录字段与近似计数常量也已断言核对。源码 URL、commit、SHA256、实际行号与结果见 [结构化来源记录](gpt-6.1-sol_tokenizer_sources_20261108.json)。这是一项有范围的“未建立公开映射”结论，不声称知道未公开的服务端词表。
