# 给 Backend 的 memory 接口

状态：本地 memory 单元测试 53/53 通过；新增固定长度模式，见 `FIXED_PROTOCOL.md`。此文是可接入合同，**不代表 pi / ChatCompletion / codex exec 的端到端集成已完成**。
本轮 Lead 已通知使用官方订阅通道（本机代理 `http://127.0.0.1:7897`，`codex exec --ignore-user-config --ephemeral --json`）；该通道由 Backend 接入和验证。本模块不启动进程、不调用模型、不读取凭据、不选择路由；不采用 cpa-gui 的 think-auto 动态路由。

## 控制程序提供的输入

- `Snapshot`：该任务开始前绑定的输入快照；同题所有 episode 固定。留出阶段先封库。
- 规范 `current_task_id`、family、已有依据的 bottleneck；缺失的分类值传 `None`。
- 可选硬件、已确认前提、额外排除的来源 ID；shape 只入审计。
- `condition`、固定 `token_budget`、`max_cards`；C3 的预先确定 seed 和配对 C2 回执。
- `TokenCounter(tokenizer_id, callback)`：精确 tokenizer 回调，完整经验片段输入，非负整数输出。标识含模型/分词版本及特殊 token 配置。
- 控制程序可写、Coding Agent 不可读的审计文件路径。快照、完整记录与审计不能作为额外可读资料绕过检索过滤。

全部来自 `from memory import ...`，无额外依赖。详见 `README.md` 的 API 表。

## 对接顺序

```python
from memory import TokenCounter, prepare_pool, retrieve, record_injection

def prepare_for_request(snapshot, query, condition, count_exact, tokenizer_id,
                        audit_path, budget, max_cards, seed=None, c2_reference=None,
                        protocol=None, tokenizer_binding=None):
    pool = prepare_pool(snapshot, **query)
    return retrieve(
        pool, condition, token_budget=budget, max_cards=max_cards,
        counter=TokenCounter(tokenizer_id, count_exact), audit_path=audit_path,
        seed=seed, reference=c2_reference,
        mode="fixed" if protocol is not None else "strict",
        protocol=protocol, tokenizer_binding=tokenizer_binding,
    )
```

1. 控制程序生成 `Injection`。strict 使用 `require_ready()`；fixed 正式调用按事前确认的口径选择 `require_registered_ready(tokenizer_id)` 或 `require_model_ready(model_id)`，不能见到哪个检查能过就临时换口径。CPU测试可用 `require_ready()`。strict C3 匹配失败时抛 `TokenMatchError`，不得继续把空块当作有效 C3 请求；fixed 无法完成时为显式协议错误，不能计成kernel失败。相应失败审计已落盘。
2. Backend 仅把返回的 `text` 放入已经确认的同一个提示位置。C0 返回空字符串：保留原消息，不额外加空经验说明或卡片工具输出。**不要把 `audit`、合格池、排除列表或全快照发送给模型。**
3. 在 ChatCompletion 桥实际采用的消息中保留该片段的原始内容，不重新 JSON 序列化卡片、不改空白、不截断。若桥会改写文本，应在计数与审计前固定共同呈现合同，不能在最后一步绕过校验。
4. 请求实际交给发送通道后，用同一请求关联 ID 调用 `record_injection(injection, actual_text=实际发出的经验片段, request_id=请求ID)`。该函数核对文本并写实际 ID/version/来源/快照/seed/token 数；它本身不发送请求，也不证明服务端接收或模型采纳。
   `record_injection` 仅调用通用 `require_ready()`，不会替真实适配器选择或执行注册/模型口径检查；存在这条收据不能证明上一步门控已经接线。Backend需要在出站前显式调用预定 `require_*_ready` 并保存该口径。
5. Backend 自己记录请求结果、完整请求用量和错误，以该请求 ID 关联。一次请求失败不能删除已经产生的准备/发送证据。重试沿用相同输入快照和经验片段，但为每次实际发送保留可区分的请求关联 ID。
6. 题后由可信提取入口用 `make_record` / `store.add` 写新版本；不要把生成的文字或格式校验通过当成真实性能。留出 store 的 `add` 会拒绝写入。

## C2/C3 配对必须保留的内容

固定长度模式需传 `mode="fixed"`、同一 `FixedLengthProtocol`、`TokenizerBinding`。先全池头部容量检查，C2规则选k张，C3一次随机取相同k张；呈现和补齐全部由 memory 完成，Backend 不自行再次截断、补齐或换卡。原 strict 模式行为仍保留。

用户已查证 `tiktoken 0.14.0` 没有 `gpt-6.1-sol` 的 `encoding_for_model` 映射。明确预注册其他 tokenizer 只能走 `kind="registered"` / `require_registered_ready` 的代理口径，`model_match_verified=false`；不能声称 provider token 已相等。正式采用代理口径需 Lead/Verifier 写清合同。真实模型映射成立后才走 `kind="model"` / `require_model_ready`；详见固定协议中的差值校准说明。

`retrieve(pool, "C2", ...)` 的返回值直接作为 C3 的 `reference`，必须对应相同 snapshot、query、合格池、tokenizer 标识、预算和卡片上限。相同内容重建的 pool 具有相同内容哈希；变更后配对会报错。

跨进程时可从同一快照以完全相同参数重放确定性的 C2 准备操作，产生同一 `receipt_id`；此时只是准备，不要重记成模型请求。最小版尚无专门的回执加载/可写训练恢复 API，不直接拼装私有字段。

`token_count` 是完整经验片段的精确分词数，`candidate_token_count` 在 C3 失败时仍保留该次候选计数。`token_match.target` 是 C2 实际片段计数。C3 失败不会发出近似匹配文本。

目前测试里的 UTF-8 字节/字节对 tokenizer 仅用于验证库合同，**不能用于真实模型的 token 匹配**。官方执行通道已可用不等于已经有精确 tokenizer；缺少回调时 C1/C2/C3 会拒绝准备，不能改用字符估计或把缺失 usage 当 0。C0 可以直接 `retrieve(..., counter=None)`。

## Backend 联调验收

- C0 在真正出站消息中没有经验块；C1 只含成功记录。
- 当前任务、混合来源和其祖先任务均没有越过经验工具/文件读取边界。
- C2/C3 使用同一冻结池，发送的经验片段与库回执完全相同，真实 tokenizer 下计数相等；匹配失败明确计为未满足对照条件。
- 发送日志能用请求 ID 关联 `record_injection`，区分“准备”“实际发送”“响应”“模型是否采用/取得收益”。
- 冻结留出输入字节不变；桥不会回写经验库。

以上真实联调尚未运行，应由 Backend 接通后与 Verifier 核对。本次交付只证明离线库合同，未声称订阅桥、真实 tokenizer 或经验有效性已被验证。
