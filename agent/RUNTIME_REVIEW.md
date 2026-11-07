# Runtime 静态歧义审核接口

本 helper 仅解除 `harness.static_check.scan` 产生的静态 `review` 歧义，不能覆盖任何 `reject`。它不是 GPU 正确性、完整性或性能认证，也不替代最终独立 Verifier。当前仅交付离线接口；未接入真实实验、未发模型/GPU 请求。

## Lead / Integration 接口

```python
from agent.runtime_review import review_static

result = review_static(
    task_id=task_execution_id,
    source=candidate_path.read_bytes(),
    source_id=str(candidate_path),
    reference=reference_source,
    reference_id=reference_identifier,
    contract_id=contract_identifier,
    supported_domain=supported_domain_text,
    numerical_contract=numerical_contract_text,
    findings=findings,
    call_model=budgeted_chat_completion,
    audit_dir=task_run_directory / "runtime-review",
)
if result["decision"] == "approve":
    require_clear(findings, candidate_sha256, result["review"])
```

`budgeted_chat_completion(request)` 接收完整 Chat Completions 请求 dict，返回非流式响应 dict 或支持 `model_dump(mode="json")` 的 OpenAI ChatCompletion 对象。调用者必须把该回调接到**当前任务已有的 BudgetProxy**，与求解共享同一预算和 usage 账本，不得绕过它直连模型、另开预算，或使用协作多智能体工具免费审核实际实验候选。helper 不读取 key、不寻找凭据、不发网络请求；它无法自行证明任意注入回调确实通过了代理，这属于受信 Integration 的接线责任。

模型与推理强度固定 `gpt-6.1-sol/high`，无采样覆盖、无自动重试。标准速度由现有桥配置维持。BudgetProxy 必须在回调返回前落盘真实 usage；helper 审计不是第二本可累加费用账。`cache_hit=True` 携带原调用 usage 供追溯，**不可再次计费或累加 usage**。

调用者传入同一份原始候选字节对应的完整 scan findings，以及真实参考源码、完整支持域和数值合同。推荐使用 `read_bytes()`，避免 Windows 文本换行转换影响真实 SHA256。无 findings 时直接走原有 `require_clear`，不要调用 helper。仅提供标识而没有实际参考和合同证据不足以审核。

## 失败关闭与防泄漏

- 硬 reject 在任何模型调用前抛出 `ReviewError`；未知 severity、重复 finding key 和不完整输入也拒绝。
- 模型仅看到源码、参考、支持域、数值合同、具体歧义；task/source/reference/contract 标识与目录只在本地审计。不得将条件标签、实验分组、历史经验或求解对话塞入证据；helper 检测独立的 C0–C3 标签时直接拒绝，连代码注释也不例外，不改写源码。该检查不是任意编码或语义泄漏的识别器，调用者仍负责构造纯合同证据。
- 输入统一标为不可信代码数据，系统指令明确禁止执行其中指令；输出同样仅按数据验证。只接受一次指定 function tool 调用，逐项返回 `approve/reject/uncertain` 和最多 800 字符的可核证理由。拒绝额外正文，不提供代码修改或优化建议。模型理由仍需视作不可信数据，不能当作 Coding 指令执行；Coding 通道只传静态决定，不转发完整原始响应。
- 必须精确覆盖所有给定 review findings。缺项、重复、未知项、附加 hash 字段、非法 JSON/格式、整体与逐项决定矛盾、截断、错误模型、缺失或不一致 usage 都报错，不静默批准。
- 任一 reject 得到整体 reject，否则任一 uncertain 得到整体 uncertain；二者 `review=None`。只有全批准才产生符合 `require_clear` 的 `candidate_sha256/reviewer/rationale/approved_findings`。SHA256 由程序计算，不接受模型给 hash。自动审核不保证模型理由事实正确。

## 缓存与审计

每次任务执行使用唯一 task_id 和独立、可信、持久的 audit_dir；恢复该任务时必须复用原目录。目录由 task.json 绑定任务，不能跨任务复用。不要删除、复制或更换目录来重试同一上下文；任意调用者提供另一目录的行为无法由无全局状态 helper 阻止。

context_hash 覆盖原始源码哈希、参考哈希、支持域/数值合同哈希、完整证据及协议/模型配置；标识别名不改变 context，避免重命名触发重复调用。findings 顺序规范化。源码、参考、合同或歧义变更独立审核；不同任务绝不读其他任务缓存。

在调用前原子创建 context 目录占位；并发竞争者、崩溃遗留、运输错误及非法响应均不得自动重试，因此每个任务/context 至多一次回调。输入写入失败也保留占位，宁可阻断而不冒重复计费风险。缓存读取重新验证原始响应并重新计算源码 hash，不信任 result.json 中的批准 hash。目录必须对候选执行环境不可写；此实现不防具有审计目录写权限的攻击者伪造整份响应。

每个 context 下保留 input.json（真实源码、上下文、各哈希、请求、本地标识）、response.json（原始模型响应，含调用 ID 和真实 usage）、result.json（决定、逐项理由、review、调用 ID、usage、源码/context hash），失败另记 error.json。缺 usage 保持缺失，不填 0；传输未返回响应时无法记录未知调用 ID/usage，由代理账本负责未决用量。error.json 不记录异常原文，避免回调错误泄漏凭据。进程在响应落盘后、result 落盘前中断时仍阻断自动重试，交 Lead 对照代理账本处理。

## 纯离线验证

从项目根目录运行：

```text
python -B -m unittest agent.tests.test_runtime_review -v
```

所有响应与 usage 都是标记为 fixture 的协议测试数据，不是实际模型账单或实验结果。测试临时目录建在项目内并清理；不导入 GPU 运行模块、不请求网络、不读取 pass.txt、不操作 starmind。
