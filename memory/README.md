# 最小经验库 v0.2.0

仅使用 Python 标准库，沿用队友的“卡片 / 来源 / 版本 / 题前绑定快照 / 题后发布”术语。
这里实现记录、存储、检索和注入审计；Coding Agent、经验提取 Agent、模型接口及真实测量仍由 Lead 集成。
本轮只写 `memory/`，未改 `agent/`、harness 或 starmind。

新增可运行的 `mode="fixed"`：同池、同实际卡数，统一精简/截断与无经验内容的 padding，最终整块重计到共同目标。原 `mode="strict"` 保留为默认。固定模式的参数、审计、真实 provider 未知边界及运行命令见 `FIXED_PROTOCOL.md`。

## 接口

| API | 用途 |
| --- | --- |
| `make_record(record_id, version=1, **fields)` | 补齐结构、校验；未知观测保持 `None`，序列化为 `null` |
| `MemoryStore(success_only=False).add(record)` | 追加卡片；同 ID 版本必须从 1 连续增长；返回副本 |
| `store.snapshot()` | 生成不可变的题前输入；后续训练写入不改变它 |
| `store.freeze()` | 留出评测开始前封库；该实例永久拒绝新增和更新 |
| `snapshot.save(path)` / `Snapshot.load(path)` | 内容哈希校验；已有文件不得被不同快照覆盖 |
| `MemoryStore.from_snapshot(snapshot)` | 只读恢复；不会默默解除冻结 |
| `prepare_pool(snapshot, current_task_id=..., family=..., bottleneck=..., ...)` | 固定合格池；可选硬件、前提和额外来源 ID 排除 |
| `TokenCounter(tokenizer_id, callback)` | `callback(text) -> int`，固定分词器精确计数；注册口径与模型映射另行声明 |
| `FixedLengthProtocol(B, R, ...)` / `TokenizerBinding(...)` | 固定呈现/补齐合同；显式区分 test、registered 与已确认 model 映射 |
| `preflight_fixed_pool(pool, protocol=..., counter=...)` | 在选卡前对全池有序 k 张组合检查受保护头部容量 |
| `retrieve(pool, condition, token_budget=..., audit_path=..., ...)` | 生成候选注入及 `prepared` 审计；C3 另需 `seed` 和 C2 的 `reference` |
| `injection.require_ready()` | 取可发送文本；C3 不匹配时抛 `TokenMatchError` |
| `record_injection(injection, actual_text=..., request_id=...)` | 在模型请求边界记录实际发出的经验文本；文本不同则拒绝 |

从项目根目录使用 `from memory import ...`。持久化路径由调用方指定，父目录必须已经存在；审计使用独立 `.jsonl`，每个文件单写者。
本版不提供并发写入或训练库的可写恢复接口；卡片数据和发布快照可通过上述接口读取与校验。

```python
from memory import MemoryStore, TokenCounter, prepare_pool, retrieve, record_injection

def prepare_pair(store, task, exact_tokenizer, tokenizer_id, audit_path, budget, seed):
    # task 使用 benchmark 的规范 ID；exact_tokenizer.encode 不得加隐含特殊 token。
    snapshot = store.snapshot()  # 同一任务所有 episode 共用；留出前改用 store.freeze()
    pool = prepare_pool(snapshot, current_task_id=task["id"],
                        family=task["family"], bottleneck=task["bottleneck"],
                        hardware=task.get("hardware_filter"),
                        prerequisites=task.get("confirmed_prerequisites"),
                        excluded_task_ids=task.get("excluded_source_ids", []),
                        shape=task.get("shape"))
    counter = TokenCounter(tokenizer_id, lambda text: len(exact_tokenizer.encode(text)))
    options = dict(token_budget=budget, max_cards=3, counter=counter, audit_path=audit_path)
    c2 = retrieve(pool, "C2", **options)
    c3 = retrieve(pool, "C3", seed=seed, reference=c2, **options)
    return c2, c3

# 实际调用边界：先用 chosen.require_ready() 组装请求；请求确实发出后，
# record_injection(chosen, actual_text=请求中实际使用的经验片段, request_id=请求ID)
# 由模型适配器调用。不把 prepared 当成已发出，也不把 injected 当成模型采纳或受益。
```

## 记录与来源合同

结构见 `schema.py:TEMPLATE`。记录包含直接 `source_task_ids`、精确父卡 `lineage`（ID + version）、family、bottleneck 及 profiling/roofline 证据引用、hardware/software、shape 范围、代码 diff/摘要及哈希、正确性、eager/compile 性能及测量条件、profiling、适用前提、失败原因/教训、版本和 provenance。

- `None` 表示未知；`[]` 表示确认没有。初次提取且确认无父卡时填写 `lineage=[]`。来源或 lineage 不明、证据来源不明、来源并集为空：可存档，但不可检索。
- 来源并集包括直接来源、全部证据来源、所有父卡、该 ID 的所有旧版本。更新或通过 lineage 改名均不会丢失旧来源。`source_task_ids` 应包含所有实际影响该卡的任务，不能只填本轮新任务。
- 新卡 lineage 只能引用已存在的精确版本。未解析的引用、循环、跳版本、覆盖已有版本均拒绝。审计保存来源闭包、声明来源、lineage、记录哈希及版本。
- 瓶颈标签必须引用本卡中 `kind=profiling` 或 `roofline` 的证据。没有依据就留空。证据记录保留来源任务、URI、SHA256、kind 和摘要，缺失值仍为 null。
- `outcome=success` 要求 `correctness.passed is True`、`speedup_vs_eager > 1` 和正确性/性能证据引用。其余已判定失败用 `failure`；未测/未判定用 null，不进入合格池。compile 成绩另存，不据 eager 成功推定 compile 成功。
- 库检查结构及引用，不读取证据文件验证实测真假，也不代替 harness 的正确性合同或 Verifier 的独立复核。URI/hash 是否对应真实测量由可信提取/评测入口负责。

## C0–C3 与 token 账

本节描述原 strict 模式。fixed 模式的选卡不按长度跳卡，C3与C2同实际卡数，并补齐到预注册 B；详见 `FIXED_PROTOCOL.md`。

所有条件先排除当前任务及混合来源含当前任务的卡。可选 `excluded_task_ids` 额外排除别名/留出来源。
硬件过滤为请求字段的精确匹配；启用前提过滤时，卡片前提必须已知且是调用方确认前提的子集。`None` 不启用该过滤，空前提列表表示未确认任何额外前提。

- C0：文本恒为空，注入 token 数为 0。
- C1：只选成功记录；独立建立 C1 库可用 `success_only=True`，从写入端拒绝负例。
- C2：成功和失败均可选；规则分数为 family 相同 +2、bottleneck 相同 +1，零分不注入；同分按 ID/version 排序。按整卡尝试装入预算，超限跳过，不截断。
- C3：强制引用同一冻结合格池的 C2 回执；同一 query/snapshot/pool、tokenizer 标识、预算及卡片上限。先对**整个合格池**按 seed 生成伪随机排列，再按整卡装入 C2 的实际 token 数上限，不按相关性筛选。算法版本和 seed 入账；排列由 SHA256 定义，不依赖插入顺序或 Python hash seed。

“合格池”是防泄漏、结果状态、硬件/前提过滤后的集合，**不是 C2 已选中的卡片子集**。family/bottleneck 只用于 C1/C2 的排序和零分排除。

精确计数对象为 `render_cards` 返回的完整经验片段，含包装、分隔符及全部 JSON；不把各卡 token 相加。拒绝缺失/非法计数器，不回退字符数估算。tokenizer 标识应含模型、分词器版本和特殊 token 配置。

C3 `token_match.matched` 仅在实际计数相等时为 true。若整卡随机选择没有精确匹配，保存候选文本、候选 token 数、目标数及失败原因；`ready=False`、可发文本为空，`require_ready`/`record_injection` 均拒绝。只说明该 seed 的该次选择未匹配，**不声称不存在其他匹配**。不填充、不截断、不换 seed 重试、不拿 C2 文本替代。C2 为零时 C3 明确匹配零，不能解读为经验迁移收益。

此 token 数不是完整模型请求的计费 usage；请求外部包装和分词边界需适配器按统一合同处理。实际 provider usage/成本仍由 harness 记账。

## 审计与冻结

每次有效检索写一条 `prepared` JSONL：query、排除原因、整个合格池、候选顺序、所选 ID/版本/来源、snapshot/pool 哈希、库/渲染/规则/随机算法版本、seed、精确 token 账、C2 回执及完整准备文本。
实际发送另记 `injected`、请求 ID、实际来源及 token 数和文本哈希。记录失败会抛异常，不能静默继续。准备失败、未发送、实际发送彼此区分；实际发送不等于模型使用。

留出开始前必须 `freeze()`；评测仅持有该快照，审计文件在库外单独追加。可变训练 store 仅在题后写新版本，当前题只用题前 snapshot。不提供解冻入口，不允许改写固定 snapshot 文件。这里是 API/文件完整性保证，不是针对任意 Python 代码或外部篡改的隔离机制。

## 测试与交接

在 `yjx_kernel` 根目录执行：`python -B -m memory.run_tests`。
输出 `memory/test_results.txt` 和 `memory/test_results.json`；后者含命令、Python、时间、源码哈希、测试数、失败数和实际可获取的 git commit（不可获取为 null）。

53 项 unittest 已通过（34 项原模式 + 19 项固定模式）；测试使用明确标注的合成卡片和测试专用 tokenizer，不是 GPU 性能结果或真实模型 token 验证。`python -B -m memory.fixed_demo` 提供可跑 CPU 演示。未调用付费 LLM/GPU，未完成 agent 集成；独立 Verifier 已认可固定模式设计，正在复核实现。
跨顺序同池构建和 shape 泄漏策略尚未擅自定案，见 `UPSTREAM_NOTES.md`，由 Lead/Verifier 固化实验合同后接入。
pi / ChatCompletion 桥的交接合同见 `BACKEND_INTERFACE.md`；仅发送已准备的经验片段，快照及审计保留在控制程序侧。
