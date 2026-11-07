# 队友基准、范围差异与待确认事项

2026-11-08 通过 SSH 只读检查了以下 starmind 当前工作区文件；HEAD 为 `e09fc766c2177445ae6190a4cda01f3c342b535a`。
工作区内容以实际读取的 SHA256 为准，不能用 HEAD 代替未提交文件的身份。本轮未复制上游源码；本库独立实现，借鉴卡片版本、绑定输入和固定快照的约定。

| 原路径 | 实际文件 SHA256 |
| --- | --- |
| `/data/weiruiyang2024/starmind/baseline/experience/schema.py` | `184d15ac2ef68dc4794c0ed1ddcc040a1fee0ae67a7b94a4478da10bf6a1cae9` |
| `/data/weiruiyang2024/starmind/baseline/experience/__init__.py` | `108c068deb0fb17dd126519c7c94ace6038565687c100d29ad8d36ac7ba44b17` |
| `/data/weiruiyang2024/starmind/docs/经验机制/接入流程.md` | `07f5753a37b95966d34d1c70e68ed29649f1c6b249798f75381758ccfa05f686` |

可复核命令：

```text
ssh MyProject 'git -C /data/weiruiyang2024/starmind rev-parse HEAD'
ssh MyProject 'sha256sum /data/weiruiyang2024/starmind/baseline/experience/schema.py /data/weiruiyang2024/starmind/baseline/experience/__init__.py /data/weiruiyang2024/starmind/docs/经验机制/接入流程.md'
```

本地旧 `../snapshot_all.txt` 的 `baseline/experience/` 段也已读；它只是初始参考，当前核对以以上实际文件为准。没有写入 starmind。

## 保持一致与明确扩展

- 队友 `Learning.bind` 绑定当前题的 `input_snapshot.json`，`Learning.finish` 题后发布；接入说明 §2 明确同题多个 episode 使用同一输入快照。本库 `snapshot()` / `freeze()` 保持这一边界。
- 接入说明 §4 区分“正文加载、Agent 自述、实际执行和收益”。本库同样区分 `prepared` 和请求边界的 `injected`，两者都不是收益证明。
- 队友 `schema.py:BODY_FIELDS` 是 `title/summary/action/conditions/observations` 五字段正文，来源及版本在后台。本轮用户要求显式 family、bottleneck 证据、硬件、shape、测量和 provenance，因此本库扩展为独立结构化 record；不是其五字段 JSON 的即插即用替换，不猜测地自动迁移旧观察为实测字段。
- 队友接入说明使用 `list_notes` / `load_notes` 按需读卡；本库提供受预算控制的准备片段和实际注入回执。模型接口尚待 Lead 通知，不提前改 `agent/`，也没有声称替换该工具链已完成。
- 旧测量条件保留原值与来源；不因本轮要求 warmup>=10 等就替换旧记录的条件。不同合同的性能不能未经重测混算。本轮没有产生需要合并的 GPU 结果。

以上属于本轮范围/接口扩展，**不是已证实的队友错误**。本轮没有发现并复现可提交的队友错误。若以后确认错误，应将原路径、版本/哈希、复现证据、影响、修正理由、复核状态及重跑范围交 Lead 写入 `docs/队友差异与纠错.md`，修正仍仅在 yjx_kernel。本角色只写 `memory/`，不越权更新该协作文档。

## 尚待实验合同确认的建议（未自动应用）

1. **跨顺序 C2/C3 同池**：建议每个 `order_id × prefix_k × target_task_id` 固定一份输入快照，C2/C3 对同一哈希创建同一合格池，再分别规则/随机检索。快照只能来自该顺序中已完成的前缀，不能合并另一顺序中已经见过当前任务的未来经验。保存任务顺序、前缀、来源生产条件和库版本。
2. **由谁生产共享库**：可由一个明确的生产流程提供两组共同快照，或按已确认合同由 C2 题后产出供两组消费。后者有 C2 生产轨迹偏向，必须披露。若 C2/C3 各自独立累积而同一前缀快照不同，已不是“同一经验池”的检索对照，库会拒绝将它们配对。生产方案需 Lead/Verifier 定案，库不暗中决定。
3. **shape 留出**：保持稳定的原始任务 ID，不能靠改文件名规避排除。若新 shape 用新的任务 ID，协议需明确是否把原始任务/别名加入 `excluded_task_ids`，以及要衡量同算子泛化还是跨任务迁移。本库强制排除当前规范 ID及其混合来源；`shape` 只进审计，不默认增加或解除 shape 过滤，不把未知 shape 范围推定为适用。
4. **匹配失败处理**：用户2026-11-08已授权新增固定长度呈现，现已实现 `mode="fixed"`，协议见 `FIXED_PROTOCOL.md`，原 strict 保留。共同呈现、截断、padding 与 tokenizer 口径须预注册；协议错误不能当作 kernel 失败计入 speedup=1。变更合同需对所有受影响条件重跑，不能事后挑 seed、丢失败或把近似匹配记成精确匹配。Verifier 已认可设计，实际实现复核独立记录。

这些建议不改变 C0/C2/C3、至少三个任务顺序、冻结留出及消融要求。库的本轮单元测试不满足任何真实实验完成线。
