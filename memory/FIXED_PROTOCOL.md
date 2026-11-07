# 固定长度注入协议 v1（memory 0.2.0）

用户 2026-11-08 授权增加此模式，以解决原 strict 整卡精确匹配的可运行性问题。Verifier 已在协作消息中认可设计；实际实现复核以 `reviews/` 的报告为准，不能用设计认可替代代码复核。

代码：`fixed_length.py`；入口：`retrieve(..., mode="fixed", protocol=..., tokenizer_binding=...)`。
默认仍是 `mode="strict"`，原有 34 项测试保留。两种呈现合同不能混作同一实验条件。

## 运行与证据

在 `yjx_kernel` 根目录运行：

```text
python -B -m memory.run_tests
python -B -m memory.fixed_demo
```

当前 53 项 unittest 通过；`test_results.json/.txt` 保存命令、时间、源码哈希及结果。
另已用稳定源码执行 Verifier 编写的 `python -B reviews/test_c3_fixed_review.py`，10/10通过；AgentDev本次重跑输出保存在 `memory/verifier_suite_recheck.txt`，含前后源码哈希和UTC时间。此处区分“独立编写的测试”与“由Verifier亲自完成的最终验收”，不把AgentDev重跑冒称独立验收；最终意见仍以Verifier报告为准。
CPU 演示输出 `memory/fixed_demo_artifacts/<源码哈希前缀>/`：事前固定的 `registration.json`、`protocol.json`、不可变 `snapshot.json`、全池头部容量检查 `preflight.json`、完整 `receipts.json`、`audit.jsonl` 和 `summary.json`。`fixed_demo_artifacts/latest.json` 指向本次结果；旧版演示证据保留，不覆盖为新版结果。

演示使用**测试专用 UTF-8 字节符号分词器**，B=4096、R=3000、最多2张卡、seed=17。C2/C3 均实得4096个测试 token，未调用模型/GPU；`provider_input_token_equality_verified=false`。该 seed 恰好选中与 C2 相同的两张卡、顺序不同；C3 允许随机抽中相关卡，不为演示差异而换 seed。不同卡长、不同集合、非可加计数由测试中的固定 seed 集合覆盖。

## 预注册参数与选卡

正式运行前固定并存档以下内容：任务顺序/前缀库生产合同、模型与共同提示包装、tokenizer ID/版本/来源及适用口径、每个 `order × prefix × target` 的 seed、`max_cards`、外层 `token_budget`，以及 `FixedLengthProtocol` 的全部参数。
`protocol.save(path)` 生成含内容哈希的固定参数文件，不能用不同配置覆盖。seed 与外层参数应同时写入 Runner 的固定运行清单；CPU 演示展示了这个步骤。

`FixedLengthProtocol` 参数：B=`target_tokens`，R=`content_token_budget`，`max_field_chars`（默认512），`truncation_step_chars`（默认8），padding 字母表/次序，重复次数上限8192及试探次数上限25000。要求 `0<R<=B<=token_budget`。这些不是按候选内容逐次更改的参数。

1. 用同一任务前快照、相同来源闭包排除和相同硬件/前提过滤构建唯一合格池。C2/C3 的 pool/snapshot/query/协议/tokenizer/预算/卡数上限必须完全相同。
2. C2 按已有 family(+2)、bottleneck(+1) 规则排序，取相关性非零的前 `k=min(max_cards,相关卡数)` 张。选卡不查看文本长度，不跳过长卡。
3. C3 用预注册 seed 生成一次全池 SHA256 伪随机排列，直接取前 **k** 张。同池、同实际卡数，不按相似度重抽，不要求与 C2 卡片不同，也不借用 C2 正文。C3 只读取配对回执中的合同、k、目标和身份以验证配对。
4. C2 没有相关选择时，配对 C3 也不选卡、不包装、不补齐，实际注入均为0。C0始终0。C1仍仅选成功记录，也可采用相同固定呈现协议。

## 相同确定性 renderer

呈现为明确的 `<experience>` JSON 区和 `<padding content="none">` 区。统一说明正文字段可能截断、不得推断被省略文字、padding 不含经验内容；说明本身纳入 token 账。

完整保留每张卡的 ID/version、来源任务闭包、family、bottleneck、outcome、正确性标记，以及如下受保护字段：

- `prerequisites`：全部必要前提；
- `hardware`：硬件及软件约束；
- `shape_scope`：包括结构化范围和说明；
- `performance.measurement_conditions`：原测量条件，不补填未知值。

上述字段本版全部受保护，不单独截短描述性文字。可读的数字性能不注入，完整实测字段与证据仍存原卡/审计；不得把被截短的文字当成新增教训或额外测量。

可截断的字段按固定优先级为：失败教训、失败原因、代码改动摘要、profiling 摘要、代码 patch。按“字段优先、卡片顺序其次”填入；原文为 null 仍呈现 null。
对每个非 null 字段，先取 `min(原文Unicode码点数,max_field_chars)`，若完整包装超过 R，再依次减去固定步长，最后检查长度0。每个候选前缀都重数整个无 padding 包装，不假设 BPE 计数单调，也不按卡片相似度改变截断方式。
截断只在 Python Unicode 字符边界切分，不产生无效 UTF-8；不保证组合字符/字形不被拆分。呈现中显式 `truncated=true`，审计保留完整原文、保留文本、长度及触发原因。

R 计入受保护头部、字段标记、统一说明以及空 padding 区的包装开销。R 不是单独将各卡 token 数相加所得的限额。

## 头部容量检查与配置错误

`preflight_fixed_pool(pool, protocol=..., counter=..., max_cards=...)` 在选 seed 前枚举该合格池全部有序 k 张组合，整块计数受保护头部，返回最大值及 `all_headers_fit`。小池默认最多枚举20000种；超限明确报错，不能用部分抽样声称已经覆盖。
`max_permutations` 仅为本版容量证明的计算上限，不是允许的经验库容量上限；超限表示尚未提供全池容量证明，不能偷偷删卡、缩池、改变 max_cards 或筛掉 C2 已选卡来迎合检查。

应在正式运行前选定可覆盖池的 B/R，并在每个冻结前缀池再次检查；这不改变所选卡。未来出现超限时记录 `protocol_error / 未运行`，不能把该问题当 kernel 失败用 speedup=1 来补足 C3 任务数。若更改 B/R、保护字段或呈现协议，生成新版本，重跑所有受影响条件，不只重跑一个不利 seed。
检查仅证明头部容量，不证明任意计数函数都能表达 B；每次实际补齐仍须独立验证。

## 无经验内容的 padding 与整块重计

固定默认原子依次为 `" ."`, `" "`, `"\n"`, `"\t"`, `"~"`，固定尾字符依次为 `""`, `"."`, `" "`, `"\n"`, `"~"`。允许字符仅为空白/标点 `空格、tab、换行、.、~、_、-`；禁止把任务信息、C2 正文或教训放进 padding。

搜索顺序也固定：先测空 padding；再对原子/尾字符按固定次序测0、16、32次重复（受重复上限约束），用已测的整块计数差估算试探位置，按固定偏移 `0,+1,-1,+2,-2,+3,-3,+4,-4,+8,-8` 尝试；还未命中则依次枚举重复次数、原子、尾字符。估算只决定试探顺序，**任何成功都必须由完整包装重计数确认**。

不重抽卡、不替换 seed、不改 B；到达确定性搜索上限仍无法命中则记录配置/计数器兼容性错误，不能返回近似匹配。并非任意 callback 都可表达任意目标（例如只返回偶数的 callback 无法命中奇数 B），对此不会伪报成功。

最后再次独立计数完整文本，必须满足 `C2=C3=B`。padding 审计同时保存：原文、所用原子/次数/尾字符、试探次数、空 padding 整块计数、padding 单独计数、实际整块增量 `B-T_empty`、二者边界合并差及增量占B比例。
**单独 padding token 数不一定等于整块增量。** padding 比例可解释两组有效经验量的差异，但等长不意味着有效信息量相同，更不保证占位符对模型行为完全没有影响。

## 注册分词器与真实 provider 是两个口径

用户提供的新证据：服务器 `tiktoken==0.14.0` 对 `encoding_for_model('gpt-6.1-sol')` 抛 KeyError。此处保留为用户提供的查证结果，本模块未重复调用模型、未自行声称获得新映射。
不能据此把 `o200k_base` 或其他编码称为已验证的 gpt-6.1-sol 分词器。
精确计数 callback 应是固定、确定性的本地分词函数；不能把本模块的多次 padding 试探直接接成 provider 请求。真实 usage 校准由 Lead 在外部单独记账执行。

`TokenizerBinding` 显式区分：

| kind | 可证明的范围 | 检查接口 |
| --- | --- | --- |
| `test` | 合成 CPU 合同测试 | `require_ready()`；不得通过正式口径检查 |
| `unverified` | callback 完成精确计数，但来源/注册尚未确认 | `require_ready()`；不声称模型匹配 |
| `registered` | 预注册、已记录版本和来源的 tokenizer 下精确相等；provider 映射未知 | `require_registered_ready(tokenizer_id)` |
| `model` | 调用方提供已确认模型映射的证据、模型ID和分词版本 | `require_model_ready(model_id)` |

`model` 是可信控制程序提交的映射证据声明，本库不会仅凭字符串自动查证其真实性，须由 Lead/Verifier 审核。`registered` 必须记录 `tokenizer_revision` 和 `tokenizer_source`；不知道模型映射时保持 `mapping_evidence=null`、`model_match_verified=false`。

即使使用预注册 `o200k_base`，也只能报告“**按该预注册 tokenizer 精确等长**”。是否采用这种替代口径须写入正式实验合同，不把用户的实际注入 token 相同要求默默降级为代理指标。`production_ready` 专指模型映射声明通过；`registered_counter_ready` 是单独的代理口径检查，不证明 provider 一致。

provider 完整请求的 input token 数仍独立记录为未知；回执中的 `provider_input_token_count=null`、`provider_input_token_equality_verified=false`，不因本地匹配成功而填数字。

可由 Lead 在相同模型/参数/完整包装、同一基础消息、同一工具清单下获取真实 `T_base/T_C2/T_C3`，检查输入 token 增量 `T_C2-T_base` 与 `T_C3-T_base`。记录原始请求哈希、usage、缓存字段和完整环境；不要从 input 中扣除 cached_input，缺失 usage 保持 null。需要确认 CLI 没有增加不同的隐藏上下文，并用重复基础请求检查稳定性。
这种观测可校准具体包装下的差异，**不能据几次相等反推整个模型到 tokenizer 的映射**。若不相等，如实报告并冻结新的校准方案后重跑配对条件；不事后调整有利 seed。本模块不发起这些请求。

## 最小对接

```python
from memory import FixedLengthProtocol, TokenizerBinding, TokenCounter, retrieve

protocol = FixedLengthProtocol(target_tokens=2048, content_token_budget=1536)
# 数值仅为API写法；正式值须用真实池/已选计数器预检后预注册。
binding = TokenizerBinding(kind="registered", model_id="gpt-6.1-sol",
                           tokenizer_revision=chosen_tokenizer_version,
                           tokenizer_source=chosen_tokenizer_source)
counter = TokenCounter(chosen_tokenizer_id, exact_count_callback)
options = dict(mode="fixed", protocol=protocol, tokenizer_binding=binding,
               counter=counter, token_budget=2048, max_cards=2, audit_path=audit_path)
c2 = retrieve(pool, "C2", **options)
c3 = retrieve(pool, "C3", seed=preregistered_seed, reference=c2, **options)
text = c3.require_registered_ready(chosen_tokenizer_id)
# 此时只证明注册口径。若正式合同要求真实模型口径，改用require_model_ready并提供映射证据。
```

Backend 仍只发送 `text`；实际请求边界用 `record_injection` 关联。注册记录/全池/原始审计不发送给 Coding Agent。
采用 fixed 后至少重跑受影响的 C1/C2/C3；若共同模型、预算或提示包装也改变，C0 受影响范围由 Lead/Verifier 一并明确。现有 strict 结果与 fixed 结果分开标记，不混算。
