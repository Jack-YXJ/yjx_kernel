# 第一轮实现复核与整改建议

最新收尾状态见 CURRENT_STATUS.md 和 cpu-review-latest.json：03:24独立合同CPU 15/15通过，固定C3另有10/10通过；I01/I02/I03的所列CPU缺陷与旧指纹加载问题已关闭，完整GPU合同未认证。下文失败记录保留历史及修正依据。

2026-11-08；独立 Verifier。仅写reviews；没有修改其他角色实现。

**CPU独立检查15项：11通过、4失败、0错误；并非实验通过。** 实际命令、结果和受测源码哈希见 `reviews/cpu-review-results.json`，可复现脚本为 `reviews/test_contract_review.py`。四个失败对应三个问题类别；后续源码改变时，以受测哈希区分，不能把旧失败或旧通过直接套到新版本。

## 应先修复的具体问题

| 编号/优先级 | 文件与证据 | 影响、修正建议及复核要求 |
| --- | --- | --- |
| I01 / P1 | `harness/metrics.py:19–24` 将任何缺失/无效ratio或非true的valid转换为1；受测SHA256 `344fdb43fbace1345affaf37a9e8c1ddca4846b5dbb137caf31b1c380d211d00`。独立用例 `valid=True, speedup=None` 和 `status=pending` 均未被拒绝 | 把缺失测量、未运行任务伪装成已测失败，污染分母和GM。明确可聚合的已尝试任务终态与失败原因；仅已确认候选失败适用speedup=1。缺失有效测量应报错或单列coverage/缺失，未运行不填成绩。不要仅在调用者约定“不传缺失”而让结果函数静默补数 |
| I02 / P2 | 同文件`:37` 在n=0时输出各fast_p=0，而同一次返回的成功率和GM为null。`test_empty_fast_p_is_missing_not_zero`实际失败 | 无样本不能称“通过率0”；改为null/未定义，展示任务数0。不要把null补成0后画学习曲线 |
| I03 / P1 | `harness/static_check.py:82–83`（受测SHA256 `bb169a3774e799945499d06da8eaa1e0e8b57872b45e369594fb78895c9cffe3`）把任何名为min/max的非tl调用标为tensor_fallback/reject。CPU反例：`def launch_width(n: int): return min(max(n,1),1024)` | 纯整数tile/shape计算被误报为目标算子回退，且`:125–129`不允许review覆盖reject。区分确认的torch/tensor计算与Python标量内建函数；不能确定类型的调用列review，不能只靠leaf名称下已知作弊结论。03:04已见static_check哈希变化，尚未在本文件初版追认修好 |
| I04 / P1 冻结阻断 | `harness/contract.json:12`候选max-of-two而基线one；03:04的`harness/evaluate.py:179–205`仍存在 | 详见`reviews/freeze-review.md`。接受预指定primary+独立复测，或三方相同进程数/聚合；不可看结果后选规则。新旧合同隔离，记录受影响重算/补测/重跑范围 |

`harness/evaluate.py` 初读版第109–113行预设speedup=1，第187–189行将所有异常写入failure；这让“设施失败/缺元数据/未完成”与“候选实际失败”更容易被I01混合。03:04已出现新版本，交由Harness在同一次修正中保证状态和指标一致，不以旧行号推定新版本仍未改。

## 部分已验证，但不能过度声称

- 来源闭包：直接A、A+B、证据源A、祖先源A、旧版本源A均在当前A查询排除；未知/空来源排除。冻结后add拒绝，重新打开冻结快照仍不可写；返回的字典修改不改变快照。以上是独立CPU夹具验证，不证明尚未接线的agent没有旁路。
- C3现实现会检查同pool/snapshot/tokenizer预算；不等长时拒绝注入，未静默使用C2正文。使用的是明确标注的字符计数测试夹具，**不证明实际模型token精确**。
- 但`memory/retrieval.py:246–276`只在整卡随机结果恰好等长时ready，正式卡片长短不同会频繁阻塞。拒绝错误配对是安全行为，却不等于已实现可用C3。固定目标、确定性截断和中性padding均可接受，不是额外禁令；见后续C3协议复核。
- 失败按1的GM与fast_p分开、正确但变慢保留0.5、成功为0时单位成本为null，已通过对应CPU夹具。不能因此忽略I01/I02的缺失输入问题。
- 预算仅独立检查了Price最大费用算术和向上取整；没有替Harness认证SQLite并发、崩溃续跑、真实usage收费或历史余额。正式付费前仍需共享预留账本和模型适配器无隐式重试的证据。
- 已静态读`harness/worker.py`与`evaluate.py`：可见独立候选进程、输入重写、trace、dtype/NaN、10/100计时和compile路径；没有执行这些路径。源码存在不等于真实GPU已通过。

三份上游候选的源码/封存/晋升/测量绑定已另行独立核验，见 `reviews/fallback-review.md`。目前没有正向GPU速度、迁移效果或完整防作弊结论获认证。

## F02修复复核与环境证据范围

F02 **当前源码已静态修复**。`scripts/inspect_environment.py` SHA256 `3424684f08c3abeab35d24ff34865bedcbed3064c00e01987c082fe71ff746e1`：已删除describe_models、pi-models.json读取和apiKey访问；第36行只检查环境变量bool，第56–59行读取experiment/upstream配置。没有重新执行探测，不追认旧日志的秘密安全性；本次未读取密钥。

`docs/01_环境与选型.md:9`记录旧做法及修正，SHA256 `91282a47ce76f7d78e3ec1b7f1779099b00d875a90cb4fc33e98528f38e1862c`。建议表述严格区分“未专门读取密钥文件”和“旧探测曾解析可能包含凭据字段的模型配置”，避免只写前者让人误以为旧路径从未接触该配置。

已只读检查以下日志：

| 日志/版本 | 可以支持的事实 | 不能支持的结论 |
| --- | --- | --- |
| `logs/torch-environment.json`，SHA256 `b9dfeb6945574cffe6e4e9d30bad04ced2785e8de256f991d4b896892c01a061` | 日志明确标记environment smoke；记录A30、torch2.9.1+cu128、Triton3.5.1、warmup10、100计时样本、中位数0.08499199897050858ms、compile数值检查通过 | 不是KernelBench、不是两题pilot、不是候选加速；Verifier没有重复GPU执行 |
| `logs/codex-channel-proxy-check.jsonl`，SHA256 `ed93defdbeceafc4615f821f8ece70b771e63df56bc7d088967817917ffe8bab` | `turn.completed`记录input17799、cached_input12800、output9、reasoning0 | 不由此推定已固定正式模型、真实美元为0或项目pilot成本；缓存token是否包含在input中应按通道语义，不重复相加 |
| `logs/codex-fixed-model-check.jsonl`，SHA256 `88944436978804caba413bfc90342a90f5885ab841c583789b2207c6a72535d2` | error/turn.failed明确日期版gpt-5.4-2026-03-05在该ChatGPT通道不支持；该日志usage缺失 | 不推定用户最新gpt-6.1-sol pin也失败；不同模型/时间的通道检查分开，不把缺usage当已核实免费 |

用户后续明确报告gpt-6.1-sol官方订阅CLI显式pin成功；这一新事实可供接线选择，正式比较仍须保留该次命令/usage和所有条件的相同模型参数。旧日期版拒绝日志不是对新模型的反证。Verifier不发模型调用。

所有整改通过各角色原有分工推进；本报告没有更改其他角色代码。未修项、证据缺口与正常合同差异分列，不为追求“全绿”降低测试断言或硬要求。

## 03:09 CPU重查与后续状态

实际命令仍为 `C:/Users/LanTF/miniconda3/python.exe -B reviews/test_contract_review.py`，cwd为项目根；UTC 2026-11-07T19:09:41.947731至19:09:42.000737，退出码1。**15项：11通过、3失败、1错误。** 原始本次stdout工具记录`194431`；结构化摘要见`reviews/cpu-review-recheck.json`。受测源码运行前后哈希相同，排除本次运行中途文件变化。

- I01部分修复：`valid=True`却缺有效ratio现在输出 `complete=false`、缺失计数和null指标，独立测试通过。测试接受“明确报错”或“明确缺失且不评分”两种合法实现，未把最初偏好的异常API升级成硬要求。
- I01仍未关闭：`status=pending`没有被现有缺失状态列表识别，仍得到 `measured_tasks=1,complete=true,GM=1,success_rate=0`。建议对白名单终态评分，其余拒绝或明确缺失；同样要涵盖C3协议错误、运行中、身份不明，而不是只再增加一个字符串。
- I02、I03继续复现，最新相关行是 `metrics.py:46` 与 `static_check.py:95–96`。测试失败不证明真实GPU实验已经被这些问题污染；目前没有本轮正式结果供此判断。
- I04聚合修改已静态认可；rc2固定第二个新进程作为primary，无单边max。但默认合同加载因冻结canonical hash未同步报EvidenceError，详见`reviews/freeze-review.md`。不得绕过指纹门控宣称定稿。
- smoke日志的100个样本已独立重新计算中位数，得到0.08499199897050858ms，与记录完全一致（工具记录`02b56f`）；这只是日志算术一致性，不是重新运行GPU，也不是KernelBench成绩。
- C3固定长度方案已与AgentDev直接沟通并认可，见`reviews/c3-fixed-protocol-review.md`；待新实现实际交付后独立测试。现有strict模式的通过不能替新fixed模式背书。
