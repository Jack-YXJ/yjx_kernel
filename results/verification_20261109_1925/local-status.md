# 当前进展

## 2026-11-09 19:25 Perth｜远端结果核查

- 通过 SSH 重新核对服务器：正式矩阵 50 项完成，7 项中断或用量未结清；下方 2026-11-08 的“P24 批次运行中”是历史状态。旧 CSV 漏记了后来终止的 4 个 P24 任务，不能把它们当作正在运行或自动重放。
- 50 项的保存张量在服务器 CPU 上按原合同复核，2,000 组比较通过；详细范围及逐任务结果见 `docs/远端核查_20261109.md` 和 `results/remote-tensor-recheck-20261109.json`。此项不是新的 GPU 重跑。
- 当前正式矩阵已知 5,650,899 tokens、322 次已结算调用，另有 7 次未知用量；美元成本无法分摊。训练 C2/C3 的 12 个配对注入文本相同，不能证明检索策略收益。
- `EXPERIMENT_REPORT.md` 已按证据修正；原稿保留在 `docs/EXPERIMENT_REPORT_20261108_原稿.md`。本次记录核查见 `results/remote-verification-20261109.json`。
- 核查成果副本保存在远端 `results/verification_20261109_1925/`，清单与文件哈希已核对；该目录不覆盖原实验工件。

## 当前P24批次运行期间｜成本明细已核账，下一批C3与容量消融准备完成

- scripts/summarize_usage.py逐条核对receipt ID跨任务唯一、输入+输出=总token、账本总和，生成results/task-usage.csv与usage-summary.json。训练C0=4任务/24调用/410418token；C1/C2/C3各12任务72调用，token分别1253363/1248740/1246472。美元仍null，3次旧中断未知独立列出，不归零。
- 下一批scripts/p24-c3-and-capacity-20261108.json已准备未启动：三组P24-C3及A/P49/k1容量消融；须当前批次终态、配对receipt和不存在目标目录核验后执行。当前桥33304/session64320仍活跃，四job已实时验证，不并发新桥。

## 2026-11-08 12:11 Perth｜50任务完成，剩余P24条件已启动

- A/B/C P49-C3与B P24-C1均completed，eager比分别1.187140/1.177407/1.192835/0.417638；实耗113413/115339/113833/106579 token。正式完成数50，另3条未知用量中断不算完成。
- scripts/recheck_saved_outputs.py在服务器CPU重读49个当时已完成任务的原始张量：1960组candidate/compile与eager比较全部通过，含18case合同覆盖和计时后输出。报告reviews/matrix-saved-output-recheck.json；不称新GPU复测或独立审计，第50个任务需后续纳入。
- 上一批桥session57594已终止；检查新目标目录不存在、GPU0–3空闲和18723无监听后，启动A/B/C P24-C2及C P24-C1，manifest scripts/heldout-p24-remaining-20261108.json，截止15:00。新桥PID33304，隧道53004，session64320；远端wrapper3299372/3299458/3299548/3299637已运行。
- 后续待这四题结束再运行对应P24-C3及12项容量消融。当前不重复执行已完成训练，原3条P49-C1未知账本保持隔离；六库仍按原冻结协议使用。

## 当前留出批次运行期间｜训练配对统计与可复现图表已落盘

- scripts/compare_matrix_pairs.py对已完成同任务/同合同进行配对：训练C1/C0、C2/C0、C3/C2各12对；12个训练C2/C3注入文本全部相同，不能识别相关检索优势。3个非空C2/C0配对的eager比值约0.997826/0.989969/0.992498，不作显著负迁移断言。
- 已生成results/condition-pairs.json、CSV及figs/training-c2-vs-c0.png/SVG/provenance；图已目视检查无裁切，包含全部12对、空/非空区分和方法限制。绘图库仅装在项目.cache/plot-deps，不修改队友或全局环境。
- 下一批scripts/heldout-p24-remaining-20261108.json已准备未启动（A/B/C P24-C2与C P24-C1）；当前四job仍remote_job确认存活，46任务完成。不要为催进度启动第二模型桥。

## 当前批次等待期间｜46任务原始工件复核完成，剩余任务身份清单已生成

- scripts/audit_matrix_artifacts.py已在服务器实际审计46个completed任务：候选源码及harness证据hash、contract hash、输出.pt与trace文件hash、18case记录、两个独立launcher、100样本中位数、速度比重算、结算token总和均未发现不一致。报告reviews/matrix-artifact-audit.json，明确是主控机械验证而非独立审查/数值重跑。
- scripts/plan_remaining_matrix.py根据实际目录与result生成results/remaining-matrix-plan.json：30个留出/容量任务中4完成、4运行、3原中断、19未发起；其中16个当前无未完成配对依赖。该工具只生成清单，不启动任务，也不会把失败项当已完成跳过。
- A/B/C P49-C3与B P24-C1四job仍已核实process_live，未重复启动，stderr无新增。下批优先C P24-C1和A/B/C P24-C2，再消费C3配对与容量消融；原3条未知P49-C1继续隔离。

## 本轮经验覆盖审计｜关键机制缺口已证实，当前配对批次仍运行

- scripts/audit_memory_coverage.py已在服务器实际运行：47份非C0任务现有收据的来源闭包、本地token、快照与配对检查未报不匹配（机械验证，非独立审计）；报告results/memory-coverage-audit.json已下载。
- 六个冻结库各仅2张成功卡，失败卡总数0，实际失败卡注入0；15份已准备C3配对中14份与C2同卡、9份零注入。样本含运行中任务，不能当完成效果比较数。matrix-v1不能支持失败经验增益，且大多数相关/随机对照没有形成不同处理。
- REPORT已显式披露局限；新增docs/supplemental-experience-preregistration.md为第二正交消融与机制补充的草案，尚未执行，不改变matrix-v1冻结库或检索规则，不把草案算完成。
- 当前A/B/C P49-C3与B P24-C1均已通过remote_job实时process_live核验，正式completed仍46；维持唯一模型桥57988/session57594，不重复启动。

## 2026-11-08 11:52 Perth｜46任务完成，下一批真实配对对照已启动

- 恢复批次四题全部completed且候选证据校验通过：A/B/C P49-C2 eager比1.178796/1.196027/1.187317，用量112395/113390/112457；A P24-C1 eager比0.426862，用量106302，正确但更慢。正式completed为46，另3条中断仍缺失/未知，不能称49任务完成。
- 三个P49-C2配对receipt已从远端核对条件、order、完成预算、snapshot哈希和来源排除，均1536本地token。确认下一批目录不存在、GPU空闲和旧桥退出后，已启动A/B/C P49-C3及B P24-C1；没有重放原未知P49-C1请求。
- 当前桥PID57988、隧道26504、exec session57594；新wrapper3268591/3268679/3268801/3268890，job为held-pair-[abc]-c3-p49与held-new-b-c1-p24。manifest scripts/heldout-paired-next-20261108.json，截止15:00。
- 分层汇总scripts/summarize_matrix.py已同步且生成results/matrix-summary.json；训练/留出/容量分开，缺项组完整指标保持null。后续完成其余P24对照和容量消融，旧3条未知账本仍需单独解决。

## 新目标恢复后的执行检查点

- 新长期目标已active，旧的paused说明仅属历史；遵循新目标继续补齐交付，不重跑已完成训练。上一轮重写目标形成了持久约束，本轮已核实实际进程并推进分析产物。
- 新增scripts/summarize_matrix.py，按训练/留出/容量消融分层核对72任务，缺失组不发布完整成功率或单位成功成本，未知美元保持null。生成results/matrix-summary.json并验证计划数和缺失门禁。
- 恢复后P49/C2的Order_A与B已确认完成，eager速度比分别1.178796/1.196027，实耗112395/113390 token；最新汇总44条completed（其余新任务随后终态以原始结果为准）。旧3条未知用量中断仍保留，不能因有局部正确候选而计为任务完成。
- 下一批配对manifest已准备scripts/heldout-paired-next-20261108.json，尚未启动：A/B/C P49/C3和B P24/C1。必须先等当前4任务终态及桥退出、核对配对receipt与目标目录不存在；不并发开第二模型桥。

## 2026-11-08 11:29 heartbeat恢复检查｜仅推进从未发起的独立留出任务

- 旧matrix-v1三队列已退出、GPU0–3空闲、旧桥已结束且端口无监听，均已核实。三条P49/C1未知用量账本保持原样，未清unknown、未换ID重跑这些失败条件。
- 在确认四个目标任务目录此前不存在后，启动原矩阵中尚未发起的A/B/C三组P49/C2和A组P24/C1；保留原run_id、原模型/3轮预算/冻结库，独立新wrapper id为held-new-a-c2-p49、held-new-b-c2-p49、held-new-c-c2-p49、held-new-a-c1-p24。入口scripts/heldout-unattempted-20261108.json，截止15:00。
- 新本地桥PID32128、隧道53708、exec session64464；四远端wrapper3237364/3237454/3237546/3237637已确认running。不要重启旧matrix队列，旧队列的缺失结果不能被新任务完成数覆盖。
- 六库当前frozen=true，快照标识全部与results/pre-freeze-Order_*-state.json一致；检查副本results/recovery-Order_*-state.json。已完成仍42任务，原3条中断待核账，新4条仅运行中。

## 2026-11-08 本次续跑核查｜42任务完成，三条冻结评测因连接/调用故障中断

- 已重新SSH连通并查询远端真实终态：A/B/C队列分别在09:36左右失败退出，不再运行；旧bridge connection_wait中的running为历史快照，不能当实时健康。C0六题与C1/C2/C3各12条训练均完成，共42条completed；另3条P49/C1留出任务为中断，不计完成，消融尚未执行。
- 三个中断账本均usage_unknown=true、inflight=false：A请求30a4b1215e944b7285bf5a826aa93061(ConnectionResetError)，B请求aefb3ee2272743728d9696f204a8b32a(TimeoutError)，C请求9dc9493868714a43863ad410ed15d32a(RemoteDisconnected)。账本已下载results/interrupted-[ABC]-budget.json，原账本未修改。
- 按wire_sha256只读查本地全部模型回执：B匹配req_15e52d27c64e425eba2a8421697d0b07，codex_timeout，600.281秒且usage=null；A/C无匹配回执。不能推定未计费、不能清unknown或重复发出这三请求。
- 本地重连PID57868与桥PID58132在核查时仍存活，后续桥刷新已读到远端终态；网络已恢复不等于实验自动恢复。需先隔离并保留未结算尝试，再制订可审计的新任务恢复方案。自动续跑保持启用，后续可先统计已完成42条数据与核验冻结快照。

## 2026-11-08 09:18 Perth｜40/72正式终态，Order_A首个冻结评测已核验

- Order_A已进入P49/C1冻结评测；B/C末题C3仍在运行。三队列及模型桥健康，无新增stderr或未知用量；最新CSV已下载。
- Order_A/C1库frozen=true，active_snapshot_id与训练结束前保存值、P49任务前receipt完全一致；receipt合格来源均不含P49/P24，选中2卡、1536本地token。已保存held-Order_A_C1-state.json与order-a-p49-held-c1-paired.json。
- 该检查证明当前库冻结与来源排除，不消除P49此前开发暴露局限；完整留出结果和评测结束后的快照不变性仍待核对。未更改运行库或协议。

## 2026-11-08 09:13 Perth｜39/72正式终态，六库冻结前标识已保存

- C0=6、C1=12、C2=12、C3=9；全部经验生成训练已结束，A/B/C运行末题C3。模型桥与三队列正常，stderr无新增，未知用量0。
- 六个Order_A/B/C×C1/C2库state.json已只读下载到results/pre-freeze-Order_*-state.json，均frozen=false，保留训练结束时active_snapshot_id作为后续冻结/留出不变性检查基准。未主动冻结或改写运行库。
- 后续留出阶段应仅将frozen标记变为true，快照内容标识不变；若不一致须先查原因，不能直接宣布防泄漏完成。最新CSV已保存。

## 2026-11-08 09:03 Perth｜36/72正式终态，三顺序进入末题C2

- 正式终态C0=6、C1=12、C2=9、C3=9；A/P23、B/P25、C/P48均在各自最后一道训练题C2。模型桥及三队列正常，stderr无新增，未知用量0。
- 最新CSV与run_progress已下载。72任务尚未完成一半后的冻结/消融部分；此处36条是任务终态数，不代表36个性能成功或项目完成50%。
- 继续现有队列，后续末题C3结束时核实经验库冻结前后快照一致及留出来源排除；未修改运行协议或重启任务。

## 2026-11-08 08:48 Perth｜32/72正式终态，非空C2/C3配对已核实

- 正式终态C0=6、C1=12、C2=8、C3=6；A/C进入第三题C3，B仍第三题C2。模型桥与队列正常，无新增stderr/未知用量；最新CSV已下载。
- Order_A/P48实际C2与C3收据核验：任务前snapshot_id、pool_id相同，均1卡/1536个o200k_base token，来源仅P47不含当前P48；C3已有1条请求边界injected事件。provider等长仍未证实。
- 此配对合格池仅1张，因此C2/C3选卡相同，不能据此区分相关检索优于随机检索；须在最终报告披露可区分性不足。收据results/order-a-p48-c[23]-paired.json及injection.jsonl已保留，未更改运行协议。

## 2026-11-08 08:38 Perth｜29/72正式终态，Order_A第三题C2非空注入已核实

- 正式终态C0=6、C1=12、C2=6、C3=5；A/C进入第三题C2，B仍第二题C3。三队列与模型桥健康，stderr无新增，未知用量0。
- Order_A/C2/P48真实收据显示1张P47来源卡、合格池1张、1536个本地token；请求边界injected事件ff885a32b9df40d29d80de609d0fd7c0已保存。来源不含当前P48；随后C3必须与该任务前快照同池等长，尚未运行完毕。
- 最新CSV与配对/注入收据已保存results/order-a-p48-c2-*.json*。未改变检索规则、运行代码或重启任务，不由单条非空注入推断迁移收益。

## 2026-11-08 08:28 Perth｜27/72正式终态，第二题C3均无注入

- 正式终态C0=6、C1=12、C2=6、C3=3；三个顺序进入第二题C3，模型桥和队列正常，无新增stderr或未知用量。结果已下载。
- 已读取三组第二题C3真实收据：Order_A/P47与Order_B/P48合格池均空；Order_C/P25合格池1张但C2未选中相关卡，配对C3亦为0卡/0token。不得把这些任务写成非空经验检索比较，也不为追求效果临时改检索规则。
- 后续继续核对第三题是否形成同族非空配对；完整实验及冻结/消融仍未完成，未修改运行代码或重启任务。

## 2026-11-08 08:18 Perth｜24/72正式任务终态，C0六题基线完成

- 正式终态C0=6、C1=12、C2=3、C3=3，共24条。baseline队列正常结束，A/B/C继续第二题C2，模型桥健康，无新增stderr或未知用量；GPU3不重复启动基线。
- C0六题均有通过候选：P47/P48/P49相对eager约1.0272/1.0335/1.2006，P23/P24/P25约0.4509/0.4196/0.4954。以上为单次任务结果，不据此宣称统计显著或迁移增益。
- 最新CSV与run_progress已下载。三个首题C3均结束，后续重点核验非空C2/C3配对与冻结；不覆盖运行代码。

## 2026-11-08 08:03 Perth｜20/72正式任务终态，三个顺序进入C3首题

- 已结束C1训练12条、C0基线5条、C2首题3条；A/B/C进入对应首题C3，baseline进入最后一道P24。四队列和模型桥正常，无新增stderr或未知用量。
- 已读取Order_A/P25的真实C2与C3配对收据，snapshot_id、pool_id、卡数与token数均相同；首题空库，两者均0卡/0token，不能冒称1536或已有检索增益。
- 最新结果及配对收据保存results/order-a-p25-c2-paired.json与order-a-p25-c3-paired.json。后续需继续验证非空池的实际配对，未修改运行源码或重启任务。

## 2026-11-08 07:53 Perth｜16/72正式任务终态，三顺序C1训练均结束

- 正式已结束C1训练12条、C0训练4条，共16条；16个候选证据校验通过，8条eager速度比大于1，未知用量0。C0留出基线仍在运行，不能提前报告完整比较。
- A/B/C三队列均进入C2首题，baseline运行P49。四队列与模型桥健康，stderr无新增；未重启、未替换运行代码。
- 最新结果CSV与run_progress已下载；后续继续检查C2→C3同池任务前快照、冻结与失败经验实际覆盖情况，不把当前阶段数据当迁移因果证据。

## 2026-11-08 07:48 Perth｜14/72正式任务终态，Order_A进入C2

- C0四道训练任务与Order_A/C1四道训练任务均已结束；baseline进入P49无经验对照，Order_A进入C2/P25。Order_B/C仍在各自C1末题，四队列及模型桥健康。
- 全部14条正式终态有正确候选，7条eager速度比大于1；仍是部分结果，不发布经验迁移有效结论。C2首题空库，后续需核对配对C3使用开始前快照。
- 最新CSV与run_progress已下载，无新增队列错误、未知用量或正式任务越界；没有修改运行代码或重启任务。

## 2026-11-08 07:38 Perth｜12/72正式任务终态，四队列第四题正常运行

- 新完成C0/P48、Order_A/C1/P48、Order_B/C1/P47、Order_C/C1/P23；12条终态均有通过候选，7条eager速度比大于1。部分条件和任务仍未齐全，不据此宣称迁移有效。
- 四队列、模型桥持续健康，无新增队列stderr、usage_unknown或正式任务预算越界；当前均进入第四题。未重复启动、未修改运行代码。
- 最新experiments.csv、evaluation_rows.csv与run_progress.json已保存本地，继续等待C1训练结束及C2/C3配对阶段。

## 2026-11-08 07:23 Perth｜8/72正式任务终态，经验已实际注入

- 四队列均进入第三题，模型桥健康、无队列stderr；8条正式任务均有通过候选，4条eager速度比大于1。仍属部分结果，不发布迁移有效结论。
- Order_A/C1/P48任务前收据确认仅1张P47来源卡，1536个o200k_base token；retrieval.jsonl含真实请求边界injected事件（request_id=cf4b428f6bec49fcb26704f2309d48ed）。来源不含当前P48，未把写库冒充注入。
- 最新CSV、run_progress及该注入收据已保存本地results/；未修改运行代码、未重启任务，无需用户动作。

## 2026-11-08 07:08 Perth｜例行续跑检查，4/72正式任务终态

- 四队列、模型桥和SSH探测均正常，未重启任何任务、未修改运行代码；baseline/A/B/C均已进入第二题。
- 新完成Order_B/C1/P23与Order_C/C1/P47：候选证据校验通过，eager速度比分别0.451499与1.029693，用量99075与105835。加此前两条共4个正式任务终态；仅1个速度比大于1，均为各顺序首题空库，不能归因经验迁移。
- 结果CSV和run_progress.json已取回本地；无新增usage_unknown或超预算终态，无需用户动作。仍待后续迁移、冻结评测、消融和独立复核。

## 2026-11-08 07:05 Perth｜正式矩阵首两条终态已落盘，后台继续

- matrix-v1-baseline-C0-L1_P25-train-k3与matrix-v1-A-C1-L1_P25-train-k3均完成3轮，候选最终验收通过；eager速度比0.495407/0.515630，用量95453/95813，均不算性能成功。首题C1空库，不把差异当经验效果。
- 四队列仍运行；baseline和Order_A已进入P47，B/C首题后续轮次进行中。results CSV已同步本地，不能声称72任务完成。
- code-auto批次审计出现错误UUID/产物路径和未核实文件大小，已撤回为reviews/direct-pilot01-audit.json/status=rejected_unreliable_subagent_audit。独立复核仍未完成。
- 主控确定性脚本从原始工件重新验证pilot源码/证据hash、18case、两个独立launcher、100样本中位数与全部NCU索引hash，全部通过。结果reviews/direct-pilot01-mechanical-audit.json，明确independent_review=false。
- 本轮没有git提交/改用户旧staged文件。自动续跑gpu仍ACTIVE，每5分钟，模型桥与SSH重连仍正常；后续先看现有进程，禁止重复开同名matrix。

## 2026-11-08 06:54 Perth｜四卡正式矩阵已启动

- 07:00更新：本线程5分钟heartbeat续跑已创建（id=gpu，ACTIVE）；它不替代运行任务状态，也不保证电脑关闭/休眠后仍工作。goal工具仍paused，勿虚报已恢复。SSH探测PID57868最近06:57连接成功。

- 精简引擎pilot已完成4题：P47/P48/P25候选均18/18正确，两新进程复测；eager速度比分别1.02378、1.00458、0.51559；P23静态审核接口重复finding键导致失败，已修复接口合并，同一行同类finding保留全部detail，未改静态门禁。
- P47/P48/P25均生成NCU原始报告；P25 profile为原题大shape，基准计时为明确标注adapted的小shape，不能混用其性能指标。
- 06:54启动matrix-v1：GPU0 Order_A、GPU1 Order_B、GPU2 Order_C、GPU3 C0基线；统一direct-measure-revise-v1、gpt-6.1-sol/high、3轮、512k token。计划72任务（6 C0 + 每顺序12训练/6冻结评测/4 Top-k消融）；15:00截止，当前只代表已启动，不代表完成。
- 本地桥PID58132，反向隧道PID32128；远端wrapper 2914920/2915007/2915097/2915186。观察logs/bridge-supervisor.json与runs/matrix/matrix-v1/*/state.json。SSH断线按300秒重试；桥进程退出不会自动恢复其内存key，不伪报全自动灾难恢复。
- 核验通过：远端现有integration 24项测试；真实失败经验卡C2/C3各1536个o200k_base token，同池、同任务排除、持久冻结通过，见runs/experience-probe-53b79371e423/summary.json。这仍不是迁移增益证明。
- 原生Atrex两题pilot04正常终止但0晋升、invalid_handoff，遇GPU进程监测干扰；结果与精简引擎分层。历史pilot02超预算与pilot03启动失败全部保留。

## 2026-11-08 06:32 Perth｜真实pilot失败已落盘，限定修复后重跑

- pilot02两题均失败，P47实耗528567 token，P48实耗532039 token；旧代理仅事后检查导致超512k，不算合格预算层结果。CSV已落盘results/experiments.csv（2条失败终态），results/evaluation_rows.csv区分参考锚点与静态拒收，尚无本轮成功晋升。
- 根因：保留参考Model/get_inputs触发全文件扫描拒收，但原网关隐藏具体findings；模型请求help又触发NoneType错误，消耗预算仍无法得到有效反馈。未放宽静态规则。
- 修复：拒收返回当前候选的具体行号/代码；help只返回固定工具用法；prompt明确只提交ModelNew+Triton；新增保守调用前预算预留（CLI非provider硬token上限，仍如实记录）。
- 06:32已启动pilot03两题，GPU0/1，独立新ID；本地桥PID44384，远端wrapper2889587/2889670。截止07:00避免无限卡死。日志runs/jobs/atrex-c0-p47-e1-pilot03与p48同名目录。
- C1–C3接线仍在本地实现，尚未验收部署。先前失败批次不覆盖不删除。两题pilot完成线仍未达标。

## 本轮实时更新：GPU输入v2验收通过，准备正式pilot

- 用户指定的五份文件已同步到远端，逐文件SHA256一致。
- 新合同P47验收在GPU2完成：18/18，两个新候选进程，保留完整输入不变检查、输出比较和runtime audit；四worker墙钟合计37.7297秒（旧v5为765.9878秒）。原始结果：runs/preflight-sum-20261108-a1/harness-result-gpu-v2.json。
- 此结果仍是工程样本，正式pilot/C0–C3尚未完成。不把约20倍评测流程提速当kernel性能增益。
- 三个协作子智能体均显式code-auto/medium：流水线、任务注册、多GPU作业桥。新增三题注册发现来源错误，已要求修正，未运行这些题。
- 当前模型请求仍由本地桥串行；GPU评测可并行。长期目标工具返回paused且无resume接口，本轮执行已恢复，但不声称自动续跑状态已改变。
- 方法口径与原剧本中的事实纠正见docs/execution-clarifications-20261108.md。

## 2026-11-08 05:45 Perth｜主控执行宪章 `LEADER_PLAYBOOK.md` 已生效，立即启动 Phase 1–5 全速推进

- **当前状态**：已根据用户睡前最终指令建立最高强制约束剧本 `LEADER_PLAYBOOK.md`，解除旧的暂停状态，锁死八条死令（含子智能体强制 `model="code-auto"`, `rreasoning_effort="medium"`）与 4× A30 并行实验路线。
- **已完成底座**：
  1. 远端 4× NVIDIA A30、PyTorch 2.9.1+cu128、Triton 3.5.1、NCU 2025.3.1.0 profiling（`runs/profile-preflight-p47/`）与 `bwrap` 隔离评测（`runs/preflight-sum-20261108-a1/harness-result-v5.json`，18/18 cases 通过）已全部跑通验证并原地冻结。
  2. 队友基线 3 题代码审计与缺陷取证已完成（`reviews/fallback-review.md`：3 题均含 PyTorch fallback，`L1_P49` 另有缺行掩码越界 bug）。
  3. 经验库 `memory/`（53/53 测试通过）已完成固定长度协议，并由用户最终裁决使用 `o200k_base` 作为本地 C2/C3 精确等长分词基准 + API `usage.input_tokens` 双口径审计。
- **下一步立即执行（零等待）**：
  1. **Phase 1（0–45 min）**：完成 `harness` Reference 缓存与 GPU 端随机输入提速（单次评测压至 <25s / <75s）、解锁 Tier-1 (6 题) + Tier-2 (6 题) 任务表、打通 `integration/run_task.py` 与 `memory/` 的 C0–C3 接线及备份引擎。
  2. **Phase 2–4（45–330 min）**：在 GPU 0–3 四卡并行跑满 Tier-1 的 `C0`、`C1/C2/C3 × 3 Orders (Order_A, Order_B, Order_C)`、冻结留出集评测与 2 组消融实验。
  3. **Phase 5（330–390 min）**：批量数据复核、绘制 `results/figs/*.png` 并完成终版 `REPORT.md`。


