# HANDOFF.md — 立即执行入口（2026-11-08 05:45 Perth）

## 2026-11-09 19:25 Perth 远端核查更新

服务器正式矩阵为 50 项完成、7 项中断或用量未结清；下方 2026-11-08 的 P24 作业“运行中”描述已过时。7 项包括原来 3 个 P49/C1，以及后来中断的 3 个 P24/C2 和 1 个 P24/C1；不得把未知用量归零或自动重放。50 项保存输出已在服务器 CPU 上比较 2,000 组并通过，详细范围与源文件见 `docs/远端核查_20261109.md`。本地报告已修订并保留原稿；本次没有启动新实验。

## 最新续跑入口（2026-11-08 06:54 Perth，优先于下方历史计划）

最新：成本明细scripts/summarize_usage.py已运行，results/task-usage.csv/usage-summary.json保留3次未知调用且美元null。当前P24批次桥33304/session64320正常；下一批p24-c3-and-capacity-20261108.json准备未启动（三组P24-C3+A/P49/k1），先等现批次结束并核验receipt/目录/GPU。不要重复启动。

12:11最新：50正式completed+3中断缺失。当前运行三组P24-C2与C组P24-C1（heldout-p24-remaining-20261108.json），桥PID33304/session64320，远端wrapper3299372/3299458/3299548/3299637。上一批57594已结束勿重启。49任务保存输出1960张量比较已重算通过，不冒称50全覆盖或独立审计。下批对应P24-C3+容量消融，先核receipt及不存在目录。

最新：训练配对统计及首张可复现图已生成，见condition-pairs.json/CSV与figs/training-c2-vs-c0.*。训练12个C2/C3注入文本全相同，REPORT已披露。下一批heldout-p24-remaining-20261108.json准备未启动；先等当前57988/session57594四job终态并核目录/GPU，再运行三组P24-C2与C组P24-C1。

最新：46个completed原始工件机械复核通过（reviews/matrix-artifact-audit.json，不是独立审计）。remaining-matrix-plan.json记录30留出/容量身份：4完成/4运行/3中断/19未发起，其中16可在资源与桥检查后调度；不直接重启旧run_matrix。当前配对批次57988/session57594仍运行，下批优先C P24-C1与三组P24-C2，之后对应C3和容量消融。

最新审计：六库各2成功卡、0失败卡；47份收据机械核验无不匹配，15份C3中14份同卡、9份空注入。REPORT已记录机制不可识别，补充预注册草案在docs/supplemental-experience-preregistration.md（未执行）。当前配对四job仍实际存活，46任务完成，桥57988/session57594；先跟完此批，不改matrix-v1以追求正面结果。

11:52检查点：46正式completed+3中断缺失。新批次A/B/C P49-C3与B P24-C1已启动，桥PID57988/session57594，manifest heldout-paired-next-20261108.json。不要再启动已结束的heldout-unattempted批次；三份P49-C2 receipt已核验，旧3条P49-C1未知不重放。分层汇总已可重算；下一步剩余P24、容量消融及独立复核。

新goal已active。新增分层汇总scripts/summarize_matrix.py与results/matrix-summary.json。当前恢复批次收尾中，A/B P49/C2已确认完成；继续查询新桥PID32128/session64464，而非旧matrix桥。下一批scripts/heldout-paired-next-20261108.json已准备未启动，须当前批次全终态、配对与目录存在性核验后再开。旧3条未知P49/C1不重放，汇总明确缺失。

11:29 heartbeat恢复：不重放3条未知P49/C1，只启动原矩阵从未发起的A/B/C P49/C2与A P24/C1。新桥PID32128/session64464，manifest scripts/heldout-unattempted-20261108.json，远端wrapper以held-new-开头，deadline15:00。六库均冻结且训练结束快照未变。后续先读取这4个新job状态；结束后再调度对应C3及其他未发起任务，不直接重启旧run_matrix（会把失败项当跳过且错误宣称完成）。

最新故障检查点：远端A/B/C在09:36失败退出，SSH现已可连。42条正式completed（C0=6，各C1/C2/C3训练=12）；3条P49/C1留出中断且usage_unknown，不能自动重放。三账本results/interrupted-[ABC]-budget.json。B本地回执req_15e52d27c64e425eba2a8421697d0b07为codex_timeout/usage=null，A/C无匹配wire回执。原账本不动、不清unknown；先做42条结果统计与冻结核查，再评估隔离恢复方案。勿用旧bridge历史running判断存活。

09:18检查点：40/72正式终态，A开始P49/C1冻结评测，B/C末题C3。A/C1冻结true且快照与pre-freeze一致，任务receipt来源排除P49/P24、2卡1536token已核验；结束后仍须再比对。P49开发暴露局限保留，不宣称严格未见。

09:13检查点：39/72正式终态，C1/C2训练全结束，三顺序末题C3运行。六库冻结前active_snapshot_id已下载results/pre-freeze-Order_*-state.json；后续逐库比对冻结/留出后标识不变，勿重写参考快照。队列健康。

09:03检查点：36/72正式终态，三顺序均进入末题C2（A/P23、B/P25、C/P48），队列健康。CSV已下载；随后末题C3与冻结评测需核实前后快照/来源排除，不重复启动或覆盖运行源码。

08:48检查点：32/72正式终态。A/P48非空C2/C3已核验同快照/同池/1卡/1536本地token且C3实际注入；但池仅1张，选卡相同，不能用这对数据证明相关检索优于随机。三队列正常，继续现有matrix，收据已下载。

08:38检查点：29/72正式终态；A/C第三题C2、B第二题C3，队列健康。A/C2/P48非空注入已核实：1张P47卡/1536本地token，请求收据results/order-a-p48-c2-injection.jsonl；后续核对其C3使用同任务前快照，不重启现有任务。

08:28检查点：27/72正式终态，三队列第二题C3运行中。三组实际注入均0卡0token（A/B池空，C池1卡但配对C2无相关选择），收据已下载results/order-*-c3-paired.json。不能冒称非空迁移；保持冻结协议继续，后续检查第三题同族配对。

08:18检查点：24/72正式终态（C0六题全部完成，C1=12、C2=3、C3=3）。baseline正常退出，其他三队列继续第二题C2，共用模型桥仍健康。GPU3空闲不代表故障；不要重复启动baseline。CSV已下载，后续关注非空配对。

08:03检查点：20/72正式终态（C1=12/C0=5/C2=3），三顺序进入首题C3，baseline进入P24。Order_A/P25真实C2/C3快照同池同长度核对通过，但因首题空库均0卡0token；后续重点核验非空配对。现有队列健康，不重启。

07:53检查点：16/72正式终态（C1训练12+C0训练4），A/B/C均进入C2，baseline运行P49；桥及四队列健康。CSV已下载，继续现有进程，重点核对之后C3配对与冻结，不重启同名matrix。

07:48检查点：14/72正式终态；baseline完成四训练题进入P49，Order_A完成C1四题进入C2/P25，B/C仍C1末题。四队列健康，最新CSV已下载；下一阶段重点核对C3开始前快照与同池收据，勿重启现有任务。

07:38检查点：12/72正式任务终态，四队列第四题运行中，桥健康、stderr无新增；结果已下载。C2/C3与冻结评测尚未执行完成，不发布迁移结论；继续观察现有matrix-v1。

07:23检查点：8/72正式任务终态，四队列第三题运行中；Order_A/C1/P48已实际注入P47来源卡1536本地token，准备与请求边界收据已下载results/order-a-p48-*.json*。继续现有matrix，不重启或覆盖运行代码。

07:08 heartbeat检查：4/72正式任务已终态，四队列进入第二题，桥与SSH健康；最新results/experiments.csv与run_progress.json已下载。继续监控现有matrix-v1，不重复启动、不替换运行源码。无用户待办。

07:05检查点：matrix已完成C0/P25和Order_A/C1/P25共2条任务，均正确但更慢；四队列继续。不要信reviews/direct-pilot01-audit.json旧的子智能体审计，已撤回。可用主控机械审计direct-pilot01-mechanical-audit.json，不是独立复核。现有exec session 61487持有模型桥；heartbeat id=gpu将续读此聊天。

07:00补充：已创建本线程heartbeat自动续跑（automation id: gpu，ACTIVE，每5分钟），按用户此前不中断/断联重试要求；到项目截止或完整交付后禁用。不是goal状态恢复，也不能保证机器休眠/应用退出时仍执行。不要创建重复automation。原SSH连接探测PID57868仍每300秒工作。

真实运行已开始，禁止重启同名任务或覆盖运行代码。先读取STATUS顶部和logs/bridge-supervisor.json；当前本地PID58132保持四队列模型桥，远端任务matrix-v1-baseline/order-a/order-b/order-c。精简pilot有3条18/18通过的真实结果，results/experiments.csv可查；不是完整科研交付。

正式矩阵入口 scripts/matrix-four-gpu-v1.json；执行器integration/run_matrix.py（每顺序C1/C2演进、C3读取对应任务前配对收据、两道冻结评测、k=1/6容量消融）。检查每个任务result.json与原始harness证据，不以supervisor completed替代科研合格。P49曾被团队审查，报告须写开发暴露局限，不称严格未见算子。

同一批次禁止替换harness模块，ABBA会核代码hash；各lane出错停该lane，先查stderr及预算unknown/inflight再续，不重复已结算请求。没有派发其他模型子智能体；所有code-auto/medium。长期goal工具仍paused，当前工具无resume入口；本轮及已启动进程照常执行，但不能保证主会话退出后自动继续。

> **最高模型强制令**：派生任何子智能体 (spawn_agent) 时，**必须显式传入 model="code-auto", reasoning_effort="medium"**，严禁省略 model 继承主模型或使用高思考强度！
> **最高行动指令**：用户已睡觉并下达强制推进令。**请立即阅读根目录 `LEADER_PLAYBOOK.md` 并照单全速执行 Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5，中间严禁暂停或向用户提问！**

## 1. 当前已就绪的底座（直接复用，严禁推倒重写）
- **服务器与 GPU**：SSH alias `MyProject`（`weiruiyang2024@172.18.36.192`），远端目录 `/data/weiruiyang2024/yjx_kernel`，4 张 NVIDIA A30 24GiB（GPU 0, 1, 2, 3 全部空闲），Python `/data/weiruiyang2024/starmind/.venv/bin/python`（PyTorch 2.9.1+cu128, Triton 3.5.1），NCU `/data/weiruiyang2024/tools/nsight-compute/2025.3.1.4/ncu` 已实测可用（`runs/profile-preflight-p47/`）。
- **模型通道**：本地 Codex CLI (`gpt-6.1-sol`, `rreasoning_effort="high"`, `service_tier="default"`, `fast_mode=false`) 经 `scripts/run_remote_with_bridge.py` 反向隧道 `127.0.0.1:18723/v1` 已实测打通。
- **后台重连守护**：本地 Windows PID `57868`（`scripts/connection_watch.py --interval 300`）持续运行中，日志在 `logs/reconnect.jsonl`。
- **已完成的首个 GPU 锚点验证**：`runs/preflight-sum-20261108-a1/harness-result-v5.json`（`L1_P47` 18/18 cases 通过，candidate 10.6665ms vs eager 10.6921ms vs compile 64.3717ms）。**注意：沙箱 `bwrap` 与 Kineto trace 切片已通过验证，原地冻结，严禁再改！**

## 2. 接手后必须立即按序执行的 5 个阶段（详见 `LEADER_PLAYBOOK.md`）

### Phase 1（前 30–45 分钟）：完成 4 项精确代码手术并同步远端
1. **手术 1.1（`harness/evaluate.py` & `harness/worker.py` 提速 10–30 倍）**：
   - 增加 `runs/ref_cache/<task_id>_<contract_hash[:12]>/` 缓存：同一题目的 `eager` 和 `compile` 参考结果及中位数计时只跑一次，后续所有 Episode 和 C0–C3 直接复用缓存！
   - 在 `harness/worker.py` 中使用 GPU 端固定 seed 生成随机大张量（或轻量级指纹校验）替代每次 CPU 生成 8.59 GiB 并反复拷贝/写盘；支持 `--eval-tier inner`（内层迭代：1 进程、2 random + 4 boundary、warmup=5、measure=25，耗时 ≤20s）和 `--eval-tier final`（终审定级：2 进程、5 random + 4 boundary、warmup=10、measure=100，复用 `ref_cache`，耗时 ≤75s）。
2. **手术 1.2（`harness/contract.json` & `integration/run_task.py` 解锁多算子族任务表）**：
   - 注册 **Tier-1 保底 6 题**（训练：`L1_P47 Sum`, `L1_P48 Mean`, `L1_P23 Softmax`, `L1_P25 Swish`；留出：`L1_P49 Max`, `L1_P24 LogSoftmax`）与 **Tier-2 扩展 6 题**（训练：`L1_P19 ReLU`, `L1_P40 LayerNorm`, `L2_P56 Matmul_Sigmoid_Sum`；留出：`L1_P26 GELU`, `L1_P36 RMSNorm`, `L2_P59 Matmul_Swish_Scaling`）。
3. **手术 1.3（`integration/run_task.py` + `memory/` 闭环接线）**：
   - 将 `memory/fixed_length.py` 的本地分词器锁定为 `o200k_base`（用户已裁决结案，严禁再卡 tokenizer），解除 `run_task.py` 对 `C1/C2/C3` 的 `RuntimeError` 拦截。
   - 任务前按 `C0/C1/C2/C3` 检索并注入经验到 `environment.md`，输出 `retrieval_audit.json`（含反泄漏 `assert`）；任务后（非冻结模式下）从 Episode 轨迹提取 `success` 卡与 `failure` 避坑卡写入对应 Order 的 store。
4. **手术 1.4（`integration/direct_campaign.py` 双引擎备份与 `scripts/run_matrix.py` 4 卡并行调度）**：
   - 提供纯 Python 3-Episode `Measure -> Profile -> Revise -> Promote` 备份引擎，一旦原生 `Pi` Node CLI 挂起或单题超 25 分钟立即无缝切换。

### Phase 2（第 45–90 分钟）：4 卡并行预热 `ref_cache` + 跑完 Tier-1 全部 6 题 `C0` 基线
- 在 GPU 0, 1, 2, 3 上并行跑完 `L1_P47, L1_P48, L1_P23, L1_P25, L1_P49, L1_P24` 的 `C0`（先跑 P47/P48 1-episode pilot 核对成本，随即跑满 3-episode C0），结果实时写入 `results/experiments.csv` 与 `docs/experiments.md`。

### Phase 3（第 90–240 分钟）：3 个任务顺序 × C1/C2/C3 在 4 张 A30 上并行推进
- **GPU 0**：跑 `Order_A` (`P25 -> P47 -> P48 -> P23`) 的 `C1` 与 `C2`
- **GPU 1**：跑 `Order_B` (`P23 -> P48 -> P47 -> P25`) 的 `C1` 与 `C2`
- **GPU 2**：跑 `Order_C` (`P47 -> P25 -> P23 -> P48`) 的 `C1` 与 `C2`
- **GPU 3**：一旦任一顺序的 `C2` 产生各步经验库快照，立即在 GPU 3 上并行消费对应快照运行 **`C3`（同池等长随机检索对照）**！

### Phase 4（第 240–330 分钟）：留出集冻结评测 + 2 组消融 + Tier-2 扩展
- 调用 `store.freeze()` 锁定各顺序经验库，在留出集 `L1_P49`、`L1_P24` 上完成 `C1 / C2 / C3` 评测（校验前后 store SHA256 一致）。
- 完成 **消融 A（Top-k: `k=1, 3, 6`）** 与 **消融 B（算子族+瓶颈匹配 vs 无过滤全局检索）**。
- 若时间和预算充裕，继续在 4 张 GPU 上扩展运行 Tier-2 题目。

### Phase 5（第 330–390 分钟）：事后独立复核 + 图表生成 + 终版 `REPORT.md`
- 汇总全部 CSV/JSON 数据，生成 `results/figs/*.png`，完成包含 9 大章节与 ≥5 个真实失败案例的终版 `REPORT.md`。


