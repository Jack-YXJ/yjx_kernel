# 冻结前意见：候选与基线的进程聚合必须对称

最新收尾状态见 CURRENT_STATUS.md：固定candidate_1复测作为primary的口径已认可，相关CPU检查现15/15通过。完整合同仍待恢复后的隔离/GPU证据，不启动GPU验收。下文保留各历史审查时点。

2026-11-08 03:04 Australia/Perth；独立 Verifier；仅静态审查，无新 GPU/LLM 实验。

**当前版本不应冻结为正式比较合同。** 候选使用两进程延迟中位数的最大值，而 eager/compile 各只有一个进程。此不对称会系统性地给候选增加“取较慢一次”的惩罚，影响速度比、成功率、fast_p 和几何均值。即便该选择偏保守，也不能据此称测量公平。它是本项目比较口径问题，不是队友旧合同错误。

## 观察到的版本与位置

- `harness/contract.json:5,12`：`fresh_candidate_processes=2`、`candidate_aggregation=max_of_process_medians`；SHA256 `56156205985afb275d693116cb302f5094d4d7ce485fe2ff6c3f4eed743bd14a`。
- `harness/evaluate.py:179–182`：eager、compile 各一个 worker，candidate_0、candidate_1 各一个 worker。
- 同文件 `:204–205`：候选 `max(...)`，再用各单进程基线中位数除以它；本次读取 SHA256 `c89cefd67ac1c92a291a8fff6e85e854e50e7b3b42f5d475b9d30ee198543061`。
- 不对称来源是聚合规则，不是“不同进程就不可比较”。不能简单删除用户要求的新进程复测来解决。

## 建议采用的最小修正：预指定 primary + 独立复测

1. 先锁定候选源码哈希；在看到延迟前固定 `candidate_0` 为 primary。它与 eager、compile 各一个新进程的稳定态中位数计算两个主速度比。
2. `candidate_1` 保留独立进程、独立随机输入、完整正确性/边界/反作弊和 >=10 warmup、>=100 median。单列其原始延迟、样本、PID、哈希和复测速度比；如果未重复基线，明确该比值仍使用原基线，只作为复测诊断。
3. 两个候选进程均须通过正确性、反作弊及完整测量证据。缺失或复测失败不能拿 primary 的较好数字宣称通过。速度波动保留，不在看到结果后挑快的一轮、交换 primary/复测或重试至成功。
4. 主成功率、GM、fast_p 只使用预指定 primary 速度比；复测是否仍 >1 另作稳健性标记。若要将“两轮都 >1”设为额外成功条件，须事先明写并单列，不能悄悄改变用户成功率定义。
5. 两轮候选与两个基线各自都执行同一计时合同；保存完整样本，不合并成一个含糊的 `candidate_median_ms`。结果至少有 `primary` 与 `replication` 字段及其来源。

这一路径不要求为冻结审查新增 GPU 实验；先改合同、聚合代码与 CPU 算术测试，再由 Lead 决定实跑。

## 同样可接受的替代：三方相同聚合

eager、compile、candidate 各运行相同数量的独立进程，对每进程先取 >=100 次计时中位数，再对三个实现使用**同一种**、预先固定的跨进程聚合函数。记录进程顺序/seed/占用；不要仅为候选取最大值。推荐按重复编号保存三方配对。聚合函数用中位数或其他约定均应先记录理由，不能看结果选有利规则。

## 冻结验收与受影响范围

- 合同字段与代码必须一致，移除旧 `max_of_process_medians` 的单边解释；给新版本/哈希，Lead 与 Verifier 在文档记录选择和原因。
- CPU 测试用不相等的两轮延迟证明：primary 不因复测更快/更慢而被替换；或证明三方采用完全一致的聚合。验证复测失败、缺失、NaN/非正时间均不能产生有效正向结论。测试数值只作软件夹具。
- 对已经生成的旧聚合结果，先按合同哈希隔离。若预先未指定 primary，不能事后挑一轮作为正式 primary；若采用三方同样聚合且缺少基线第二进程，须补测或完整重跑，不能凭现有单次基线重算。
- 若确认尚未开展本轮正式结果，则不虚构“已重跑”；在开跑前修正和冻结即可。旧队友结果仍保持其独立历史合同，不混算。
- 所有依赖受影响候选成绩生成的成功标签/经验卡也需重新审定；池内容变化后，受其影响的下游迁移结果不能仅改汇总数字。

## 连接监视器的范围

已静态读取 `scripts/connection_watch.py`，SHA256 `c830faaa1c084a70de1537684088ede51f0f26021a88877b775e9d4390da1508`。第20–27行仅执行 `ssh ... true`，第69、73–74行默认300秒且拒绝更短间隔；第48–62行记录连通性，不启动/重启实验。**未运行监视器，未认证后台存活或实际重连。** 它的 `connected=true` 仅表示 SSH `true` 成功，不证明 GPU、模型通道或实验进程健康。

本机默认 `ssh` 曾解析到 miniconda 的 MSYS 版本并在进程启动时报权限错误；原生 Windows OpenSSH 才成功完成本次只读源码复核。监视器第21行依赖 PATH，建议 Lead 在实际启动环境确认解析路径，必要时显式指定已验证的 SSH 可执行文件。此为有本机复现依据的运行风险，不把该失败等同服务器掉线；无需重启任何实验。

## 03:09 后续复核：固定第二进程作为primary亦可接受

已读取rc2合同，`contract_id=yjx-kernel-strict-v1-rc2`，`freeze_status=pending_lead_and_verifier`，`candidate_aggregation=independent_retest`。合同文件SHA256 `8a2a399cce700869213e072da393f5aab40eaa5eadf96db79dda42478b327d0c`。

`harness/evaluate.py:193–206,226–239`（SHA256 `93a051d957cd14fd3975717c5516f0f6f36d5a78ce7577aa304410b69235ac4c`）固定以 `candidate_1` 的单进程中位数作primary，candidate_0仅保存search_feedback且 `used_for_primary_score=false`；三方计时输入都指定 `plans[0][0]`。**这一聚合选择认可**：事先固定独立复测轮作为primary同样可行，不必采用上文示例的candidate_0。硬要求是不能按观测速度挑轮次，且三方主分数使用相同层级的统计量。该调整解决已观察到的单边max-of-two问题。

整体合同仍不等于冻结通过：独立CPU重查在03:09:41–42运行15项，11通过、3失败、1错误。错误来自默认 `load_contract()` 的冻结指纹不匹配：`contract.py:9`期望canonical hash `b2e9e66cd172f0b3916bdd296752e0a64ce9bd19393855539595c2dd728e8064`，当前rc2实际canonical hash为 `18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`。这可视为尚未更新的冻结门控，不擅自删除校验；Lead/Harness定稿后需同步已审合同指纹并重跑CPU检查。文件字节SHA与canonical hash口径不同，不应混淆。

另外三项失败：标量min/max误报、无样本fast_p填0、pending被计作已测失败，见`reviews/implementation-review.md`。不要因聚合方案获认可而忽略这些独立问题。**状态：聚合设计及所见rc2选择逻辑认可；完整冻结未通过，GPU/性能未认证。**
