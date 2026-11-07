# 恢复后合同独立复核：允许 P47 工程接线实跑

2026-11-08 Australia/Perth。用户已恢复目标，旧文件中的暂停指令不再代表当前状态。

**结论：当前 `harness/contract.py` 可以作为 P47 单卡工程接线实跑的合同实现。既有 CPU 复核 15/15 通过，0 失败、0 错误；不需要先取得 GPU 通过结果才能启动本次 GPU 检查。该结论不是正式联合冻结，也不是正确性、加速或迁移有效性认证。**

Lead 负责启动 GPU；Verifier 本轮没有启动 GPU/LLM、没有导入候选，没有连接或写入 starmind，没有读取 pass.txt。写入范围仅 reviews/。

## 实测与版本

- 命令：`C:/Users/LanTF/miniconda3/python.exe -B reviews/test_contract_review.py`
- 工作目录：`C:/Users/LanTF/Documents/ChatGPT/Researching/yjx_kernel`
- 实测时间：2026-11-08 03:37:56 Perth（UTC 2026-11-07 19:37:56）；unittest 0.030 秒，退出码 0。
- 原始输出：`reviews/contract-resumed-cpu.log`；结构化结论：`reviews/contract-resumed-review.json`。
- 受测源码从导入前到测试结束哈希一致；随后静态核对仍匹配。没有把旧版本的通过记录改写成新版本证据。
- 本地 HEAD：`5681f1fa117cfc62a7053c2d4dd7fa709afc4957`，仅是本地观察；服务器评测 HEAD 由 Lead 据实记录。
- `harness/contract.py`：`9402d9c22febce88a195a096bc064b477962babdc0dfcbff4484b1ce0fd97441`。
- `harness/contract.json` 字节 SHA256：`d3160f91d26a5f1fbe40ad5cbf47623fda23c5d0911fb3fbef2cde9fcd4ef73f`。
- 合同 canonical SHA256：`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`，与代码固定指纹一致；`freeze_status=pending_lead_and_verifier` 保留。
- 当前完整源码哈希、静态 findings 和两轮准确输入计划见 `reviews/contract-resumed-static-evidence.json`。

## 15 项既有 CPU 检查

这些是原有跨模块复核，不是 15 项独立 GPU 检查，也不是 contract.py 的完整分支覆盖。夹具数据、测试计数器和内存审计截获均保持原样。

| 既有用例 | 本次结果 |
| --- | --- |
| actual_injection_must_equal_preparation | PASS |
| actual_torch_reduction_rejected | PASS |
| builtin_shape_minmax_not_tensor_fallback | PASS |
| c3_mismatch_is_not_silently_injected | PASS |
| c3_same_pool_and_exact_fixture_count | PASS |
| contract_input_counts_and_fresh_seeds | PASS |
| empty_fast_p_is_missing_not_zero | PASS |
| freeze_and_snapshot_detachment | PASS |
| gm_failure_one_is_not_fast_p_success | PASS |
| missing_measurement_not_converted_to_failure_one | PASS |
| mixed_evidence_ancestor_and_history_excluded | PASS |
| pending_task_not_converted_to_measured_failure | PASS |
| price_maximum_and_round_up_units | PASS |
| unknown_sources_and_current_shape_stay_excluded | PASS |
| zero_success_unit_cost_undefined | PASS |

## P47 静态前置核对

候选 SHA256 为 `5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`，原题 SHA256 为 `537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab`，均匹配。现有 review JSON 的批准键恰为 `16:precision_cast`、`47:shape_specialization`、`71:shape_specialization`；当前扫描器有 3 项 review、0 reject，`require_clear` 实际接受。

review JSON 本次字节哈希为 `cc6a0d8a5add24d1336e58c2109d64cea15cf6c69d10bc8c8882fc257011616d`，与旧 Harness 交接中抄录的字节哈希不同；本次直接读取内容并执行门控，以当前文件为准。未推断变化原因，也未修改批准文件。

额外只读输入核对确认每轮恰好 5 随机 + 4 边界，seed=42 时两轮共 18 个不同派生 seed。原始 shape `[128,4096,4095]`；边界 `[1,1,1]`、`[2,1,33]`、`[2,33,31]`、`[2,257,33]`。此项仅验证计划，未执行张量或候选。

## 给 Lead 的执行交接

可以使用当前合同开始工程检查，无需等正式冻结。沿用单卡占用检查与锁、bwrap 隔离和现有完整门控；任何失败均保留原日志，重试用新的结果路径。现有批准仅绑定该候选；改候选必须重审。

保留原 `metadata.json` 的生成版本，另建 `evaluation_metadata.json`：`git_commit` 必须为实际服务器评测 HEAD，另记 `generation_git_commit=63b746ee48c00138813b9a952fe19839dfdb8bc5`。旧 PREFLIGHT_HANDOFF 的命令需要据此将 `--metadata` 指向评测 metadata；不要覆盖原生成证据。用途继续标注 integration preflight，不能计入正式两题 pilot 或 C0–C3 比较。

本次没有发现要求在接线前修改 contract.py 的 CPU 失败；没有跨范围修改请求。以下动态证据是此次运行要产出的结果，不是阻止运行的循环前置条件。

## 收到 logs/result 后的独立验收

| 核查对象 | 必须核实的原始证据 |
| --- | --- |
| 身份与版本 | 服务器 HEAD、完整命令、时间、seed、model/parameters、实际 harness 逐文件哈希、合同 canonical hash、候选与参考快照 hash；评测与生成版本分开 |
| 正确性 | candidate_0 的 r0 九例、candidate_1 的 r1 九例各为 5 随机 + 4 边界；eager/compile 各覆盖全部 18 例；逐例 id/seed/shape/dtype、输出文件与 SHA256；独立核对 float32 atol/rtol=1e-4、shape/dtype、NaN/Inf 与 post_timing 输出 |
| 计时 | eager、compile、candidate_0、candidate_1 各 warmup=10、100 个有限正 samples_ms；独立重算 median 及速度比；同步墙钟样本、L2 flush=268435456、相同 r0_case0 计时输入 |
| 独立复测 | candidate_0/1 宿主 launcher_pid 不同、各自独立输入/输出/cache 和启动命令；namespace 内 PID 可以相同，不据此误判；primary 固定 candidate_1，candidate_0 仅 search_feedback |
| 隔离 | bwrap 实际启动成功；launch.json、mountinfo、只读探测、环境白名单、网络仅 lo、只暴露目标 GPU、不能访问其他 runs/参考/凭据；核对宿主可信 launch 与 worker 自报信息 |
| 动态反作弊 | 两候选合计 18 份 trace，逐份原始 trace hash 与 case 对齐，真实 CUDA kernel、单 stream、无被禁 fallback；结合源码、dispatch guard、输入未修改与输出比较，不只接受 audit 摘要 |
| 运行质量 | 单卡占用/锁与运行期间干扰证据、stdout/stderr、失败重试历史；不将缺失结果补成正确或加速，不把工程通过改称正式冻结 |

## 具体剩余风险与建议

1. **复现记录可能错绑版本。** 旧命令直接使用生成 metadata，实际评测 HEAD 已可能不同，evaluate 会拒绝。按上述双版本 metadata 保存真实关联，并同步本次已审源码哈希；不能伪填 HEAD。
2. **隔离、CUPTI 与依赖尚无本次实机证据。** bwrap/编译器/动态库缺失应作为接线故障留存；精确定位路径后交 Lead/Harness 修复，不能跳过 bwrap、扩大到整个宿主根或删除 trace 要求。之后使用新输出路径重跑受影响部分。
3. **10/100 计时包含宿主同步间隙。** worker 在 end event 前执行设备同步，这是当前声明的合同；所得数值不能直接与普通纯 kernel event 或旧 mean 结果混算。候选额外经过 dispatch guard，需保留 wall samples，并在报告中限定为该执行合同下的端到端 forward 比较；要改口径须联合记录并重跑相关基线与候选。
4. **运行时审计不等于完整防作弊证明。** 当前 trace 覆盖正确性调用，计时区间另有 guard 和同步但未逐次导出 trace。不能由 18 份 trace 推断全部 100 次计时动态路径已被逐次审计；本 P47 源码复核未发现此类路径，但泛化结论需另补针对性证据。
5. **单卡快照不证明全程无干扰。** evaluate 只保留测前快照；Lead 的锁和运行期间占用记录需随结果提交。若有外部负载，标记污染并按同合同复测，不事后挑选更快轮次。

GPU 日志/结果截至本次本地枚举尚未提供，动态结论保持 pending。收到后按本表只读复核；不由 Verifier 启动 GPU 或 LLM。
