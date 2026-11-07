# Runtime review 接线与 C0 两题启动准备

用户已恢复，GPU仍归Lead调度。本轮没有启动GPU或模型。发布快照
`runtime-review-c0-e1-ready-03` 的23个integration文件及SHA256见 `sync-manifest.json`。

新增显式 `--episodes 1|3`，默认仍为3。首次成本pilot两题job均显式选择1，且使用新的
`atrex-c0-p47-e1-01` / `atrex-c0-p48-e1-01` 标识。模型/high与512000请求边界一致；
这是pilot资源配置，不改harness数值/计时合同，不能混入不同episode预算的正式对照。
`CampaignRequest.settings.max_iters`、运行实例max_iters、构造时即落盘的episode-limit.json、
环境说明/原生提示词/Pi context及运行manifest统一取同一值。已有边界不能改成另一计数续跑。
运行metadata/result保存resource_limits与budget_stratum，区分1和3。

## 接线与账本

实际调用链：`adapters.install → Executor.review_source → static_review.check_source/bind_reviewer
→ agent.runtime_review.review_static → 当前任务 BudgetProxy.call_model → 同一个HTTP handler/ledger`。

- reject在模型请求前拒绝；无歧义不调审核器。仅review进入helper。
- 源码原始字节、真实reference、支持域及完整合同hash绑定同任务缓存；不发condition/run/order标签。
- 回调只访问本任务localhost proxy，返回前核验request hash、bridge request ID和已结算usage。
  handler是唯一记账方；缓存复用原回执而不重复累加usage。
- 主求解、Wiki、compaction、runtime review共享512000 token请求边界；未知usage、超额或部分响应
  不批准、不自动重试。这仍不是provider级零超额保证，订阅美元费用保持未知。
- 完整审核理由/usage/request ID保存在 `runtime-review/<context_hash>/`，该目录不挂给Coding。
  Coding只得到gate决定，不得到审核器的优化建议或原始理由。
- review经execution request传给 `harness.evaluate(review=...)`，也传给profile；两者仍调用原
  `require_clear`，不能覆盖reject。最终独立Verifier、GPU correctness及性能门槛不变。

## 已验证与未验证

本地实际命令 `python -B -m unittest integration.test_cpu integration.test_review -v`：
**24 tests, 4.600s, OK**。8个审核测试使用真实helper、真实缓存与真实loopback HTTP BudgetProxy，
仅将上游替换为合成回执；未访问18723、外网、LLM或GPU。
覆盖入账、缓存不重复收费、missing usage阻断、partial/uncertain/reject关闭、
跨reference/contract/task隔离、worker传review与profile再次gate。
默认本地执行限制最初阻断localhost；随后在明确仅loopback合成测试的权限下重跑成功。

既有目标机通过证据已只读核对并保留：

- `integration/checks/L1_P47-f450e0b1e88548d2aeb95d62c650514a/result.json`
- `integration/checks/L1_P48-8831da35e3fa48a29e04b2ec4c0db705/result.json`

两项status=passed，含native build/draft、真实Pi配置合成、managed bwrap加载和哨兵扫描。
它们属于前一快照，不冒充本次新接线已在目标机通过。已完成的真实NCU证据见
`PAUSE_HANDOFF.md`；本轮没有重跑。shared-input ABBA协议保留，改为传入最新
`harness.sandbox.build_command(runtime_paths=...)`，复用USER/LOGNAME，额外runtime依赖仍只读且限于
ld.so.cache/alternatives/localtime。本角色没有修改harness文件。

## 一致发布与无GPU检查

Lead同步manifest列出的23个integration文件及manifest；不覆盖resources/checks结果目录。
另外同步辅助角色拥有的 `agent/runtime_review.py`（manifest含其SHA256）。
该helper在本轮最后远端只读检查时尚不存在，本角色没有改写该文件。
`verify_sync`核对全部源hash与sandbox接口，混合发布返回2。

从 `/data/weiruiyang2024/yjx_kernel` 执行：

```bash
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.verify_sync
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.run_task --check --episodes 1
/data/weiruiyang2024/starmind/.venv/bin/python -B -m unittest integration.test_cpu integration.test_review -v
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.check_native --task L1_P47 --episodes 1
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.check_native --task L1_P48 --episodes 1
```

上述命令不运行campaign/GPU/模型。HTTP测试仅用随机loopback端口与合成上游；
check_native内Pi使用内存SSE夹具，profile只生成命令/资产并执行wrapper --help。

## 两题job已准备，本轮未启动

`pilot-p47.json`、`pilot-p48.json` 均无密钥：C0、GPU0、独立run-id、各1 episode与512k边界。
起点仍为reference+ModelNew alias，无preflight候选参数。两题串行、独立任务目录和账本。
Lead完成当前harness GPU观察修复/验收后，核实GPU0空闲，再通过现有桥设施启动。

Windows现有入口实际要求 `--model` 和 `--codex-bin`：

```powershell
python -B scripts/run_remote_with_bridge.py --model gpt-6.1-sol --codex-bin <Lead已验证的Codex可执行文件绝对路径> --job integration/pilot-p47.json
# 第一题终态且释放GPU后，以相同模型/路径执行pilot-p48.json
```

沿用已验证Codex路径，不凭空填值。high/default/fast=false/ultrafast=false由现有backend固定，
密钥只通过启动设施环境传递。两题结果及真实审核调用usage必须在实际运行后给出证据。
