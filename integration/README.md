# Atrex 单任务接入交接（暂停点）

2026-11-08：按用户要求收尾并暂停。仅修改本地 `integration/`，使用 apply_patch；没有同步服务器、改动 harness/agent/memory、读取 key 文件、调用模型或运行 GPU。代码是**尚未完成原生集成验收的入口实现**，不能作为已跑通的 Atrex 任务或实验结果。

## 已写入的接口

- 入口 `integration.run_task`：重绑 `baseline.config.ROOT/ATREX/KB` 后导入独立 vendor 副本；调用真实 `baseline.light.build` 和 `campaign.run()`。没有另写 agent episode 循环，不调用 `baseline.run` 或其固定 12M/密钥文件预检。
- `adapters.py`：替换模型、提示、资源和验收接口，保留 ManagedCampaign、PiAdapter、Journal、RecordedABBAValidator 与原生晋升状态机。AgentOptions 强制 `sandbox='bwrap'`；只读挂载选定 Node、Pi node_modules、扩展、静态 Triton 与本任务环境说明，没有整个 `.tools` 或 starmind 挂载。
- `executor.py/worker.py/evaluation.py`：复用 baseline Executor 类和进程组、deadline、GPU 锁/干扰检测机制；可信控制进程调用 `harness.evaluate.evaluate`，候选只由 harness OS worker 执行。正式入口不接受初始候选；V0 机械生成 reference+ModelNew 别名，参考锚点保持 `all_pass=false/eligible_for_success=false`。PyTorch custom 不回退为锚点。失败原始 stdout/stderr/harness/晋升证据保留。
- `budget_proxy.py`：任务内主调用、compaction、Wiki 共用可信 HTTP usage 账本。固定 gpt-6.1-sol/high，512000 token 请求边界、3 episodes。SSE 缺尾、缺失/重复/错误模型 usage 都阻止后续请求；实际超额保留并停机。**桥接 CLI 没有严格 provider 级 token 上限；512000 不是保证零超额的硬上限。** `api_usd` 保持未知，不把订阅成本记成已证明为零。
- `resources.py/wiki_runner.py`：完整固定静态 Wiki/Triton 的 Git archive 拷贝与无 `.git` 树哈希验证方案；仅替换 Wiki 无工具意图调用的模型入口，保留上游检索。没有读取原任务历史，没有删静态 Wiki。资源尚未导出、方案尚未在目标机器执行。
- 条件/任务/顺序在可信 metadata；工作目录使用不含标签的摘要，原生模型侧 name 改为 assigned-kernel，共同提示不含 C0/C2；尚需抓取实际 Pi 请求确认整个原生协议没有再次引入标签。C1/C2/C3 当前明确报未接入，不会伪装 C0。

## Lead 所需具体路径

已有只读运行依赖：

```text
/data/weiruiyang2024/starmind/.venv/bin/python                       Python 3.12
/data/weiruiyang2024/starmind/.tools/node-v22.23.2-linux-x64/bin/node
/data/weiruiyang2024/starmind/.tools/pi-0.85.1/node_modules/@earendil-works/pi-coding-agent
/data/weiruiyang2024/yjx_kernel/vendor/starmind/baseline
/data/weiruiyang2024/yjx_kernel/vendor/atrex-kernel-agent
/data/weiruiyang2024/yjx_kernel/vendor/KernelBench
/data/weiruiyang2024/yjx_kernel/vendor/sources.json
```

资源准备的**只读来源**与固定版本：

```text
/data/weiruiyang2024/starmind/third_party/atrex-kernel-agent
  commit 0df128c6598a88176568058f84dfb232fbe735ed
  subtree gpu-wiki, tree ed0717b0a710b12205e4c836e3db7b9732c103cb
/data/weiruiyang2024/starmind/third_party/atrex-kernel-agent/reference-projects/triton
  commit 8007685889ad2c5bf8bafa5e0a34ea259d4915f5
```

目标文件是：

```text
/data/weiruiyang2024/yjx_kernel/integration/resources/manifest.json
/data/weiruiyang2024/yjx_kernel/integration/resources/gpu-wiki/
/data/weiruiyang2024/yjx_kernel/integration/resources/triton-reference/
```

`manifest.json` 记录来源、commit/tree、archive SHA256 和逐文件 SHA256/模式；启动验证所有文件和 Git tree，缺失/变化阻塞。Git 子模块、越界链接或已有目标不自动覆盖，需明确补齐资源。不会建立指向整套 starmind `.tools` 的软链接。

## 恢复后命令（本轮未执行）

先由 Lead 同步整个 `integration/`。以下均从 `/data/weiruiyang2024/yjx_kernel` 执行；缓存/临时路径必须仍在 yjx_kernel，且 `PYTHONDONTWRITEBYTECODE=1`。

```bash
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.resources --prepare
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.run_task --check
/data/weiruiyang2024/starmind/.venv/bin/python -B -m unittest integration.test_cpu -v
```

完整原生 build 和短 CPU 沙箱/模型配置检查通过后，Lead 的 `scripts/remote_job.py` 可使用：

```json
{
  "job_id": "atrex-pilot-p47-01",
  "module": "integration.run_task",
  "arguments": ["--task", "L1_P47", "--run-id", "atrex-pilot-p47-01", "--device", "0", "--condition", "C0", "--order", "pilot"],
  "deadline": "2026-11-11T23:59:00+08:00"
}
```

真实密钥只由启动设施 `environment.YJX_BRIDGE_KEY` 传入，**不要放在 job 文件/命令/文档**。服务固定为 `http://127.0.0.1:18723/v1`。当前暂停期间不要启动正式任务。

任务输出在 `runs/integration/<run-id/task/condition/order 的24位摘要>/`，含 manifest、preflight、budget、原生 workspace/状态、execution/evaluations 和 result。job wrapper 状态仍由 Lead 的 `runs/jobs/<job_id>/state.json` 管理。当前入口禁止已有任务目录续跑，以免未知 usage 被重置；后续需做显式恢复接入。

## 密钥与 capture 审查状态

`run_task` 在导入 baseline/Atrex 前从环境移除 YJX_BRIDGE_KEY，只将值留在可信 proxy 对象。Pi 获得另一个临时、任务范围的代理 token；models.json 仅包含字面环境变量名 `$YJX_PROXY_TOKEN`。生成的命令不含凭据。可信评测子进程不接收桥接或代理 token。

已只读查看 pinned `session_capture.py` 构造路径、`sandbox.py`、`sandbox_launch.py`：capture 记录 prompt/stdout/native transcript，sandbox 用匿名 FD 传环境而非 KEY=value argv。**尚未完整核验 HostSessionTranscripts/shared process guardian 的所有记录路径，也未执行含哨兵 secret 的真实 Atrex capture 测试，因此不能宣称整条 capture 链已经证明无泄漏。** 代理 token 也需要纳入后续日志扫描。

## 本地已完成的必要验证

本地 Python **3.11.13**（不是服务器固定 3.12）：

```text
python -B -c "... ast.parse integration/*.py; import integration modules ..."
  10 个当时已有 Python 文件解析成功，9 个运行模块导入成功；无模型/GPU调用。
python -B -m unittest integration.test_cpu -v
  7 tests, 0.145s, OK
```

测试使用明确的合成协议样本，验证 usage 完整性、未知 usage 阻止重试/恢复、真实数值累加及超额、V0 不算 custom、失败不回退 eager、缺少独立进程证据不通过、模型配置和环境密钥过滤。它们不是实测模型/GPU/Atrex 运行证据。日志摘录见 `validation-local.txt`。

## 未完成，恢复时先核实

1. 服务器 Python3.12 的真实 bootstrap/import/build 检查；目前只读核实了上游源码，没有执行组装后的 build，尤其是 Workflow/Request timeout、EvaluationPlan/gateway job receipt、V0 version record 和 ABBA 消费字段。
2. `pi_extension.ts` 的 Node22/Pi0.85.1 实际加载和兼容配置；没有编译/加载测试，没有真实请求。代理目前缓冲整次响应直到 usage 可确认，需验证超时和断连行为。
3. 两层 bwrap 实测：代理只读依赖可用、禁止写队友目录/读其他 runs；Wiki 辅助调用环境与挂载；harness GPU worker 由 Harness/Lead 验证。代码中强制 bwrap，不存在 none fallback。
4. 完整资源导出及 Wiki 原生查询，含来源映射、版本 trace 和静态资源可用性；不允许通过删除 Wiki 绕过阻塞。
5. 全链路 capture/日志 credential 哨兵检查、模型实际 payload 标签隔离检查。
6. harness 当前合同状态为 pending_lead_and_verifier；新鲜进程聚合、bwrap 与独立复核尚属其他角色工作。本接入没有改合同。
7. 严格单次请求 token 硬上界仍无 provider 保证；当前为可审计的请求边界停止，不应混写为硬预算合规完成。正式付费 API $26 总账不由本适配器替代。
8. C1/C2/C3 检索内容绑定、冻结留出与续跑尚未接入；不是本轮已验证功能。

停止状态：无本角色启动的后台进程、无 GPU/LLM 任务；不删除半成品。等待 Lead/用户恢复。
