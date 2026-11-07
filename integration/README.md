# Atrex 单任务接入交接

**用户现要求收尾，准备调整团队框架：停止新增功能、GPU/模型任务和重试，不启动两题pilot。
冻结快照 `runtime-review-c0-e1-ready-03` 的23文件清单本次校验通过。
当前接口、验证、未完成项及已知后台终态见 `PAUSE_HANDOFF.md` 顶部；下方是历史工作记录。**

## 2026-11-08 当前恢复批次：可同步清单与 profiling

用户恢复指令覆盖下方历史暂停记录。此角色只改本地 integration/，未启动 GPU/模型，远端由 Lead 同步。

当前需作为一组同步的源文件（相对 yjx_kernel 根目录）：

```text
integration/common.py
integration/adapters.py
integration/run_task.py
integration/pi_extension.ts
integration/evaluation.py
integration/executor.py
integration/profiling.py
integration/abba.py
integration/abba_worker.py
integration/check_native.py
integration/check_pi.mjs
integration/test_cpu.py
```

`resources.py` 已先交付，Lead 已实机 prepare 成功。随后本角色实际只读运行
`python -B -m integration.run_task --check`：exit 0，problems=[]；Wiki 树
`ed0717b0a710b12205e4c836e3db7b9732c103cb`，Triton 树
`4712a65a3660eb1aa4e34c4a1d4de11d0b68ed49`。
这次使用的是当时远端版本，不表示以下新 build/profile/Pi 路径通过。

**profiling 已恢复为可调用 operation，下面旧记录的“profiling unavailable”已过时。**
Agent 使用真实 native transport：

```bash
python3 -B tools/sandbox.py --kind profile --sync profiles/first
# 需要 source/SASS 时追加 --profile-source
```

- `Evaluation.prepare` 接受固定 profile，拒绝自定义命令、输入/seed、kernel/launch filter、依赖覆盖；
  Profile operation 与 Evaluate/ABBA 各有独立记录，profile 不调用 `_record_episode_evaluation`。
- `profiling.prepare_assets` 在独立模块命名空间调用原 `baseline.resources.profiling_command`，
  `ROOT` 绑定 `vendor/starmind`，仍校验已有 `profile-driver-range.patch`。
  没有调用缺失 `ROOT/baseline` 的原 worker_command，也没假定 super profile 已经跑通。
- `harness.sandbox.build_command` 提供真实空根、私有 proc、禁网、单 GPU 节点与缓存边界；
  本模块增加只读 `/baseline_src/baseline`、`/kernelbench_src`、精确 NCU 安装目录和只读输入。
  `PYTHONPATH=/baseline_src:/kernelbench_src`，`USER=yjx-profile`，补充只读 ld.so.cache。
  可信输入在 `profiles/<id>/inputs`，唯一可写树为 `profiles/<id>/worker`；日志和 launch manifest 留在外侧。
- 原 `kernelbench/profile_driver.py` 执行 10 warmups，随后 profiler.start/stop 包围一次完整 forward；
  原 wrapper 使用 `--set full --profile-from-start off --kill no`，不只挑最快 launch。
  固定 NCU：`/data/weiruiyang2024/tools/nsight-compute/2025.3.1.4/ncu`，诊断超时 1200s。
- Profile 不更改 harness contract，不以 NCU replay duration 代替独立进程 median；
  `all_pass=false/eligible_for_success=false/correctness_measured=false` 是固定输出字段。
  NCU `passed` 仅表示采集成功。完整 correctness、eager/compile 性能和晋升仍由 harness + RecordedABBAValidator 决定。
- 主入口使用 harness 的 CSV+XML UUID/minor 绑定；profile manifest/result 保留 GPU UUID/设备节点/driver、
  候选/参考/合同哈希、NCU executable 哈希、driver 哈希、完整 command 与原始 `.ncu-rep`/CSV/JSON 哈希。
  model 侧可同步小型 profile.json/关键 metrics/identity.json；原始 NCU 数据留在可信 profile 目录。
- `check_native` 只生成 profile 资产/命令，执行 wrapper `--help` 验证 range 参数，**不执行 profile/GPU**。
  同时使用真正 Pi ModelRuntime + extension + models.json，以内存 SSE 合成回执检查参数和 usage 解析；
  此协议夹具不联网、不冒充实测。再在真实 managed bwrap 内重复加载并检查挂载。

本地最新验证：14 项 CPU 测试通过（含 profile 边界构造、hash/hardware 映射、不计 correctness，以及
ABBA 同分配/PID/源码/完整100样本的拒绝测试）；15 个 Python 文件语法检查、Node mjs 语法检查通过。
新目标机 build/Pi/sandbox/profile 配置检查待 Lead 同步执行：

```bash
cd /data/weiruiyang2024/yjx_kernel
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.run_task --check
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.check_native --task L1_P47
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.check_native --task L1_P48
```

这些命令通过之后，才由 Lead 做真实 NCU/两题 C0 验收；本轮不能声称 NCU 实测或原生 pilot 已完成。

### ABBA 实机成本纠正与当前实现状态

已确认旧 executor 用 A/B/B/A 四次调用完整 harness，每轮新进程，不能叫真正 same-allocation。
按 Lead 报告的单个 eager worker 236.46s，旧一轮 ABBA **仅四个 eager worker 即约 945.84s
（15.76分钟）**，还没加 compile、候选和启动成本；这不是新代码实测。
对 V0 anchor + candidate，旧四行会累计 12 个 harness worker、112 次大尺寸随机输入生成
（anchor 每次22、candidate每次34），不应把100次GPU median的毫秒数当整体成本。

当前 `abba.py/abba_worker.py` 已替代这个四次完整评测循环：

- 本任务 Executor 持有已完成完整门控的回执；复用前验证候选/参考/合同/seed/GPU UUID、
  git_commit、所有 harness Python 哈希、原始结果哈希及参考输出哈希。缺少门控时先各做一次完整检查；
  失败不启动比较。不会跨任务/跨run加载其它结果，不降低随机输入或边界门槛。
- 额外比较在单个 bwrap worker 内创建一次计时输入，按原生 verification_schedule 做 A/B/B/A；
  四行共享同一 device allocation，调用原 `harness.worker.timing`，每行10 warmups/100 samples/
  L2清理/同步后end event/median。每行检查输入未变、输出与已绑定reference一致；custom行复用
  dispatch_guard、Kineto trace与trace_audit，raw samples/trace/进程/分配身份均保留。
- `measurement_protocol=gated_single_process_shared_input_abba_v1`，不再用不同分配冒称 same-allocation。
  完整数值验收依然是之前的独立进程合同，主性能仍是 candidate_1 独立复测，ABBA仅决定原生晋升。
- **尚未实机运行这个新 GPU worker。** 当前只证明 CPU协议测试及接口源码核对；Lead/Verifier
  必须在统一同步后核验 GPU 单分配/计时/输出证据。新墙钟成本未知，不预填性能数据。

本轮 source 集合已包含 profile 与 ABBA 的依赖；不要仅同步 run_task/check_native 而漏掉新模块。
先拿到原生 build/Pi 的离线证据，再由 Lead 统一安排 GPU。当前 check_native 只准备 ABBA请求，
不会用合成完整门控冒充实际门控来运行比较。

## 2026-11-08 恢复：Gitlink 资源修补（Lead 可先同步）

服务器只读核实：Wiki 的 `3rdparty/KernelWiki` 固定为
`2777d18ffb3a3d682d8f25a3e3b8864d925a5ff1`，
`3rdparty/modern-gpu-programming-for-mlsys` 固定为
`1949bde833c8e0f9081f751d99787a63a6526bf1`。
`git submodule status -- gpu-wiki` 两项均带 `-`，两个目录实际为空。
Triton HEAD 为固定的 `8007685889ad2c5bf8bafa5e0a34ea259d4915f5`，该树无 gitlink。
Wiki 主树包含两个 records/index.json 和三个 query 脚本；只读搜索 tools/*.py
未发现两个子模块的直接引用。查询运行尚未验证。

`resources.py` 现在按源目录实际范围导出：schema 2 的 `submodules` 为每个 gitlink
记录 commit、source_initialized、materialized、coverage 和（已物化时）子树/逐文件哈希。
当前两个目录保留为空，标记 `uninitialized_empty_source`；这不表示下载了其源码，
也不宣称递归子模块完整。Git 树校验使用 gitlink 的 mode 160000 + commit，
不再把空目录当普通 Git tree。已初始化子模块会从精确 gitlink commit 递归 archive，
不复制 .git 或未提交文件，不改/初始化 starmind；缺少所需对象时明确失败。
校验同时拒绝未物化目录意外出现文件和已物化子树内容变化。

本地 `python -B -m unittest integration.test_cpu -v`：8 项通过（Python 3.11.13），
新增真实本地 Git 对象的空/已初始化 gitlink 导出、子树哈希及篡改检查；无网络/GPU/模型。

Lead 先同步 `integration/resources.py`、`integration/test_cpu.py` 和本说明，再执行：

```bash
cd /data/weiruiyang2024/yjx_kernel
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.resources --prepare
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.resources
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.run_task --check
```

上次拒绝发生于创建 destination 之前，可直接重试。若目标现已存在，则先检查保留现场，
不要覆盖。此角色未运行新版远端 prepare，未更改远端。

本轮另已执行旧版远端只读 `integration.run_task --check`：Python 3.12.14、
Node v22.23.2、Pi 0.85.1、torch 2.9.1+cu128、triton 3.5.1 及 native 类型/签名均匹配；
唯一 problems 为缺少资源 manifest。该检查尚不执行 build/extension/sandbox。

### 同轮接口审计与下一道检查

- `baseline.light.build`、`LoadedProblem`、`CampaignRuntimeSettings`、`AgentOptions`、
  `EvaluationPlan`、`RuntimeServices.experiments`、`RecordedABBAValidator` 的构造参数已对照
  固定远端源码。timeout 由 2 repeats × 2 sides × 7800s + 原生 overhead 推导；不走 Agate typed jobs。
- **已修复 managed draft 的启动阻塞**：baseline.Draft 返回额外保护路径
  `tools/sandbox_native.py`，但 pinned `aka/light/agent/sandbox.py` 只接受固定工具名、技能目录
  或候选源路径，`tools/*` 又不属于候选源路径。现在直接发布原生 `tools/sandbox.py`，
  用本模块 Draft seam 保留 EpisodeWorkspace.prepare_session 和原生资源安装，删除不兼容的中间路径。
  仍由 Evaluation.prepare 拒绝 profile/dev/非 full 请求；没有另写 agent 或测量循环。
- **已修复 V0 事实被静默过滤**：`workspace/versions.py:FACT_FIELDS` 不保留未知顶层字段。
  reference-anchor、eligible_for_success=false、all_pass=false、证据路径及 record ID
  移到保留的 `quality_gate` 对象内。V0 仍只作为 reference，不算 custom 成功。
- Pi0.85.1 的 `openai-completions.js` 确实导出 `streamSimple`；配置解析器支持 `$YJX_PROXY_TOKEN`。
  这里 **需要 `$` 前缀**：裸 `YJX_PROXY_TOKEN` 会被当成字面 API key；也支持 `${YJX_PROXY_TOKEN}`。
  新 `check_pi.mjs` 调用真实 `loadExtensions`，检查 provider 注册、high 和 context 标签；禁网、禁 jiti
  文件缓存，不调用 stream。**当前仅 Node 语法检查通过，真实加载尚未执行。**
- 缓存：生产 Agent、Wiki 子调用、离线检查均显式传 `JITI_FS_CACHE=false`、
  `NODE_DISABLE_COMPILE_CACHE=1`；环境过滤不透传 `NODE_OPTIONS`、`NODE_COMPILE_CACHE` 或
  `JITI_CACHE_DIR`。已只读确认安装的 JITI 从 `JITI_FS_CACHE` 读 JSON 布尔值。
  常规 XDG 缓存在任务目录，bwrap 内 TMPDIR=/tmp 为沙箱 tmpfs；不允许缓存落入 starmind。
  新增缓存环境测试后，本地总计 **9 项通过**，无 GPU/模型调用。
- `HostSessionTranscripts` 的 Pi 分支仅选择本 session 的 `sessions/**/*.jsonl`，排除路径 symlink；
  shared process guardian 的注册/退出记录只有 PID/角色/状态/时间，没有环境或 argv dump。
  bwrap 环境通过匿名 FD 传递。原生 capture 仍保存 stdout/stderr/transcript，
  这些源码观察不证明任意生成工具输出不会泄漏 token，完整真实会话审计仍待执行。
- 内层速度设置已只读核对 `agent/codex_backend.py`：default、fast=false、ultrafast=false；
  integration 的运行 manifest 现显式记下相同参数，不给桥发送不支持的额外字段。

Lead 同步本轮全部 integration 源文件后，在资源准备成功的基础上执行：

```bash
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.check_native --task L1_P47
/data/weiruiyang2024/starmind/.venv/bin/python -B -m integration.check_native --task L1_P48
```

每次独立进程，证据留在 `integration/checks/<task>-<uuid>/`：真实 build、原生 draft、
Evaluate/ABBA 参数、V0 facts、真实 Pi loader、bwrap Node version 和 capture 哨兵扫描。
不调用 campaign.run、不使用真密钥、不查询/占用 GPU、不生成模型请求。
该检查的 proxy 仅为不可用的 localhost:9 和随机合成哨兵，绝不是模拟实验结果。
尚未执行的检查不算已通过；如果失败，result.json 保留失败类型，终端 traceback 定位具体接口。
不要用 `python -O` 跳过检查断言。成功也只证明离线路径，不证明实际模型/GPU/完整 capture 链。

本轮把本地检查脚本经 SSH stdin 直接执行的动作被自动审批拒绝（源码外发路径未获确认）；
未绕过或上传。本检查按用户要求交 Lead 统一同步后执行。

两题离线检查及 Lead 的 harness 单卡验收通过后，沿用下方 job 模板分别启动 L1_P47 与 L1_P48，
每题独立 run-id，串行占同一已检查空闲卡。Lead 通过现有
`scripts/run_remote_with_bridge.py --job <本地JSON>` 启动，密钥由该设施环境传入。
C0 无 initial-candidate 参数，只从 reference+ModelNew alias 建 V0；不能读取 preflight 候选。
第二题使用新的任务目录和 usage 账，不把第一题运行产物挂进第二题。

C1–C3 留在显式拒绝状态。后续接口依据 `memory/BACKEND_INTERFACE.md`：
Lead 需固定题前 snapshot/current_task_id/query、tokenizer 注册或 model 口径、C3 seed 与 C2 receipt；
只把 require_*_ready 返回的原文绑定到同一 Pi context 位置，在可信 proxy 出站边界以 request ID
调用 record_injection，不能把快照/审计目录挂给 Pi。此轮未实现或声称这些钩子可运行。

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
