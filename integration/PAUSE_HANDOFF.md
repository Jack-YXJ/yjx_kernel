# 当前收尾交接：停止新增工作，保留一致快照

用户要求收尾，准备调整团队框架。本角色停止新增功能、GPU/模型任务和重试，不启动两题pilot。
本次只核对已有状态并保存交接；下面早期暂停记录作为历史证据保留，不覆盖此节。

## 当前接口与快照

- 冻结快照：`runtime-review-c0-e1-ready-03`，`sync-manifest.json` 列出23个integration文件及hash，
  并固定外部依赖 `agent/runtime_review.py` 的hash。
- 本次收尾实际执行 `python -B -m integration.verify_sync`：status=verified、23文件、failures=[]。
  源文件和清单不再修改；本次仅更新交接文档。文件已保存，本角色没有代Lead提交或统一发布。
- Runtime审核接线：可信Executor静态扫描 → 同任务review_static helper → BudgetProxy.call_model。
  主求解/Wiki/compaction/审核共用512k请求边界与usage账本；硬reject不能覆盖，cache hit不重复入账。
  review传给harness.evaluate及profile并再次校验；不向Coding传审核优化建议，最终Verifier独立。
- 入口支持 `--episodes 1|3`，默认3；首次成本pilot两个job显式选1，使用e1独立run-id。
  CampaignRequest/max_iters、episode-limit.json、提示词、Pi环境及manifest统一；不同预算分组不混算。
- 继续复用ManagedCampaign/PiAdapter/RecordedABBAValidator、原NCU full-forward driver。
  Shared-input ABBA与最新sandbox runtime_paths/USER/LOGNAME接口保留；本角色没有改harness。

## 已有验证与未完成

- 本地最近完整验证：24项CPU测试通过（4.600s），19个Python文件语法检查、Node mjs语法及diff检查通过。
  审核HTTP测试仅loopback+合成上游，不是真实模型调用或账单。
- 既有两题原生build/Pi/沙箱通过记录、已完成真实NCU记录见本文件后文及 `RUNTIME_REVIEW_HANDOFF.md`。
- 本角色尚未取得本快照目标机e1复验、真实Pi/运行时审核usage、两题pilot与新版共享输入ABBA的GPU验收证据。
  不能把旧快照的build/Pi通过或NCU成功当作这些事项完成。
- `pilot-p47.json` / `pilot-p48.json` 只是已准备的job定义，当前禁止启动。
  后续由Lead在新团队框架及用户恢复指令下决定同步和执行。

## 本次收尾实际后台查询

- 本角色无后台GPU/模型任务；早前NCU守护2812245、控制2812246已退出，GPU lease已结束。
- 本次只读查询 `scripts/remote_job.py status preflight-sum-a1-v5`：
  status=completed、returncode=0、process_live=false；wrapper PID2835836、child PID2835837；
  2026-11-08 05:08:05 Perth启动，05:20:54终态，wall_seconds=769.1325489400188。
  日志：`/data/weiruiyang2024/yjx_kernel/runs/jobs/preflight-sum-a1-v5/`。
- 上述是作业终态，不是本角色对v5正确性/性能结果的独立复核。本次没有停止/重启该作业，
  也未检查或声称其它角色所有后台进程均不存在。

---

# 早期暂停交接：NCU 已完成

用户明确要求暂停。此角色不再启动新任务/GPU/模型/重试，不继续 runtime review 接线或新功能。
本文件只保存截至暂停前已经观察到的事实；没有为本次暂停重新启动或补跑任何操作。

## 已完成的 GPU0 profiling

- 输入：`runs/preflight-sum-20261108-a1/candidate.py`，SHA256
  `5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`。
- 参考 SHA256：`537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab`。
- 使用已有独立 review：`reviews/preflight-sum-20261108-a1-review.json`。
  原 `require_clear` 实际检查通过；没有覆盖 reject，没有调用任何审核模型。
- 远端结果根：`/data/weiruiyang2024/yjx_kernel/runs/profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1/`。
- 守护 PID：2812245；控制进程 PID：2812246；曾观察到 GPU worker host PID：2812305。
  最后实际检查这些 PID 已退出，GPU0 无 compute 进程、14 MiB、0% 利用率。
- `state.json`：`status=completed`、`worker_exit_code=0`、`execution_failure=null`、
  `elapsed_seconds=45.785554000001866`、`gpu_lease_released=true`。
- 后台启动命令由 `integration.profile_once --launch` 生成，使用独立 session、重定向stdio；
  外层 `/usr/bin/timeout --signal=TERM --kill-after=5s 595s ...`，包含kill grace不超过600秒。
  控制器内部570秒deadline，复用 baseline.run_process 的进程树清理。
- 持有并已释放两把项目锁：`.cache/integration/GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837.lock`
  与 `.cache/baseline1/GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837.lock`。
  暂停前已实际通过非阻塞 flock 获取/释放检查。
- GPU：NVIDIA A30，UUID `GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837`，driver 580.105.08。
- NCU 安装路径 `/data/weiruiyang2024/tools/nsight-compute/2025.3.1.4/ncu`；
  实际 `--version` 输出 **2025.3.1.0 (build 36398880)**。不把安装目录名冒充实测版本。
- 原 full-forward driver 在10次warmup后包围一次逻辑完整forward；采集到2次 `_reduce_rows` launch，
  每次51个NCU replay passes、1701项全量metrics。
  两次NCU duration分别10435.04us和88.16us，DRAM throughput分别88.9%和85.33%。
  这些是profile/debug测量，**不是正确性通过、harness median或速度比成绩，也不是正式C0候选**。
- 本次无 LLM 请求、无 campaign.run，无新/重复候选生成。KernelBench导入曾尝试获取
  LiteLLM价格元数据，因沙箱禁网失败并回退本地表，原始warning保留；这不是模型请求。

## 证据（均在上面的结果根）

- `launch.json`、`state.json`、`controller.log`、`stdout.log`、`stderr.log`。
- `gpu-before.json`、`gpu-before.xml`、`ncu-version.json`、`frozen-code.json`、`profile-launch.json`。
- `independent-review.json`、`static-review.json`、`static-findings.json`。
- `worker/profile-boundary.json`、`worker/mountinfo.txt`。
- `worker/report/ncu.ncu-rep`：约2.2MiB，SHA256
  `1b445b67c3005df24aa5a66d5e2dd0e7c4788e6d31945d3d5bde07a6d42e3814`。
- `metrics-full.csv`：约127KiB，SHA256
  `9d1a8aa66f7650bb13199e2d01777884326d33662e7fab6f7fcd6a86a98c7ce9`。
- `all-kernel-metrics.json`：约429KiB，2个launch各1701项metrics，未截断；SHA256
  `712c3b5f6bfb29aa853d628042e054480f24ee0684efae28a8573439043c792b`。
- `export.json`（同一原始report的CPU全量CSV导出命令/exit0）、`export-stderr.log`、`profile-result.json`。

原生公开PROFILE_JSON有响应大小限制，完整metrics以CSV及all-kernel-metrics.json为准。
CPU准备证据另在 `runs/profile-preflight-p47/cpu-6f170b0682dc4f8ebbb90cae90288d8f/`，不算GPU成绩。
v1–v4证据没有修改。harness已有文件没有由本角色修改。

## 源码与未完成事项

本次GPU授权后只同步了本角色 `integration/profiling.py`（增加trusted review参数）
及新增 `integration/profile_once.py`。其它integration文件的远端版本由Lead之前的同步决定。
旧 `sync-manifest.json` 是早先快照，**不覆盖随后未统一发布的runtime review改动**。

暂停前本地已写入、尚未完成集成验收的runtime review接线：
`static_review.py`、`budget_proxy.py::call_model`、`adapters.py`、`executor.py`、
`worker.py`、`run_task.py` 及 `profiling.py` 的review传递。
helper接口已读到 `agent.runtime_review.review_static(...)`，仅通过任务BudgetProxy回调记账；
未运行真实审核模型，没有完成本接线的专项测试。辅助角色报告的14项测试不能当作本接线已通过。

最近一次本角色实际CPU测试：`python -B -m unittest integration.test_cpu -q`，14项通过，
1.052s；profile_once/profiling语法检查通过。没有因此宣称原生build/Pi/ABBA或正式两题pilot已完成。
这些后续工作必须等待用户再次恢复；暂停期间不继续。
