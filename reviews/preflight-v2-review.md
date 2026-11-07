# P47 v2：GPU 映射修复认可，CUDA 初始化设施故障

2026-11-08 03:43 Perth。Verifier 只读审查源码、远端日志/结果/隔离清单，独立运行4项既有 CPU 映射测试；没有启动 GPU、LLM、候选或新的隔离进程，没有修改 harness 或服务器文件。

**结论：认可本次 GPU 设备映射修复。v2 已越过 v1 的查询阻塞，但 eager worker 在 CUDA 初始化阶段失败；分类为 infrastructure_initialization_failure / reference_incomplete，不是候选错误。不能计失败速度为1或产生性能成绩。现有合同可继续用于工程验收，尚未正式冻结。**

## 修复审查与 CPU 证据

`sandbox.gpu_binding` 要求 CSV 恰有一行七列且 index 匹配；XML 恰有一个 GPU，UUID 必须与 CSV 相等；minor 必须存在且为非负十进制值，设备节点从 XML minor 构造，绝不以 index 猜测。`prepare` 随后仍要求该设备及共享控制节点存在且为字符设备，并仅挂载一个编号 GPU。未知或不一致信息继续拒绝，不回退到其他 GPU。

`evaluate` 移除不受支持的 CSV minor 字段，另查 `nvidia-smi -i 0 -q -x`，保存完整 XML、hash 与两条查询命令，再调用映射校验。该修复没有改变输入、容差、计时和复测合同；v1/v2 比较只有 evaluate.py 与 sandbox.py 两个 harness 源码哈希变化。contract.py、worker.py、contract.json 等保持一致。

独立复跑 `harness.tests.test_gpu_identity`：**4/4通过，0失败/0错误，受测文件运行前后哈希一致**。覆盖 index=2/minor=5、不一致 UUID、缺失 minor、多 GPU/错误 CSV。证据：`reviews/gpu-binding-v2-cpu.log`、`reviews/gpu-binding-v2-cpu.json`。CPU测试没有调用 nvidia-smi 或 GPU。

另已读取 `harness/test_results/stdlib.json` 的41项通过记录与源码哈希；这是实现方测试记录，不冒称 Verifier 重跑41项。原15项合同复核及其覆盖限制仍见 `contract-resumed-review.md`。

本次核对源码：

- sandbox.py：`ad18b76ec9a2ef1b0cb764de00fbb3d040f6acb9f9a1708dc6e8f0a9b2f30e18`
- evaluate.py：`de5df47097e699b9899b5c4352d330ff216b2a063416b1b2ef27c938ba10aff2`
- 评测 commit：`1f3d71aa1c85b5acb50c27fe0532890b5884216f`
- 合同 canonical SHA256：`18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`
- 候选 SHA256：`5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`

结果中的全部8个 harness Python 哈希匹配本地源码；另读取的远端当前核心源码也匹配本次结果。CPU4项测试只绑定上述版本，不自动覆盖之后的设施修订。

## v2 实际结果

wrapper PID2781936、child PID2781937；03:42:24.820538启动，03:42:27.821456结束，约3.002秒，退出码1。`status=reference_incomplete`、`reference_valid=false`、`workers={}`、speedup 两项均 null。

v2 保存的 XML hash 与结果一致：`9b31bf6016e538a271079dc37bd851e3d4ec7a14a021ba9cfc7684cc29c8e11f`。XML UUID=`GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837`，minor=0，与 CSV、结果 gpu_binding、launch 环境和 `/dev/nvidia0` 挂载一致。**v1 的设备查询问题在 v2 中已实际解除。**

eager stderr 的关键证据：

```text
CUDA initialization: Unexpected error from cudaGetDeviceCount()
Error 304: OS call failed or operation not supported on this OS
harness.contract.EvidenceError: Exactly one visible CUDA device is required
```

堆栈来自 `/harness_src/harness/worker.py` 的 `run()`，在 `torch.cuda.is_available()` 检查处终止，早于 `load_module(request['source'])`。因此 Python、harness 与 PyTorch 已加载，不能笼统称“Python loader 未启动”；也不能断言“没有装 CUDA”或已找到具体缺失库。当前明确阻塞是隔离内 CUDA 驱动初始化/设备枚举报 OS 错误，底层具体系统调用原因仍未确定。

存在 eager/mountinfo.txt，控制流表明已执行前置只读、单卡节点、网络接口探测并到达 mountinfo 保存步骤。mountinfo 佐证只读 tmpfs 根、proc、dev，单张 `/dev/nvidia0` 加共享控制节点，以及工作输出与 shm 的可写挂载。`isolation.executed=false` 是控制器在 `_run_worker` 完整成功返回后才置位，因此**不能用这个标志否认 bwrap 已进入 Python worker**。同时没有成功 worker.json，不能扩大为整个隔离验收已通过。

eager 目录无输出 `.pt`、无计时、无 worker.json；compile/candidate_0/candidate_1 尚未执行。5随机+4边界、10/100中位数、eager/compile比较、独立候选复测及候选 trace 均没有动态结果。

## 给 Lead/Harness 的具体建议

1. 保留v2为设施失败，用同一隔离边界开展最小驱动初始化诊断，由Lead运行；Verifier不启动该诊断。定位 `cudaGetDeviceCount`/驱动初始化失败时的实际库路径及失败的文件访问、ioctl或其他系统调用。若需系统调用跟踪，只记录此受控无凭据进程，日志留项目目录。
2. 检查真实 `libcuda.so.1` 的加载路径、驱动依赖和必要驱动元数据在隔离内是否可见，以及设备节点访问权限。现在的日志不能在“缺路径、权限、namespace行为、驱动依赖”之间唯一归因；不得直接认定其中某一个。
3. 若证明确有缺失路径，精确增补只读允许项并保留证据；继续只暴露GPU0、禁网、清理环境、隔离输出，不能移除bwrap或挂整个宿主根作为修复。若涉及隔离策略修订，应单独记录实际源码/hash及范围，不把它伪装为零变更。
4. `observe_boundary` 目前只在 worker 完整返回时才通过 worker.json 报告，初始化失败会丢失结构化阶段信息。建议保存独立的阶段/设施失败证据，记录 failure_stage=CUDA initialization 及已完成的只读/设备/网络检查；不能在缺少这些文件时声称已实测记录。
5. 取得设施修复证据后使用新的 job/output 重试，metadata 绑定新评测 HEAD。v1、v2都不进入候选成功率/性能统计，不覆盖原证据；后续仍按原完整动态验收清单核对。

原始远端文件内容与每份 hash：`reviews/preflight-v2-remote-evidence.json`，只读采集程序：`reviews/read_preflight_v2.py`。本报告区分已观察事实与诊断建议，不把推测记作实测结论。
