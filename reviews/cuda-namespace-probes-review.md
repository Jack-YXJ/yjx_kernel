# CUDA 隔离探针独立复核：仅取消私有 procfs 只读重挂载即可通过当前 smoke

2026-11-08 Australia/Perth。Verifier 只读读取 Lead 的诊断脚本、两组探针 summary、完整启动命令与原 v2 证据；未执行探针、GPU或LLM，未修改服务器或 harness。原始证据见 `cuda-namespace-probes-evidence.json`，结构化复核见 `cuda-namespace-probes-review.json`。

**v2仍为设施失败，不计候选失败或性能。当前实机探针支持的最小有效变更是：仅删除私有 `/proc` 的 `--remount-ro /proc`，保留其余隔离边界。认可 Lead/Harness 将此变更作为后续工程验收修复；这不是正式冻结或 P47 正确性/性能验收。**

## 实际探针结果

下表来自 `runs/environment-probes/cuda-namespace-v2/summary.json`，实测时间为03:46:11–18 Perth。

| 变体 | 退出码与真实结果 | 解释 |
| --- | --- | --- |
| current | 2，available=false，count=1，Error304 | 复现隔离内CUDA初始化故障；单独count=1不证明可用 |
| ld_cache | 1，bwrap不能创建 `/etc/ld.so.cache` 父目录：只读文件系统 | 未进入CUDA，无法判断loader cache是否影响CUDA |
| proc_private_writable | 0，available=true，count=1，GPU tensor回CPU输出1.0 | 单独取消私有procfs只读即通过本次实机smoke |
| dev_private_writable | 2，available=false，Error304 | 仅放开私有/dev不足 |
| root_private_writable | 2，available=false，Error304 | 仅放开私有根不足 |
| legacy_mount_semantics | 0，available=true，count=1，输出1.0 | 多处放开的组合也通过，但不是必要的最小变更 |

诊断 `cuda-namespace-v1` 的六例均因错误地将只读 `eager.inputs/request.json` 改成不存在的变体路径而在bwrap启动阶段失败；不作为CUDA条件对比证据。这是**诊断v1**，与先前因minor查询失败的**P47 preflight v1**分开记录。

## 已验证的单变量关系

直接比较记录的完整命令，将不同 `/work` 宿主目录统一为占位符后，`current` 与 `proc_private_writable` **只有两项参数删除：`--remount-ro /proc`**。已用精确列表断言验证，而非仅根据变体名称推断。

其余保持相同：`--unshare-all`、私有 `--proc /proc`、`--cap-drop ALL`、空环境、只读根与/dev、宿主依赖及源码/input的ro-bind、单张 `/dev/nvidia0` 与共享控制节点、CUDA UUID绑定、独立可写 `/work`/shm。探针代码真实执行 `torch.cuda.is_available()`，成功时在CUDA上构造张量并回传CPU值；成功结论来自服务器实测stdout/退出码，不来自CPU单元测试。

“最小”限定为本次已测挂载变体，不证明不存在更细粒度的proc子路径修复，也没有定位到某一条底层系统调用。无需为获得未知的完整驱动根因而阻止下一次工程验收。

## 修复范围与后续验收

1. 建议只移除私有procfs只读重挂载，不采用legacy组合，也不放开宿主根、整台服务器设备、宿主依赖或原始证据目录；不需要为本次成功路径额外加入ld.so.cache。
2. 这是隔离实现的真实修订，需要记录新代码/hash、评测HEAD与原因，并更新“proc只读”的旧说明。输入规模、固定容差、5+4、10/100/median及候选复测不变，不能把“数值合同不变”写成“隔离机制完全未改”。
3. 新运行仍应保留mountinfo、namespace、环境、设备节点与只读输入探测，核验/proc是新进程的私有挂载，而不是绑定宿主/proc。procfs是内核接口；取消只读不等于允许写宿主普通文件，但也不能据此声称任何proc接口风险均已排除。
4. 以新job/output运行完整P47工程验收，继续核对两轮5随机+4边界、eager/compile、10/100原始样本与median、固定candidate_1独立复测和全部trace。当前smoke只证明该隔离配置能初始化CUDA并完成最小张量操作，不证明Triton编译、完整P47或性能可用。

## 原证据完整性

重新读取 P47 `harness-result-v2.json`、`eager.inputs/launch.json`、`eager/stderr.log`，三份SHA256均与上一轮独立采集完全一致。探针使用独立输出目录；记录的启动命令仍将原始request/source/contract只读挂载，未将v2目录作为可写工作目录。原v2结果、失败分类和缺失动态证据保持不变。
