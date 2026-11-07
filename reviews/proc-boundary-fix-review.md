# 私有 procfs 边界修复：独立核验通过，可进入 v3 工程验收

2026-11-08 03:48:38 Perth。仅在 reviews/ 写入；Verifier 未运行GPU、LLM、bwrap或候选，未改 harness。**认可当前边界修复用于 v3 工程验收。不是正式合同冻结，不是 KernelBench 成绩。**

## 当前实现与测试

命令：`C:/Users/LanTF/miniconda3/python.exe -B reviews/test_proc_boundary_review.py`，工作目录为项目根目录。实际退出码0；8项既有隔离测试通过，0失败/0错误；导入前至结束源码哈希一致。日志 `reviews/proc-boundary-cpu.log`，逐文件哈希与结构化检查 `reviews/proc-boundary-cpu.json`。

受测 `sandbox.py` SHA256：`92b1e571f2b2a5c1a58186ce6e342b771ee337b6e2f8d07737ae3be7acdaf858`。

不仅检查源码文字：从保存的**实际 v2 eager.inputs/launch.json** 重建 build_command 参数，用当前实现生成完整命令及 mount 清单，精确断言：

- 当前命令等于实际v2命令仅删除 `--remount-ro /proc`。
- 当前 mount 清单与实际v2完全相等，没有新增宿主可写路径或其他GPU节点。
- `--unshare-all`、`--proc /proc`、root/dev只读、cap-drop ALL、清空环境保留。
- /input、/harness_src、Python环境与宿主依赖仍只读；没有bind宿主/proc；普通可写绑定仍仅该worker输出及shm。
- 实际单卡UUID环境与设备节点未变，模型/worker启动参数未变。

独立命令重建使用已存在证据和纯CPU函数，没有执行重建出来的命令。它证明命令与边界配置没有额外变化，不代替新运行的mountinfo/namespace检查。

`contract.py`、`contract.json`、`worker.py` 哈希均与恢复时独立核对一致；数值输入/容差、5随机+4边界、10/100 median、eager/compile及candidate_1主分数没有改变。当前evaluate.py也保持v2的映射修复版本。新增manifest的proc说明记录了实际隔离变化。

## 实机探针的独立证据关系

已独立读取 `runs/environment-probes/cuda-namespace-v2/summary.json`，并逐项比对其完整命令。去除输出目录差异后，current/proc_private_writable仅差私有procfs的只读remount；后者真实返回available=true、count=1和GPU张量CPU读回1.0。current、仅dev可写、仅root可写继续Error304。该证据与当前修复精确对应。

ld_cache在bwrap创建只读根下的父目录时失败，未进入CUDA，不能拿来论证CUDA成功、失败或cache无用。诊断v1的错误request挂载同样不构成CUDA证据。详见 `cuda-namespace-probes-review.md` 与原始 `cuda-namespace-probes-evidence.json`。

v1、v2的设施失败分类继续保留，不转换为候选失败；探针不计入KernelBench成功率、speedup、正式pilot或C0–C3比较。CPU测试不是GPU可用证明；此处GPU可用性仅来自Lead已执行、Verifier只读核验的单张量探针，尚不覆盖完整候选。

## 非阻塞文档修正与后续要求

- `harness/INTEGRATION.md:63` 仍写“根、proc、dev目录只读重挂载”，与修复后实现不符。请Lead/Harness将其改为root/dev只读、私有PID namespace内新挂载procfs不作只读remount；Verifier不跨范围编辑。此文档滞后不阻止v3。
- 本次读取的 `harness/test_results/stdlib.json` 仍是旧sandbox哈希的41项记录，不能自动转述为当前修复已通过41项。当前独立证据是上述8项和实际命令等价检查；实现方若补跑全套，应另保留新hash记录。
- v3记录实际HEAD及此sandbox hash，保留新的launch/mountinfo/namespace与只读输入检查，继续全量数值、计时和trace验收。旧v2证据不覆盖。修改了隔离实现这一事实须保留，即使测量合同canonical hash不变。

没有发现需要在v3启动前进一步扩大挂载、关闭隔离或改数值合同的理由。此认可不声称已经完成恶意代码隔离的全面证明或正式联合冻结。
