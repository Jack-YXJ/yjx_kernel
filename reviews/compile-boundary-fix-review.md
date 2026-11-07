# 编译设施修复独立复核：固定身份与三个只读路径可用于v4

2026-11-08 04:03 Perth。**认可当前修复用于P47 v4工程验收。** 当前证据是Lead已执行的tiny compile探针、Verifier只读核查与10项CPU隔离测试；不是完整P47、KernelBench成绩或正式冻结。Verifier未运行GPU、编译器、LLM或候选，未改harness或服务器，仅在reviews保存证据。

## 输入来源先行结论（供成本估计）

固定KernelBench HEAD `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`、队友HEAD `e09fc766c2177445ae6190a4cda01f3c342b535a` 对应P47正常路径未设置default_device=cuda。原题torch.rand不指定device，在CPU生成，然后由_process_input_tensor或参考计时入口to CUDA。已查74个Python文件没有默认设备设置命中；源码行号和hash见 `input-generation-review.md`。

本项目worker还完整D2H拷回输入检查未被修改。完整成功评测预计34次约7.998GiB大输入生成，H2D+D2H逻辑输入流量约543.867GiB；这是源码推导，不是实测带宽、耗时或API成本。当前v3只完成eager，不能把全流程估算写成v3已消耗。CUDA generator需要输入合同修订，当前合同/seed保持不变。

## 探针证据

原始来源 `runs/environment-probes/compile-namespace-v1/`。本地逐文件内容与hash见 `compile-namespace-probe-evidence.json`。三个单例result与summary逐项一致，完整命令经输出目录归一化后仅包含声明的新增身份变量/只读路径差异。

| 变体 | 真实结果 | 限定结论 |
| --- | --- | --- |
| current | exit1，getpwuid找不到1039 | 复现v3的固定缓存用户名阻塞 |
| cache_identity | exit1，`/etc/ld.so.cache`不存在，`/sbin/ldconfig -p`失败 | 用户名修复有效推进；还有动态库发现依赖缺失 |
| identity_and_runtime_files | exit0，`compiled=true, first_value=1.0`，stderr为空 | 固定身份加三项只读依赖的组合能够完成本次tiny编译和GPU运行 |

probe为 `torch.compile(lambda x: sin(x)+1.0, backend='inductor', mode='default', fullgraph=True)`，输入CUDA zeros(1024)，同步后读取第一个值。它使用与合同一致的compile选项，但shape/计算/核查范围是微型诊断；仅核对首元素不等于完整数值测试，更不是P47归约或候选通过。

`ldconfig -p`错误说明缺失缓存的直接阻塞。`ld.so.cache`、`alternatives`、`localtime`是在同一个变体中一起加入，因此认可的是这组窄只读配置；**没有逐项消融证明三个路径各自必要，也不声称这是绝对最小集合**。此前cuda-namespace-v2中的ld_cache因挂载顺序失败，与本次成功证据不同，历史结论不改写。

## 当前实现与独立CPU检查

实际命令：`C:/Users/LanTF/miniconda3/python.exe -B reviews/test_compile_boundary_review.py`，项目根目录执行。10项既有sandbox测试全部通过，0失败/0错误，退出码0，导入前至结束hash一致。

当前受测sandbox SHA256：`484aae0afcaa8a70a04cef0507928f922fb32c1cd8587a222d2d5b1cf33a3b73`。记录在 `compile-boundary-cpu.log/.json`。

从真实v3 compile launch重建当前完整命令，剥去新增项后精确等于旧命令；mount清单也仅增加三项ro-bind。核验结果：

- USER/LOGNAME固定为yjx-worker，没有继承宿主用户名/凭据或挂passwd。
- runtime_paths白名单恰为 `/etc/ld.so.cache`、`/etc/alternatives`、`/etc/localtime`；拒绝整个/etc。实际prepare只加存在项。
- 三项挂载置于root只读remount之前，避免此前ld_cache变体创建父目录失败。
- 私有procfs、unshare-all、clearenv、cap-drop、只读root/dev、只读源码/输入/依赖、单GPU和/work独立缓存保持。
- worker.py、evaluate.py、contract.py与contract.json哈希与v3一致，输入与数值/计时合同没有改变。

采集探针时远端sandbox仍是92b1e571…版本，本地修复为484aae0a…；这与Lead准备同步的阶段相符。不能把本地测试冒称远端已换版本：v4的实际launch、源码hash和评测HEAD应绑定同步后的版本。此为版本记录要求，不是要求额外GPU通过才能启动v4的循环门槛。

v3原结果继续保留为reference_incomplete/设施失败，候选未执行，speedup=null。后续v4由Lead确认既有进程终态后自行启动；Verifier不重启任务。完成后按全部5+4、10/100、eager+compile、两个候选进程及trace/隔离证据验收，不能以tiny compile替代。
