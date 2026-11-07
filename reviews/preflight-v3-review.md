# P47 v3 独立复核：eager证据成立，compile初始化设施失败

2026-11-08。**v3已终止，status=reference_incomplete；eager完成，compile在初始化Inductor时失败，两个候选进程均未开始。裁决为设施失败，不计候选失败、不填speedup=1、不认证完整性能对比。**

本轮只读采集，输出张量仅以 `map_location='cpu'` 读取；显式屏蔽CUDA，没有运行GPU、模型、候选或LLM，没有改源码/seed/远端文件。原始证据 `preflight-v3-remote-evidence.json`，CPU张量检查和依赖源码片段 `preflight-v3-cpu-artifacts.json`，结构化复核 `preflight-v3-review.json`。

## 终态和版本

- job：preflight-sum-a1-v3；wrapper2786789、child2786790；03:49:22.218498启动，03:53:24.259313结束，约242.042秒，退出码1。
- 只读ps快照中wrapper、child及已记录eager launcher2786798均不存在；没有启动替代任务。此快照不代替Lead对其他可能进程的现场检查。
- eval commit `58ad9ce8fc70490259ff331d16f7dbd9bb4ce188`；generation commit仍为63b746e…；preflight用途保持。
- 合同canonical `18f4995c5a03b0e4ea62c96f3e4ef25858463e026e68c0374726fd529c1323df`，候选 `5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f` 均匹配；结果8个harness源码hash与本地一致，sandbox为已审92b1e571…版本。

## 已独立核验的eager部分

- 两轮各5随机+4边界，共18例；全部id/seed/shape/dtype与预先保存计划完全相同。请求计时case为r0_case0，没有选择新seed。
- 18个输出和post_timing文件存在。逐例SHA256与worker记录一致，原始worker.json与总结果一致。
- CPU读取全部18个输出，均float32、有限值、shape=`[batch,1,cols]`。计时后输出与r0_case0输出逐元素完全相同，固定atol/rtol=1e-4比较也通过。没有重新在CPU生成8GiB输入或重算整个参考归约；不把输出格式/一致性核查写成完整独立参考数值重算。
- warmup=10，100个CUDA-event样本均有限且为正；独立重算median=`10.692095756530762 ms`，与记录一致。100个同步墙钟样本合法，median=`10.707103967433795 ms`；L2 flush=268435456。
- eager wall_seconds=`236.45973639999283`。该墙钟包含输入准备、检查等，不能全部归因于kernel，也不能归因于CPU rand一个阶段。

这些是**单个eager基线的部分工程证据**，不是P47候选性能或KernelBench成功成绩。compile没有输出/计时，候选没有5+4结果、独立复测或trace；因此总reference_valid仍false，speedup两项保持null。

## 私有/proc修复的实机边界

eager mountinfo显示 `/proc` 为rw的新procfs、根和/dev仍ro；launch使用 `--unshare-all` 和 `--proc /proc`，没有绑定宿主/proc。依赖、/input和/harness_src保留只读，只有GPU0编号节点及必需共享控制节点。worker记录只读探测通过、网络接口仅lo、GPU节点仅/dev/nvidia0，并记录user/mnt/pid/net namespace ID。

这把此前“单张量探针可用”推进到了“该隔离配置下完整eager输出和计时已运行”的实际证据，但仍不把一次成功扩写成完整恶意代码隔离证明或正式联合冻结。

## compile具体阻塞与最小修复建议

堆栈停在 `worker.py:136` 的 `torch.compile(...)`，早于compile case循环。实际依赖源码链：

1. `torch/_inductor/codecache.py:2560` 在导入时直接调用 `default_cache_dir()` 初始化precompiled_headers目录；即使已经设置TORCHINDUCTOR_CACHE_DIR，也会执行这里。
2. `torch/_inductor/runtime/cache_dir_utils.py:23` 调用 `getpass.getuser()`。
3. 固定Python3.12 `getpass.py:161` 依次尝试LOGNAME、USER、LNAME、USERNAME；全部缺失后169行调用 `pwd.getpwuid(os.getuid())`。
4. worker环境经过clearenv，没有上述身份变量，也没有宿主passwd映射；最终报 `KeyError: 'getpwuid(): uid not found: 1039'`。

**建议Lead/Harness在固定worker环境白名单中提供非秘密、固定值的LOGNAME/USER（例如yjx_worker）**，不继承宿主环境，不为此挂载整个/etc或宿主用户数据库，不修改starmind中的PyTorch。现有TMPDIR指向/work/tmp，default header cache仍可落在worker自己的输出树中。应验证生成的launch只新增预期固定变量、缓存仍在/work内；随后由Lead以新job/output实跑验证compile，不声称仅CPU修复便已证明完整编译成功。

这是与输入生成方案分离的设施修复，不需要改shape、seed、分布、5+4或计时口径。保留v3原始失败与eager证据，新运行不能将旧eager与新合同/新输入候选拼接为完整成绩。尚无候选错误或迁移结论可认证。
