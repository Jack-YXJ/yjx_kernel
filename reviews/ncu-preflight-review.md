# NCU完成证据独立核验：profiling完成，不是正确性或速度比

复核对象：`runs/profile-preflight-p47/attempt-a1624037043241df9bd5cfbc3d6852f1/`。**独立确认NCU profiling工序完成：退出0、45.785554秒、600秒上限内，两个kernel launch各有1701项完整指标。** 不认证P47全量正确性、候选性能成功或正式冻结；不能从本报告的kernel duration计算对eager/compile的合格speedup。

Verifier只读读取指定文件并在CPU解析CSV/JSON、计算哈希；没有启动NCU、GPU、候选或LLM，也没有重新导出二进制报告。原始读取证据为 `ncu-and-profiler-session-evidence.json`，独立检查为 `ncu-preflight-review.json`，范围驱动源码证据为 `ncu-scope-source-evidence.json`。

## 完成与来源

- state.status=completed、worker_exit_code=0、execution_failure=null；controller.log同样记completed。state报告gpu_lease_released=true，本轮未重新获取锁验证，不将状态字段扩大为独立锁实验。
- candidate快照与inputs副本均为 `5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f`；reference及其副本与固定P47原题一致。
- GPU0、UUID=`GPU-bc79ed2f-fa43-cb42-54c1-64cb2ca4c837`，NVIDIA A30；boundary记录只读探测通过、网络仅lo、仅/dev/nvidia0。
- ncu-version.json保存的命令退出0，实际显示版本2025.3.1.0；目录名2025.3.1.4只是安装目录，不能当实际版本。
- profile-launch metadata记录commit4bdbefd7…及调试用途；frozen-code.json另保留当时工作树逐文件hash，不能仅凭commit认为包含全部未提交修复。

## 哈希核验

| 文件 | 实际SHA256 |
| --- | --- |
| state.json | `75a3db6ebcdeb0b714d6a0584e41245ffe3e2ff9451e7aee7b048ace3d61bb5f` |
| profile-result.json | `ecac7028a4937826b507fd3667ab9a29d436ca4ac370dfa381c6dac03ed5998f` |
| all-kernel-metrics.json | `712c3b5f6bfb29aa853d628042e054480f24ee0684efae28a8573439043c792b` |
| metrics-full.csv | `9d1a8aa66f7650bb13199e2d01777884326d33662e7fab6f7fcd6a86a98c7ce9` |
| worker/report/ncu.ncu-rep，2,296,904字节 | `1b445b67c3005df24aa5a66d5e2dd0e7c4788e6d31945d3d5bde07a6d42e3814` |

二进制原报告、CSV、worker/report/profile.json和profile-launch.json的实际hash均与profile-result登记的对应hash相等。两份candidate/reference副本hash也匹配。这里只核对二进制绑定和已保存导出证据；没有重新运行NCU import以从二进制独立生成第二份CSV。

## 完整范围与指标

归档驱动 `inputs/ncu_profile.py` hash为5b494b40…，与manifest相符。其driver-range分支使用 `--set full --profile-from-start off --kill no`，明确拒绝kernel filter/launch skip/count筛选；默认launch_count=1在该分支不转换为NCU计数限制。固定profile_driver先10次warmup，再以CUDA profiler start/stop圈定一次完整forward并同步。记录的实际命令带 `--driver-range`。

CSV中实际两个launch为ID0/1、同名_reduce_rows、context1/stream7/device0，grid分别(131072,1,1)、(4096,1,1)。stdout分别记51 passes，是NCU硬件计数器多次重放，不是正式计时的100次独立样本。

独立逐项比较all-kernel-metrics与CSV：**3402个metric value和unit全部相符**；每launch1701项，truncated=false。profile-result的每launch仅内联64项，并明确metric_count=1701、metrics_omitted=1637；这属于摘要裁剪，完整指标仍在all-kernel-metrics/CSV，未丢失两个launch。metrics_key_run只代表主导launch，不能代替完整两launch集合。

## 结论边界

profile-result中的passed=true只表示profiling成功，同时明确kind=profile、all_pass=false、eligible_for_success=false、correctness_measured=false；manifest也明确performance_score_from_profile=false。保持这些语义，不把passed单字段解释成候选验收通过。

本次只圈定一次forward，NCU重放和计数器采集会改变执行环境。其task seed=42走固定原题构造路径；不等同于harness通过base seed42派生的r0_case0随机张量。虽然保存相同数值合同快照，profile并没有执行5+4、两个独立候选进程、100样本median或全量数值比较。

stderr有LiteLLM模型价格表下载失败后使用本地备份的告警，属于导入依赖的网络元数据尝试；记录显示DNS访问失败，不是候选kernel回退证据，也不是一次成功LLM推理的证据。state记llm_requests=0。可后续消除不必要的离线依赖重试，但不影响本次已保存profiling工序完成的结论。
