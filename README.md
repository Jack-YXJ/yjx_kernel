# yjx_kernel

个人 GPU Kernel 研究工作区。建立于 2026-10-22。

这个目录的用途：**在 FlowUs 打不开的情况下，用本地文档替代它**，把「目录状态、实验脚本、启动方式、负载检查、版本推进」全部落成可复查的文字。所有结论都标注是「实测」还是「推断」，不把没验证的东西写成事实。

---

## 1. 文档索引

| 文档 | 内容 | 什么时候看 |
| --- | --- | --- |
| [docs/00-目录检查与写入.md](docs/00-目录检查与写入.md) | 本目录的权限、写入探针、磁盘、工具链实测结果；可复用的检查脚本 | 换机器、换账号、怀疑写不进去时 |
| [docs/01-实验脚本与启动.md](docs/01-实验脚本与启动.md) | 入口层级、全部子命令、`run` 参数默认值与合法范围、三种启动方式、产物目录 | 要跑实验时 |
| [docs/02-负载监测与预算.md](docs/02-负载监测与预算.md) | GPU 空闲判定、租约、监测网页、预算账本、暂停标记、排障顺序 | 启动前 / 跑着的时候 / 卡住时 |
| [docs/03-版本控制.md](docs/03-版本控制.md) | git 初始化、分支与提交规范、实验版本记录法、每次实验的 checklist | 每次推进前后 |
| [docs/04-背景与术语.md](docs/04-背景与术语.md) | 课题目标、Atrex / Pi / 经验卡 / 快照 / 配对评测，替代 FlowUs 的速查 | 忘了某个词是什么意思时 |

---

## 2. 目录检查与写入（2026-10-22 实测）

完整过程见 [docs/00-目录检查与写入.md](docs/00-目录检查与写入.md)。结论：

| 检查项 | 结果 |
| --- | --- |
| 目录创建 | `mkdir -p /data/weiruiyang2024/yjx_kernel` 成功 |
| 属主 | `weiruiyang2024:weiruiyang2024` |
| 写入探针 | 创建 → 读回 → 删除，全部成功（`WRITE_OK`） |
| 权限位探针 | `chmod 600` 生效，`-rw-------`（`PERM_OK`） |
| 磁盘 | `/dev/sdb1` 28T，已用 13T，**可用 14T（48%）** |
| git | 2.34.1 |
| python3 | 3.10.12（`/usr/bin/python3`） |

一句话：**这个目录可读可写可执行，空间充足，可以直接开工。**

---

## 3. 快速开始（最短路径）

```bash
# 0. 看有哪些题
cd /data/weiruiyang2024/starmind && ./experiment tasks

# 1. 看 GPU 是否真空闲（关键：utilization 必须 0，显存 <= 8 MiB，无计算进程）
nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv

# 2. 只准备，不烧钱（不调模型、不占 GPU）
./experiment run --name my-exp --config configs/my-exp.json --prepare-only

# 3. 正式跑
./experiment run --name my-exp --resume

# 4. 看进度（另开一个终端）
./experiment show my-exp --watch
./experiment monitor          # 然后浏览器开 http://127.0.0.1:8765/

# 5. 停
./experiment stop my-exp
```

⚠️ 注意：**实验框架在 `starmind/`，不在本目录。** 本目录是文档与个人工作区，不复制那套代码。

---

## 4. 与相邻目录的关系

| 目录 | 是什么 | 能不能改 |
| --- | --- | --- |
| `starmind/` | **主实验仓库**（git，分支 `ai_try1`）。跨任务经验迁移框架，`./experiment` 在这里 | 可以，但改动要 commit |
| `starmind-deepseek-profiles/` 等 4 个 | `starmind` 的 **git worktree**（不同分支的历史快照） | 只读参考 |
| `ljx_kernel/` | **别人的** GPU Kernel 工作区，README 明确写 "Please do not modify" | ❌ 不要改 |
| `yjx_kernel/` | **本目录**，你的工作区 | ✅ 随便改 |
| `tools/downloads/` | 下载缓存（Nsight Compute、CUDA redistrib） | 只读 |
| `docs/` | 服务器公共说明（禁止泄露密钥、不改服务器环境） | 只读 |

---

## 5. 当前实验状态（2026-10-22 快照）

- 最新批次：`starmind/runs/continual20_route_20261020_a2/`，状态 **stopped**
- 进度：**3 / 20 题完成**（L1_P25 → L1_P26 → L1_P19），其余 17 题 pending
- 停止原因：`prefix_checkpoint`（只验证链路闭环，**不做对比**，`run-scope.json` 里 `comparison: false`）
- 经验库：4 张卡（Swish / GELU / ReLU / 一张「评测前核对候选身份」的元经验）
- 预算：1000 万总账，已计 5,609,096，**剩 4,390,904**
- 无实验进程在跑；GPU 0 有约 2.2 GB 占用但 0% 利用率（**按框架判定标准算「被占用」，不能直接启动**）

---

## 6. 待确认（FlowUs 打不开导致的缺口）

以下内容目前只能从代码和文档反推，**没有原始设计页可对照**，需要你确认：

1. `docs/stage/科研方向建议.md` 在 `starmind` 里已被删除（git status 显示 `D`），但多处文档还在链接它 → 原始科研方向要求已丢失
2. 新题单（5 组：激活/归约/Softmax/矩阵乘/GEMM+epilogue）只写在 `docs/stage/题目清单1.md`，**还没落成 `configs/` 里的配置**
3. `configs/continual20_route_20261020_a2.json` 用的仍是旧题序（含 L2_P9/P12，缺 L1_P23/P24）
4. 结算竞态修复（`batch.py` / `plan.py` / `model_session.py`）**还没 commit**
5. 无经验对照组（baseline）从未跑过，所以目前**没有任何迁移收益结论**

---

## 7. 约定

- 本目录所有文档用中文，路径用绝对路径或相对本目录的路径
- 每条结论标注来源：`实测` / `代码推断` / `文档记载` / `待确认`
- 不写「应该」「大概」；不确定就写「待确认」
- 实验产物不放在本目录，统一在 `starmind/runs/<实验名>/`
