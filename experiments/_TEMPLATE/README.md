# <实验名>

> 复制本目录为 `experiments/<YYYY-MM-DD>-<名字>/`，然后逐项填写。
> 标注：`实测` / `代码推断` / `文档记载` / `待确认`。

## 1. 基本信息

| 项 | 值 |
| --- | --- |
| 日期 | 2026-10-22 |
| 目的 | <一句话：这次要回答什么问题> |
| 实验名 | `<starmind/runs/ 下的目录名>` |
| 模式 | continual / frozen / baseline |
| 题序 | `L1_P19` |
| 题数 | 1 |
| 预算 | 2,000,000 tokens |
| 总账 | `/data/weiruiyang2024/starmind/runs/<...>/budget` |
| GPU | 0（UUID: `GPU-...`） |
| 开始时间 | 2026-10-22T15:00:00+08:00 |
| 结束时间 | — |

## 2. 代码版本

```bash
cd /data/weiruiyang2024/starmind
git rev-parse --short HEAD
git status --short
```

| 项 | 值 |
| --- | --- |
| commit | `b6ac49e` |
| 分支 | `ai_try1` |
| 未提交改动 | 见下 |

### 未提交改动

| 文件 | 改动内容 |
| --- | --- |
| — | — |

## 3. 配置

配置副本：`config.toml`（本目录）

```toml
# 粘贴完整配置
```

`plan.json` SHA256：`<填>`

## 4. 启动命令

```bash
# 准备
./experiment run --config configs/<name>.toml --prepare-only

# 启动
./experiment run --name <name> --resume
```

## 5. 结果

| 题 | anchor_ms | candidate_ms | speedup | tokens | 状态 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | — | — | — |

数据来源：`starmind/runs/<实验名>/baseline.csv`

## 6. 结论

### 实测

- 

### 代码推断

- 

### 待确认

- 

## 7. 异常与处理

| 时间 | 现象 | 原因 | 处理 |
| --- | --- | --- | --- |
| — | — | — | — |

## 8. 产物路径

| 内容 | 路径 |
| --- | --- |
| 批次目录 | `starmind/runs/<实验名>/` |
| 逐题结果 | `starmind/runs/<实验名>/baseline.csv` |
| 报告 | `starmind/runs/<实验名>/report.html` |
| 经验库 | `starmind/runs/<实验名>/experience/` |
| 单题归档 | `starmind/runs/<实验名>/jobs/<job>/trace/manifest.json` |

## 9. 下一步

- [ ] 
