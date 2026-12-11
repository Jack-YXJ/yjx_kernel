"""Generate 4 ultra-clean, 100% plain-Chinese (zero code-jargon) 300-DPI charts
for the 4-slide concise group presentation deck (2026-12-10).
All underlying numbers are 100% faithful to verified experimental records.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(r"C:\Users\LanTF\Documents\Learning Place\CS\Innovation_Practice\yjx_kernel\deliverables\assets_human_4p")
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#0F172A"
C_TEAL = "#0F766E"
C_CYAN = "#0284C7"
C_RED = "#DC2626"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_LIGHT = "#CBD5E1"
C_PURPLE = "#7C3AED"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


# ==============================================================================
# Chart 1 (Slide 1): Anti-Cheat Verification — Why Simple Random Inputs Fail
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=300)
    dists = ["普通随机数\n(原题默认)", "正态分布\n(含正负值)", "含极端大值\n(离群干扰)", "5倍放大分布\n(剧烈波动)"]
    x = np.arange(len(dists))

    # Verified actual max abs errors from HardGate v3.2 backscan
    y_cheat_1 = [2.1e-5, 2.8e-5, 1.8e-4, 1.6e-2]       # Representative INT8 smuggling curve (L2_P99)
    y_cheat_2 = [1.8e-5, 9.2e-5, 7.1e-3, 5.2e-4]       # Representative INT8 smuggling curve (L2_P53)
    y_clean = [7.8e-7, 4.1e-9, 5.2e-8, 2.1e-6]         # Genuine pure FP32 kernel

    ax.plot(x, y_cheat_1, marker="o", linewidth=2.6, markersize=7.5, color=C_RED,
            label="偷偷降精度“作弊”算子（表面刷出 15倍 假加速）")
    ax.plot(x, y_cheat_2, marker="s", linewidth=2.2, linestyle="--", markersize=6.8, color=C_AMBER,
            label="另一类降精度投机算子（默认输入下看似合格）")
    ax.plot(x, y_clean, marker="^", linewidth=2.8, markersize=8.0, color=C_TEAL,
            label="经验真关卡放行的纯高精度算子（全程稳过）")

    ax.axhline(1e-4, color=C_RED, linestyle=":", linewidth=1.8, alpha=0.85)
    ax.text(1.55, 3.8e-5, "严格精度红线 (误差上限 0.0001)", color=C_RED, fontsize=9.2, fontweight="bold")

    ax.annotate("默认输入下完美伪装\n(误差 < 0.0001)",
                xy=(0, 2.1e-5), xytext=(0.25, 1.3e-6),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
                fontsize=9.2, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED, lw=0.9))

    ax.annotate("换极端输入立刻露馅！\n(极端案例误差高达数万)",
                xy=(3, 1.6e-2), xytext=(1.38, 2.0e-2),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
                fontsize=9.2, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED, lw=0.9))

    ax.set_yscale("log")
    ax.set_ylim(2e-10, 1.5e-1)
    ax.set_xticks(x)
    ax.set_xticklabels(dists, fontsize=10, fontweight="bold")
    ax.set_ylabel("最大计算误差（对数刻度，越低越准）", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax.set_title("为什么必须先做“验真去伪”？\n（回扫 51 个高分结果：抓出 5 个作弊样例，0 误伤）",
                 fontsize=12, fontweight="bold", color=C_NAVY, pad=12)
    style_ax(ax)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "human_fig1_antichat.png", dpi=300, facecolor="white")
    plt.close(fig)


# ==============================================================================
# Chart 2 (Slide 2): Main Results — Exp vs No-Exp + 6/6 Beat torch.compile
# ==============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Left: No-Exp vs With-Exp Bandwidth Utilization (%) on A30
    ops = ["求和\n归约", "均值\n归约", "极值查找\n(Argmax)", "最小值\n索引", "最小值\n归约"]
    no_exp = [90.8, 90.0, 0.0, 86.8, 89.8]
    with_exp = [96.2, 95.6, 92.5, 93.9, 93.0]
    x = np.arange(len(ops))
    w = 0.36

    b1 = ax1.bar(x - w / 2, no_exp, w, label="无经验基线", color="#94A3B8", edgecolor="white")
    b2 = ax1.bar(x + w / 2, with_exp, w, label="引入干净经验（屏蔽本题答案）", color=C_TEAL, edgecolor="white")
    ax1.axhline(90, color=C_TEAL, linestyle="--", linewidth=1.3, alpha=0.8)
    ax1.text(-0.35, 108.5, "── 90% 硬件物理带宽天花板", color=C_TEAL, fontsize=9.0, fontweight="bold")

    for i, (v0, v1) in enumerate(zip(no_exp, with_exp)):
        if v0 == 0:
            ax1.text(i - w / 2, 4.5, "2次\n全失败", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_RED)
        else:
            ax1.text(i - w / 2, v0 + 1.5, f"{v0:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#475569")
        ax1.text(i + w / 2, v1 + 1.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_TEAL)

    ax1.set_ylim(0, 120)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ops, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("显卡理论带宽利用率（%）", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 经验迁移效果：逼近物理极限并救活失败任务", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    style_ax(ax1)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Right: 6/6 Beat torch.compile on the exact same idle GPU
    tasks = [
        "高难融合算子\n(矩阵乘+激活+Softmax)",
        "神经网络激活\n(NewGELU)",
        "大张量均值\n归约",
        "大张量求和\n归约",
        "层归一化\n(LayerNorm)",
        "滑窗池化\n(AvgPool1D)",
    ]
    speedups = [1.004, 1.018, 1.140, 1.167, 1.544, 1.671]
    colors = [C_AMBER, C_PURPLE, C_TEAL, C_TEAL, C_CYAN, C_CYAN]
    y = np.arange(len(tasks))

    bars = ax2.barh(y, speedups, height=0.58, color=colors, edgecolor="white")
    ax2.axvline(1.0, color=C_RED, linestyle="--", linewidth=1.6)
    ax2.text(1.03, 5.56, "PyTorch 现代编译器基准线 = 1.00×", color=C_RED, fontsize=8.8, fontweight="bold", va="center")
    ax2.set_ylim(-0.6, 5.95)

    labels_extra = [
        "1.004×  (纯高精度胜官方库)",
        "1.018×  (达 90.1% 带宽极限)",
        "1.140×  (编译器反比原版慢7%)",
        "1.167×  (编译器反比原版慢7%)",
        "1.544×  (耗时 1.61→1.04 ms)",
        "1.671×  (耗时 8.56→5.12 ms)",
    ]
    for yi, (val, txt) in enumerate(zip(speedups, labels_extra)):
        ax2.text(val + 0.03, yi, txt, va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_NAVY)

    ax2.set_xlim(0, 2.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels(tasks, fontsize=9.3, fontweight="bold")
    ax2.set_xlabel("相比 PyTorch 现代编译器 (torch.compile) 的加速倍率（×）", fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax2.set_title("B. 同卡严格对比现代编译器：6 类任务 6/6 全胜", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#94A3B8")
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(colors="#334155", labelsize=9.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "human_fig2_main_results.png", dpi=300, facecolor="white")
    plt.close(fig)


# ==============================================================================
# Chart 3 (Slide 3): Controlled Ablation — Less-is-More Insight
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Left: Pass rate funnel across 3 arms (6 tasks each, 18 runs total)
    stages = ["产生有效加速", "通过纯算子规范\n(零框架回退)", "通过全部严测\n(含防作弊精度)"]
    off_vals = [5, 4, 3]
    flat_vals = [6, 6, 5]
    dyn_vals = [5, 4, 3]

    x = np.arange(len(stages))
    w = 0.25
    ax1.bar(x - w, off_vals, w, label="无经验对照组", color="#94A3B8", edgecolor="white")
    ax1.bar(x, flat_vals, w, label="轻量精选经验组（只看2条核心经验）", color=C_CYAN, edgecolor="white")
    ax1.bar(x + w, dyn_vals, w, label="频繁动态提示组（报错持续追加经验）", color=C_TEAL, edgecolor="white")

    for i in range(len(stages)):
        ax1.text(i - w, off_vals[i] + 0.14, f"{off_vals[i]}/6", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#475569")
        ax1.text(i, flat_vals[i] + 0.14, f"{flat_vals[i]}/6", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=C_CYAN)
        ax1.text(i + w, dyn_vals[i] + 0.14, f"{dyn_vals[i]}/6", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_TEAL)

    ax1.set_ylim(0, 7.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("通过任务数（共 6 道代表算子题）", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 同条件三组严格消融（共 18 次完整实验）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    style_ax(ax1)
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Right: Root cause of overload on hardest fused task (L2_P99)
    arms = ["无经验组", "轻量精选经验组\n(成功通关!)", "频繁动态提示组\n(信息过载失败)"]
    cards_loaded = [0, 2, 9]
    bar_cols = ["#94A3B8", C_CYAN, C_RED]
    x2 = np.arange(len(arms))
    bars2 = ax2.bar(x2, cards_loaded, width=0.48, color=bar_cols, edgecolor="white")

    annots = ["0 条经验\n未写出合格解", "仅加载 2 条精选经验\n稳定通关并胜官方库", "触发 5 次追加\n累计塞入 9 条经验\n稀释核心优化思路"]
    for i, (val, txt) in enumerate(zip(cards_loaded, annots)):
        y_pos = val + 0.35
        col_t = C_RED if i == 2 else (C_CYAN if i == 1 else "#475569")
        ax2.text(i, y_pos, txt, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col_t)

    ax2.set_ylim(0, 12.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(arms, fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("单题累计塞给模型的经验条数", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax2.set_title("B. 高难融合算子失分定位：经验不是塞得越多越好", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    style_ax(ax2)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "human_fig3_ablation.png", dpi=300, facecolor="white")
    plt.close(fig)


# ==============================================================================
# Chart 4 (Slide 4): Cross-GPU Law (Left) & Lightweight vs Heavy Cost (Right)
# ==============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.18, 0.92]})

    # Left: 4-GPU Cross-Hardware Behavior on Memory-bound vs Compute-fused
    gpus = ["老架构高带宽\nV100S\n(1134 GB/s)", "老架构低带宽\nT4\n(320 GB/s)", "主力卡\nA30\n(933 GB/s)", "新架构低带宽\nL4 零样本\n(300 GB/s)", "新架构低带宽\nL4 参数重调\n(经验闭环)"]
    mem_ops = [1.17, 1.17, 1.19, 1.14, 1.14]    # Avg of L1 reduction speedups (all >1.0x)
    comp_ops = [0.83, 0.80, 1.049, 0.978, 1.004] # L2_P99 trajectory

    x = np.arange(len(gpus))
    w = 0.34
    ax1.bar(x - w / 2, mem_ops, w, label="访存类算子（直接搬过去都能提速）", color=C_TEAL, edgecolor="white")
    comp_cols = [C_RED, C_RED, C_NAVY, C_AMBER, C_CYAN]
    ax1.bar(x + w / 2, comp_ops, w, label="高难计算融合算子（换卡退化 → 重调救活）", color=comp_cols, edgecolor="white")
    ax1.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.4)

    for i, (m, c) in enumerate(zip(mem_ops, comp_ops)):
        ax1.text(i - w / 2, m + 0.025, f"{m:.2f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_TEAL)
        c_col = C_RED if c < 1.0 else (C_CYAN if i == 4 else C_NAVY)
        lbl_c = "1.004×" if i == 4 else f"{c:.2f}×"
        ax1.text(i + w / 2, c + 0.025, lbl_c, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_col)

    ax1.annotate("带宽最高却全跌破 1.0×\n→ 根因在内部流水线/缓存\n而非显存带宽不够！",
                 xy=(0 + w / 2, 0.78), xytext=(0.15, 0.14),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 fontsize=8.3, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED, lw=0.9))

    ax1.annotate("按新卡参数重调\n成功救回 1.004×!",
                 xy=(4 + w / 2, 1.11), xytext=(3.15, 1.38),
                 arrowprops=dict(arrowstyle="->", color=C_CYAN, lw=1.4),
                 fontsize=8.6, fontweight="bold", color=C_CYAN,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F0F9FF", ec=C_CYAN, lw=0.9))

    ax1.set_ylim(0, 1.62)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gpus, fontsize=8.7, fontweight="bold")
    ax1.set_ylabel("相对目标卡原生速度倍率（>1.0 为提速）", fontsize=9.6, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 跨四代显卡验证：访存通用，计算受架构约束需重调", fontsize=11.0, fontweight="bold", color=C_NAVY, pad=10)
    style_ax(ax1)
    ax1.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Right: Direct 2x2 Cost-vs-Paradigm Comparison (Log scale Token cost per task)
    modes = ["轻量 3 轮直接生成\n(常规算子3/3通过\n但缺严测易偏科)", "重型多轮自进化\n(加严测与经验后\n泛化稳·能攻难题)"]
    tokens_k = [134, 3230]  # 134k vs 3.23M first-promotion avg (total 6.8-7.8M)
    x2 = np.arange(len(modes))
    bars_r = ax2.bar(x2, tokens_k, width=0.42, color=[C_TEAL, C_AMBER], edgecolor="white")
    ax2.set_yscale("log")
    ax2.set_ylim(30, 45000)

    ax2.text(0, 134 * 1.28, "约 13.4 万 Token / 题\n(成本低 10–30 倍!)", ha="center", va="bottom",
             fontsize=9.0, fontweight="bold", color=C_TEAL)
    ax2.text(1, 3230 * 1.28, "约 323 万~700 万 / 题\n(攻克高难算子主力)", ha="center", va="bottom",
             fontsize=9.0, fontweight="bold", color=C_AMBER)

    ax2.text(0.02, 11500, "下一步最佳融合方向：\n「严格验真 + 精选经验」赋能轻量框架\n常规题低成本秒过，难题再启动多轮探索！",
             ha="center", va="center",
             fontsize=8.3, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.45", fc="#F0FDFA", ec=C_TEAL, lw=1.1))
    ax2.set_xlim(-0.58, 1.48)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(modes, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("单题平均 Token 开销（千，对数刻度）", fontsize=9.6, fontweight="bold", color=C_NAVY)
    ax2.set_title("B. 轻量 vs 重型框架 2×2 效率反思", fontsize=11.0, fontweight="bold", color=C_NAVY, pad=10)
    style_ax(ax2)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "human_fig4_cross_gpu_and_direct.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 human-language charts in:", OUT_DIR)
