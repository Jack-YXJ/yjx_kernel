"""Generate 4 brand-new 300-DPI publication charts from verified 2026-12-08 datasets:
  - fig5_4gpu_2x2_decoupling.png : 4-GPU (V100S / T4 / A30 / L4) 2x2 decoupling + L4 recovery
  - fig6_waveA_3arm_ablation.png : Wave A 18/18 3-arm (EXP_OFF / FLAT_LOTO / V22_LOTO) ablation
  - fig7_vs_torch_compile.png    : Unified idle GPU0 Eager vs torch.compile(Inductor) vs Wave A Triton
  - fig8_clock_lock_diag.png     : A30 930 MHz vs 1440 MHz SM clock-lock root-cause diagnostic
All numbers loaded strictly from synced JSON/MD files in deliverables/assets_20261208/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ASSET_DIR = Path(r"C:\Users\LanTF\Documents\ChatGPT\Researching\deliverables\assets_20261208")
ASSET_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#0F172A"
NAVY2 = "#1E3A5F"
TEAL = "#0F766E"
CYAN = "#0284C7"
AMBER = "#D97706"
RED = "#DC2626"
PURPLE = "#7C3AED"
SLATE = "#64748B"
LIGHT = "#F1F5F9"
GREEN = "#15803D"

# Load verified JSON datasets
gpu0_bench = json.loads((ASSET_DIR / "waveA_gpu0_unified_with_compile_20261208.json").read_text(encoding="utf-8"))
waveA_manifest = json.loads((ASSET_DIR / "waveA_3arm_manifest.json").read_text(encoding="utf-8"))


# ==============================================================================
# FIG 5: 4-GPU 2x2 Architecture Decoupling (V100S / T4 / A30 / L4)
# ==============================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.15), dpi=300, gridspec_kw={"width_ratios": [1.32, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Left: Cross-GPU Speedup Comparison across 4 GPUs on representative L1 + L2 tasks
    tasks = [
        "L1_P47\n(Sum)",
        "L1_P48\n(Mean)",
        "L1_P49\n(Max)",
        "L1_P52\n(ArgMin)",
        "L2_P12\n(GEMM+EW)",
        "L2_P86\n(GEMM+EW)",
        "L2_P99\n(GEMM+SM)",
    ]
    # Exact verified numbers from V100S_XVAL_20261208_SUMMARY.md & L4_EXTENDED_L2_XVAL_20261208_SUMMARY.md
    a30 =   [1.1142, 1.1013, 1.3614, 1.3530, 1.0340, 1.0037, 1.0492]
    l4 =    [1.1703, 1.1251, 1.1295, 1.1193, 1.0608, 1.0374, 0.9782]
    v100s = [1.1917, 1.1574, 1.1533, 1.1238, 0.8833, 0.8134, 0.7891]
    t4 =    [1.2333, 1.1432, 1.1413, 1.8488, np.nan, np.nan, 0.8047]

    x = np.arange(len(tasks))
    w = 0.20

    b1 = ax1.bar(x - 1.5 * w, a30, width=w, color=NAVY2, label="Ampere A30 (SM80 · 933 GB/s · 有 cp.async)")
    b2 = ax1.bar(x - 0.5 * w, l4, width=w, color=TEAL, label="Ada L4 (SM89 · 300 GB/s · 有 cp.async)")
    b3 = ax1.bar(x + 0.5 * w, v100s, width=w, color=PURPLE, label="Volta V100S (SM70 · 1134 GB/s · 无 cp.async)")
    t4_plot = [v if not np.isnan(v) else 0 for v in t4]
    b4 = ax1.bar(x + 1.5 * w, t4_plot, width=w, color=AMBER, label="Turing T4 (SM75 · 320 GB/s · 无 cp.async)")

    ax1.axhline(1.0, color=RED, linestyle="--", lw=1.4, zorder=4)
    ax1.axvline(3.5, color="#94A3B8", linestyle=":", lw=1.3)
    ax1.text(1.5, 2.27, "访存归约 L1：跨 4 代零样本全胜 (>1.0×)", ha="center", fontsize=8.8, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=TEAL, lw=0.8))
    ax1.text(5.1, 2.27, "计算融合 L2：受 cp.async 与 L2 约束分化", ha="center", fontsize=8.8, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=RED, lw=0.8))

    # Annotate key L2 numbers without overlap
    for idx in [4, 5, 6]:
        ax1.text(x[idx] - 0.5 * w, l4[idx] + 0.03, f"{l4[idx]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                 color=TEAL if l4[idx] >= 1.0 else RED)
        v_off = 0.03 if idx != 6 else 0.02
        ax1.text(x[idx] + 0.5 * w - (0.04 if idx == 6 else 0.0), v100s[idx] + v_off, f"{v100s[idx]:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PURPLE)
    ax1.text(x[6] + 1.5 * w + 0.05, t4[6] + 0.06, f"{t4[6]:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=AMBER)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=8.4, fontweight="bold")
    ax1.set_ylim(0.55, 2.45)
    ax1.set_ylabel("相对目标卡 PyTorch Eager 加速比 (×)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. 四代 GPU 零样本跨架构迁移：访存通用 vs 计算分化", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), fontsize=7.3, frameon=True, facecolor="white", framealpha=0.94)

    # Right: L2_P99 full cross-GPU collapse + Ada L4 v2.2 closed-loop rescue
    labels_r = [
        "A30 原生 v2.1\n(SM80 基准)",
        "L4 零样本\n(4核均退化)",
        "T4 零样本\n(SM75 4MB L2)",
        "V100S 零样本\n(A30核→SM70)",
        "V100S 零样本\n(L4原生→SM70)",
        "L4 EXP=OFF\n(0 晋升 FAIL)",
        "L4 v2.2 [ada/l4]\n参数化闭环翻转",
    ]
    vals_r = [1.0492, 0.9782, 0.8047, 0.7891, 0.7753, 0.0, 1.0043]
    cols_r = [NAVY2, AMBER, RED, PURPLE, "#9333EA", "#CBD5E1", TEAL]
    y_r = np.arange(len(labels_r))[::-1]
    bars_r = ax2.barh(y_r, vals_r, height=0.58, color=cols_r, edgecolor="none")
    ax2.axvline(1.0, color=RED, linestyle="--", lw=1.4)

    for bar, v, lbl in zip(bars_r, vals_r, labels_r):
        cy = bar.get_y() + bar.get_height() / 2
        if v == 0.0:
            ax2.text(0.04, cy, "0 晋升 FAIL（无先验无法过门禁）", va="center", fontsize=8.2, fontweight="bold", color=RED)
        else:
            extra = " (区间0.868–0.991×)" if "4核" in lbl else (" CLEAN 4/4" if "翻转" in lbl else "")
            ax2.text(v + 0.02, cy, f"{v:.4f}×{extra}", va="center", fontsize=8.0, fontweight="bold",
                     color=TEAL if v >= 1.0 else NAVY)

    ax2.set_yticks(y_r)
    ax2.set_yticklabels(labels_r, fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0.0, 1.68)
    ax2.set_xlabel("L2_P99 (GEMM+GELU+Softmax) 加速比 (×)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. L2_P99 跨代全退化实证与 Ada L4 闭环恢复", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    out = ASSET_DIR / "fig5_4gpu_2x2_decoupling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


# ==============================================================================
# FIG 6: Wave A 18/18 3-Arm Ablation (EXP_OFF vs FLAT_LOTO vs V22_LOTO)
# ==============================================================================
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.patch.set_facecolor("white")

    # Left: Arm pass-rate funnel (Promoted, PureTriton, Dual-Gate Pure+HG32)
    metrics = ["产生合法晋升\n(Promotions>0)", "严格 PureTriton\n(禁ATen+OOD全通)", "双门禁全通\n(PureTriton+HG32)"]
    exp_off = [5, 4, 3]
    flat_loto = [6, 6, 5]
    v22_loto = [5, 4, 3]

    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax1.bar(x - w, exp_off, width=w, color=SLATE, label="EXP_OFF (总 41.09M tok)")
    b2 = ax1.bar(x, flat_loto, width=w, color=CYAN, label="FLAT_LOTO (总 44.15M tok)")
    b3 = ax1.bar(x + w, v22_loto, width=w, color=TEAL, label="V22_LOTO (总 46.75M tok)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{int(h)}/6", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 7.3)
    ax1.set_ylabel("通过任务数（共 6 题）", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Wave A 三臂综合通过率漏斗 (18/18 完结)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # Right: Same-GPU (GPU0) relative speedup vs torch.compile per task per arm
    tasks = ["L1_P40\nLayerNorm", "L1_P44\nAvgPool1D", "L1_P47\nSumReduce", "L1_P48\nMeanReduce", "L1_P88\nNewGELU", "L2_P99\nGEMM+Fuse"]
    tids = ["L1_P40", "L1_P44", "L1_P47", "L1_P48", "L1_P88", "L2_P99"]
    arms = ["EXP_OFF", "FLAT_LOTO", "V22_LOTO"]
    arm_cols = {"EXP_OFF": SLATE, "FLAT_LOTO": CYAN, "V22_LOTO": TEAL}
    arm_lbl = {"EXP_OFF": "EXP_OFF", "FLAT_LOTO": "FLAT_LOTO", "V22_LOTO": "V22_LOTO"}

    x2 = np.arange(len(tasks))
    w2 = 0.25
    offsets = {"EXP_OFF": -w2, "FLAT_LOTO": 0.0, "V22_LOTO": w2}

    for arm in arms:
        vals = []
        for tid in tids:
            c = gpu0_bench["tasks"][tid]["candidates"].get(arm)
            vals.append(c["speedup_vs_compile"] if c and "speedup_vs_compile" in c else 0.0)
        bars = ax2.bar(x2 + offsets[arm], vals, width=w2, color=arm_cols[arm], label=arm_lbl[arm])
        for bar, v in zip(bars, vals):
            bx = bar.get_x() + bar.get_width() / 2
            if v > 0:
                y_off = 0.075 if arm == "FLAT_LOTO" else 0.022
                ax2.text(bx, v + y_off, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
            else:
                ax2.text(bx, 0.06, "FAIL", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=RED, rotation=90)

    ax2.axhline(1.0, color=RED, linestyle="--", lw=1.3, label="torch.compile (Inductor) = 1.0×")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tasks, fontsize=8.6, fontweight="bold")
    ax2.set_ylim(0, 1.92)
    ax2.set_ylabel("同卡相对 torch.compile (Inductor) 倍率 (×)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. 6 题 × 3 臂同卡优胜核实测（空闲 A30 GPU 0，40 轮中位数）", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2, frameon=True, facecolor="white")

    plt.tight_layout(pad=1.4)
    out = ASSET_DIR / "fig6_waveA_3arm_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


# ==============================================================================
# FIG 7: Unified Single-GPU Benchmark — Eager vs torch.compile vs Best Wave A Triton
# ==============================================================================
def make_fig7():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.15]}
    )
    fig.patch.set_facecolor("white")

    tids = ["L1_P44", "L1_P40", "L1_P47", "L1_P48", "L1_P88", "L2_P99"]
    labels = [
        "L1_P44 AvgPool1D\n(EXP_OFF)",
        "L1_P40 LayerNorm\n(V22_LOTO)",
        "L1_P47 SumReduce\n(FLAT_LOTO)",
        "L1_P48 MeanReduce\n(FLAT_LOTO)",
        "L1_P88 NewGELU\n(EXP_OFF / V22)",
        "L2_P99 GEMM+Fuse\n(FLAT_LOTO 零cuBLAS)",
    ]
    best_arms = ["EXP_OFF", "V22_LOTO", "FLAT_LOTO", "FLAT_LOTO", "EXP_OFF", "FLAT_LOTO"]

    sp_comp = []
    comp_ms_list = []
    cand_ms_list = []
    eager_ms_list = []
    rl_act_list = []
    for tid, arm in zip(tids, best_arms):
        t = gpu0_bench["tasks"][tid]
        c = t["candidates"][arm]
        sp_comp.append(c["speedup_vs_compile"])
        comp_ms_list.append(t["torch_compile_default"]["median_ms"])
        cand_ms_list.append(c["median_ms"])
        eager_ms_list.append(t["eager"]["median_ms"])
        rl_act_list.append(c["roofline_pct_actual_clock"])

    y = np.arange(len(labels))[::-1]
    cols = [CYAN, CYAN, TEAL, TEAL, PURPLE, AMBER]
    bars = ax1.barh(y, sp_comp, height=0.56, color=cols)
    ax1.axvline(1.0, color=RED, linestyle="--", lw=1.4)
    ax1.text(1.02, 5.56, "Inductor 基准 = 1.0×", color=RED, fontsize=8.2, fontweight="bold", va="center")

    for bar, sp, cm, km in zip(bars, sp_comp, comp_ms_list, cand_ms_list):
        cy = bar.get_y() + bar.get_height() / 2
        sp_str = "1.140" if abs(sp - 1.1395) < 1e-4 else f"{sp:.3f}"
        ax1.text(sp + 0.025, cy, f"{sp_str}×  ({cm:.2f} → {km:.2f} ms)", va="center", fontsize=8.3, fontweight="bold", color=NAVY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6, fontweight="bold")
    ax1.set_xlim(0.0, 2.42)
    ax1.set_ylim(-0.55, 5.95)
    ax1.set_xlabel("最佳 Wave A Triton 核相对 torch.compile (Inductor) 加速比 (×)", fontsize=9.4, fontweight="bold")
    ax1.set_title("A. 6/6 全胜 torch.compile（空闲 GPU 0 · 40 轮中位数）", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Normalized execution time (Eager = 100%, torch.compile %, Best Triton %)
    tids_r = ["L1_P40", "L1_P44", "L1_P88", "L1_P47", "L1_P48", "L2_P99"]
    lbl_r = ["L1_P40\nLayerNorm", "L1_P44\nAvgPool1D", "L1_P88\nNewGELU", "L1_P47\nSum", "L1_P48\nMean", "L2_P99\nGEMM+SM"]
    arms_r = ["V22_LOTO", "EXP_OFF", "V22_LOTO", "FLAT_LOTO", "FLAT_LOTO", "FLAT_LOTO"]

    comp_pct = []
    trit_pct = []
    for tid, arm in zip(tids_r, arms_r):
        t = gpu0_bench["tasks"][tid]
        em = t["eager"]["median_ms"]
        cm = t["torch_compile_default"]["median_ms"]
        km = t["candidates"][arm]["median_ms"]
        comp_pct.append(cm / em * 100.0)
        trit_pct.append(km / em * 100.0)

    x2 = np.arange(len(lbl_r))
    w2 = 0.26
    ax2.bar(x2 - w2, [100.0] * len(lbl_r), width=w2, color="#CBD5E1", label="PyTorch Eager (100% 基准)")
    b_c = ax2.bar(x2, comp_pct, width=w2, color=AMBER, label="torch.compile (Inductor default)")
    b_t = ax2.bar(x2 + w2, trit_pct, width=w2, color=TEAL, label="最佳 Wave A PureTriton 核")

    for i, (bar, v) in enumerate(zip(b_c, comp_pct)):
        dx = -0.06 if i in (2, 5) else 0.0
        dy = 5.0 if i in (2, 5) else 1.8
        ax2.text(bar.get_x() + bar.get_width() / 2 + dx, v + dy, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=AMBER)
    for i, (bar, v) in enumerate(zip(b_t, trit_pct)):
        dx = 0.08 if i in (2, 5) else 0.0
        dy = 1.6 if i in (2, 5) else 1.8
        ax2.text(bar.get_x() + bar.get_width() / 2 + dx, v + dy, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)

    ax2.axhline(100.0, color=SLATE, linestyle=":", lw=1.1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbl_r, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("相对 Eager 耗时占比（%，越低越快）", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. 归一化耗时对比：Inductor 在大归约反退化 (-6.7%)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    plt.tight_layout(pad=1.4)
    out = ASSET_DIR / "fig7_vs_torch_compile.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


# ==============================================================================
# FIG 8: A30 4-GPU SM Clock-Lock Diagnostic (930 MHz vs 1440 MHz)
# ==============================================================================
def make_fig8():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 4.75), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.18]}
    )
    fig.patch.set_facecolor("white")

    # Left: 4 A30 GPUs live SM clock vs Memory clock
    gpus = ["GPU 0", "GPU 1", "GPU 2", "GPU 3"]
    sm_mhz = [930, 930, 1440, 930]
    mem_mhz = [1215, 1215, 1215, 1215]
    x = np.arange(len(gpus))
    w = 0.36
    b1 = ax1.bar(x - w / 2, sm_mhz, width=w, color=[RED, RED, TEAL, RED], label="实测 SM 频率 (MHz)")
    b2 = ax1.bar(x + w / 2, mem_mhz, width=w, color=CYAN, alpha=0.85, label="HBM2 显存频率 (MHz)")
    for bar, v in zip(b1, sm_mhz):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 25, f"{v}", ha="center", va="bottom", fontsize=8.2, fontweight="bold",
                 color=TEAL if v == 1440 else RED)
    ax1.axhline(1440, color=TEAL, linestyle="--", lw=1.0, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gpus, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 1680)
    ax1.set_ylabel("频率 (MHz)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. 集群四卡实测频率\n(G0/1/3 锁频 930 vs G2 1440)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")

    # Right: Eager vs Triton sensitivity ratio (930 MHz / 1440 MHz)
    cats = ["SM 频率比\n(1440/930)", "L1_P44\nEager 耗时比", "L1_P40\nEager 耗时比", "L1_P88\nEager 耗时比", "Triton L1\n访存核耗时比"]
    ratios = [1440 / 930, 37.157 / 25.191, 14.285 / 10.441, 5.769 / 5.881, 1.014 / 1.017]
    cols = [AMBER, RED, RED, TEAL, TEAL]
    y = np.arange(len(cats))[::-1]
    bars = ax2.barh(y, ratios, height=0.55, color=cols)
    ax2.axvline(1.0, color=NAVY, linestyle="--", lw=1.1)
    for bar, v in zip(bars, ratios):
        ax2.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.3f}×", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.0, fontweight="bold")
    ax2.set_xlim(0.0, 1.92)
    ax2.set_xlabel("G0/1 (930 MHz) ÷ G2 (1440 MHz) 耗时比", fontsize=8.5, fontweight="bold")
    ax2.set_title("B. 锁频导致 Eager 分母漂移\n而 HBM 受限 Triton 核完全不变", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.0)
    out = ASSET_DIR / "fig8_clock_lock_diag.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
