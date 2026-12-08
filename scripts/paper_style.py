"""论文图的统一风格：参照 ASD-EEG 项目（Nature 子刊风格）与 norman-figure 的原则。

- 按最终版面出图：双栏 7.2 in（183 mm），单栏 3.5 in（89 mm）；Arial 7–8 pt；PDF 文字可编辑（Type 42）。
- 配色取 dataviz 参考调色板（ASD-EEG 用的同一套），方法与颜色的对应在所有图中固定：
  OACCA 系 = 蓝，OAECA 系 = 青绿，在线 TDCA 系 = 紫，群体先验 = 橙，FBCCA/参照 = 灰；同一宿主虚线 = 原方法，实线 = 加先验老师。
- 不确定性一律画出（均值 ± 被试间标准误），关键数字直接标注。
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/paper/figs"
DOUBLE, SINGLE = 7.2, 3.5                     # 英寸，对应 183 mm、89 mm
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#e4e3df", "#a3a29d"
BLUE, AQUA, ORANGE, RED, VIOLET = "#2a78d6", "#1baf7a", "#eb6834", "#e34948", "#4a3aa7"   # VIOLET 加深，色盲时与 BLUE 可分

# 方法 → (图例名, 颜色, 线型)；所有图共用
METHOD = {
    "fbcca": ("FBCCA", REF, (0, (1, 1.2))),
    "cir": ("pCIR (zero-cal.)", ORANGE, (0, (4, 1.5, 1, 1.5))),
    "on_dual": ("pCIR-OA (teacher)", ORANGE, "-"),
    "oacca": ("OACCA", BLUE, (0, (3, 1.8))),
    "oacca_teacher": ("OACCA+T", BLUE, "-"),
    "oaeca_m": ("OAECA-M", AQUA, (0, (3, 1.8))),
    "fuse_prior": ("PILOT-OAECA", AQUA, "-"),
    "fuse_teacher": ("PILOT-OACCA", BLUE, "-"),
    "otdca": ("Online TDCA", VIOLET, (0, (3, 1.8))),
    "fuse_otdca": ("PILOT-OTDCA", VIOLET, "-"),
}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.3,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})


def title(ax, letter, text=""):
    """Nature 风格的分图标题：加粗小写字母 + 标题，左对齐。"""
    ax.set_title(f"{letter}  {text}" if text else letter, loc="left", fontweight="bold", pad=4, color=INK)


def band(ax, x, values, key, label=True, lw=1.3):
    """values: (被试, 点) 的数组；画均值线与 ±1 标准误阴影。"""
    name, color, ls = METHOD[key]
    m = np.nanmean(values, 0)
    se = np.nanstd(values, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(values), 0))
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.13, lw=0)
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=name if label else None)


def mean_marker(ax, x, y, color, ms=6.5):
    ax.plot(x, y, "o", ms=ms, color=color, mec="white", mew=0.9, zorder=6)


def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return rf"$P = {p / 10 ** e:.1f}\times10^{{{e}}}$"
    return rf"$P = {p:.3f}$"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03,
                    metadata={"Creator": None, "Producer": None} if ext == "pdf" else None)
    plt.close(fig)
    print("saved", name, flush=True)
