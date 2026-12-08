"""论文的解释性图（只读已有结果与先验拟合，不运行在线方法）。

prior_interpretation  (a–c) 未见频率的生成模板与新被试实测平均（Benchmark，子带 1）；
                      (d,e) 先验空间滤波器的激活模式（Haufe 等的 A = Σw，Benchmark、BETA，子带 1–3）；
                      (f–k) 按 5×8 屏幕布局的逐目标准确率变化：三种 PILOT 变体各减去自己的宿主（Benchmark、BETA）。
pseudolabel_curves    宿主实际用于更新的伪标签准确率随呈现位置的变化（T17、T12、E01），有/无教师，五个数据集。
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t10_window_curve as t10
from scripts.paper_figures import HOSTS, predictions, template_traces
from scripts.paper_style import AQUA, BLUE, DOUBLE, INK, INK2, ORANGE, VIOLET, plt, save, title
from ssvep1 import data

T17 = data.CACHE.parent / "results/t17"
T12 = data.CACHE.parent / "results/t12/B/online"
E01 = data.CACHE.parent / "results/e01/w0.5"
# 9 导联的示意位置（俯视，前上后下），顺序同 data.CH：Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2
POS = np.array([(0, .62), (-.64, .26), (-.33, .26), (0, .26), (.33, .26), (.64, .26), (-.33, -.1), (0, -.1), (.33, -.1)])
NAMES = ("Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2")


def patterns(name, bands=(0, 1, 2)):
    """每折先验的空间滤波器 → 激活模式（训练被试协方差 × w），符号对齐到 Oz 为正，各折平均后按最大绝对值归一。"""
    ds = t10.load_dataset(name, 0.5)
    out = np.zeros((len(bands), 9))
    for _, train, _ in ds.folds:
        w, _, _ = t10.fit_prior(ds, train)
        for i, k in enumerate(bands):
            xb = ds.x[train][:, :, k].astype(np.float64)
            xb = xb - xb.mean(-1, keepdims=True)
            cov = np.einsum("nict,nidt->cd", xb, xb)
            a = cov @ w[k]
            out[i] += a * np.sign(a[7]) / np.abs(a).max()
    return out / np.abs(out).max(1, keepdims=True)


def head(ax, values, label):
    ax.add_patch(Circle((0, .25), .98, fill=False, lw=0.7, color=INK2))
    ax.plot([-.1, 0, .1], [1.21, 1.31, 1.21], color=INK2, lw=0.7)  # 鼻尖：前方朝上
    norm = TwoSlopeNorm(0, -1, 1)
    for (x, y), v in zip(POS, values):
        ax.add_patch(Circle((x, y), .15, color=plt.cm.RdBu_r(norm(v)), ec="white", lw=0.6))
    ax.text(0, -1.02, label, ha="center", fontsize=6.5, color=INK2)
    ax.set_xlim(-1.1, 1.1), ax.set_ylim(-1.12, 1.35), ax.set_aspect("equal"), ax.axis("off")


def target_gains(name):
    """{宿主: 每个目标上 PILOT − 宿主的准确率 (5, 8)}，0.5 s，在被试和呈现顺序上汇总。"""
    gain = {h: np.zeros(40) for h in HOSTS}
    cnt = np.zeros(40)
    for s in range(1, t10.SUBJECTS[name] + 1):
        y, pred = predictions(name, s)
        for h, (host, pilot) in HOSTS.items():
            np.add.at(gain[h], y.ravel(), ((pred[pilot] == y).astype(int) - (pred[host] == y)).ravel())
        np.add.at(cnt, y.ravel(), 1)
    return {h: (100 * v / cnt).reshape(5, 8) for h, v in gain.items()}


def fig_prior_interpretation():
    t, freqs, real, gen, n = template_traces()
    z = lambda v: (v - v.mean()) / v.std()
    fig = plt.figure(figsize=(DOUBLE, 6.0))
    outer = fig.add_gridspec(3, 1, height_ratios=(1.2, 1.0, 2.3), hspace=0.42)
    top, mid, bot = outer[0].subgridspec(1, 3, wspace=0.12), outer[1].subgridspec(1, 6, wspace=0.1), \
        outer[2].subgridspec(2, 4, hspace=0.35, wspace=0.12, width_ratios=(1, 1, 1, 0.035))
    for i in range(3):
        ax = fig.add_subplot(top[i])
        ax.plot(t, z(real[i]), color=INK2, lw=1.0, label=f"New subjects, measured (n = {n})")
        ax.plot(t, z(gen[i]), color=ORANGE, lw=1.1, ls=(0, (3, 1.5)), label="pCIR template")
        ax.text(0.99, 0.04, f"r = {np.corrcoef(gen[i], real[i])[0, 1]:.2f}", transform=ax.transAxes, ha="right",
                fontsize=6.6, color=INK)
        ax.set_ylim(-3, 2.6), ax.set_xlabel("Time in window (ms)")
        title(ax, "abc"[i], f"{freqs[i]:.1f} Hz (unseen)")
        if i == 0:
            ax.set_ylabel("Filtered signal (z)")
            h, l = ax.get_legend_handles_labels()
        else:
            ax.set_yticklabels([])
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.895), handlelength=2.6, columnspacing=1.4)
    for row, name in enumerate(("Benchmark", "BETA")):
        pats = patterns(name)
        for i in range(3):
            ax = fig.add_subplot(mid[row * 3 + i])
            head(ax, pats[i], f"sub-band {i + 1}")
            if i == 0:
                title(ax, "de"[row], f"{name}: spatial pattern")
        for j, (host, g) in enumerate(target_gains(name).items()):
            ax = fig.add_subplot(bot[row, j])
            im = ax.imshow(g, cmap="RdBu_r", vmin=-35, vmax=35)
            print(f"{name} PILOT-{host}: {(g > 0).sum()}/40 个目标提高，未见 {(g[2] > 0).sum()}/8，范围 {g.min():.1f} 至 {g.max():.1f}")
            ax.add_patch(Rectangle((-.5, 1.5), 8, 1, fill=False, ec=INK, lw=1.2, ls=(0, (3, 1.5))))
            ax.set_xticks([]), ax.set_yticks([])
            title(ax, "fghijk"[row * 3 + j], f"{name}: PILOT-{host}")
    cb = fig.colorbar(im, cax=fig.add_subplot(bot[:, 3]))
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Gain over host (points)", fontsize=6.5)
    save(fig, "prior_interpretation")


def fig_pseudolabel_curves(bin_size=20):
    names = ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA")
    series = (("lab_oacca", "OACCA", BLUE, (0, (3, 1.8))), ("lab_oacca_teacher", "OACCA+T", BLUE, "-"),
              ("lab_oaeca_m", "OAECA-M", AQUA, (0, (3, 1.8))), ("lab_oaeca_prior", "OAECA+T", AQUA, "-"),
              ("otdca", "Online TDCA", VIOLET, (0, (3, 1.8))), ("on_dual", "OTDCA+T", VIOLET, (0, (3, 3))))
    fig, axes = plt.subplots(1, 5, figsize=(DOUBLE, 2.1), sharey=True)
    for ax, name in zip(axes, names):
        n = 100 if name == "eldBETA" else t10.SUBJECTS[name]
        curves = {k: [] for k, *_ in series}
        for s in range(1, n + 1):
            d = np.load(E01 / f"S{s}.npz" if name == "eldBETA" else T17 / f"{name}_S{s}.npz")
            tdca = d if name == "eldBETA" else np.load(T12 / f"{name}_w0.5/S{s}.npz")   # 在线 TDCA 用自己的预测更新
            assert np.array_equal(tdca["y"], d["y"]) and np.array_equal(tdca["on_dual"], d["lab_oacca_teacher"])
            for k in curves:
                c = ((tdca if k in ("otdca", "on_dual") else d)[k] == d["y"]).mean(0)                  # 按呈现位置，10 种顺序平均
                nb = len(c) // bin_size
                curves[k].append(c[:nb * bin_size].reshape(nb, bin_size).mean(1))
        for k, lab, col, ls in series:
            v = 100 * np.array(curves[k])
            x = (np.arange(v.shape[1]) + 0.5) * bin_size
            m, se = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
            if k != "on_dual":   # OTDCA+T 与 OACCA+T 的标签都是教师的预测，两线重合，画成蓝紫相间
                ax.fill_between(x, m - se, m + se, color=col, alpha=0.13, lw=0)
            ax.plot(x, m, color=col, ls=ls, lw=1.3, label=lab)
        ax.set_xlabel("Trial position")
        title(ax, "abcde"[names.index(name)], f"{name}" + (" (wet)" if name == "Wearable" else ""))
    axes[0].set_ylabel("Pseudo-label accuracy (%)")
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    h[-1] = plt.Line2D([], [], color=VIOLET, lw=1.3)
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "pseudolabel_curves")


if __name__ == "__main__":
    fig_prior_interpretation()
    fig_pseudolabel_curves()
