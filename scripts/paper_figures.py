"""论文结果图（统一风格见 paper_style.py）。只读已有结果，不重新运行任何方法。

图与证据：
  learning_curves       在线学习曲线（5 个数据集，均值 ± 被试间标准误）——先验老师让适应更早起效
  subject_scatter       逐被试：OAECA + 老师 对 OAECA-M（5 个数据集）——提升是否普遍
  prior_quality_vs_gain 先验质量与老师收益（5 个数据集 × 3 个宿主）——机制与适用边界
  window_curves         窗长曲线：未见准确率与 ITR（5 个数据集）——短窗优势、长窗持平
  latency_sensitivity   测试时延迟错配的敏感性——相位锁定先验的边界
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_style import (AQUA, BLUE, DOUBLE, INK, INK2, METHOD, ORANGE, REF, SINGLE, VIOLET, band, fmt_p,
                                 mean_marker, plt, save, title)
from scripts.t06_ucsd import itr
from scripts.wp1_summarize import paired
from ssvep1 import data
from ssvep1.cir import _design, fit_cir

R = data.CACHE.parent / "results"
DATASETS = {"Benchmark": 35, "BETA": 70, "UCSD": 10, "Wearable (wet)": 102, "eldBETA": 100}
UNSEEN = {"Benchmark": np.arange(16, 24), "BETA": np.arange(16, 24), "UCSD": np.array([1, 4, 7, 10]),
          "Wearable (wet)": np.array([1, 4, 7, 10]), "eldBETA": np.array([3, 4, 5])}
HOSTS = {"OACCA": ("oacca", "fuse_teacher"), "OAECA": ("oaeca_m", "fuse_prior"), "OTDCA": ("otdca", "fuse_otdca")}   # 宿主、PILOT
CURVE_METHODS = ("fbcca", *sum(HOSTS.values(), ()))


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def predictions(ds, subject):
    """y (10, n) 与 {方法: 预测 (10, n)}，0.5 s；各任务的呈现顺序在运行时已断言一致，这里再核对一次。"""
    if ds == "eldBETA":
        d = np.load(R / f"e01/w0.5/S{subject}.npz")
        assert np.array_equal(d["unseen"], UNSEEN[ds])
        return d["y"], {k: d[k] for k in CURVE_METHODS}
    name = ds.split(" ")[0]
    a, b = np.load(R / f"t17/{name}_S{subject}.npz"), np.load(R / f"t12/B/online/{name}_w0.5/S{subject}.npz")
    c = np.load(R / {"UCSD": f"t06/S{subject}.npz", "Wearable": f"t09/wet_S{subject}.npz"}.get(name, f"t05/C/{name}/S{subject}.npz"))
    for d in (b, c):
        assert np.array_equal(a["orders"], d["orders" if "orders" in d.files else "order"]) and np.array_equal(a["y"], d["y"])
    return a["y"], {k: (c if k == "fbcca" else b if k in HOSTS["OTDCA"] else a)[k] for k in CURVE_METHODS}


def shared_legend(fig, ax, ncol=7, y=1.0):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), handlelength=2.6, columnspacing=1.4)


def fig_learning_curves(bin_size=20):
    fig, axes = plt.subplots(1, 5, figsize=(DOUBLE, 2.05))
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        curves = {k: [] for k in CURVE_METHODS}
        for s in range(1, DATASETS[ds] + 1):
            y, pred = predictions(ds, s)
            unseen = np.isin(y, UNSEEN[ds])
            n_bins = y.shape[1] // bin_size
            for k in curves:
                correct = pred[k] == y
                curves[k].append([correct[:, j * bin_size:(j + 1) * bin_size][unseen[:, j * bin_size:(j + 1) * bin_size]].mean()
                                  for j in range(n_bins)])
        x = (np.arange(n_bins) + 0.5) * bin_size
        for k in CURVE_METHODS:
            band(ax, x, 100 * np.array(curves[k]), k)
        title(ax, "abcde"[i], ds)   # n 写在图题里
        ax.set_xlim(0, n_bins * bin_size)
        ax.set_xlabel("Trial position")
    axes[0].set_ylabel("Unseen-target accuracy (%)")
    fig.tight_layout(w_pad=1.2)
    shared_legend(fig, axes[0])
    save(fig, "learning_curves")


def per_subject(path, key, value, variant, acc="acc_unseen"):
    return {int(r["subject"]): float(r[acc]) for r in rows(path) if r[key] == value and r["variant"] == variant}


def fig_subject_scatter():
    e01 = [r for r in rows(ROOT / "results/e01/per_subject.csv") if r["window"] == "0.5"]   # E01 的准确率已是百分数
    fig, axes = plt.subplots(1, 5, figsize=(DOUBLE, 1.85))
    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        if ds == "eldBETA":
            ours, base = ({int(r["subject"]): float(r["acc_unseen"]) / 100 for r in e01 if r["method"] == m}
                          for m in ("fuse_prior", "oaeca_m"))
        elif ds == "Wearable (wet)":
            ours, base = (per_subject(ROOT / "results/t09/per_subject.csv", "electrode", "wet", v) for v in ("fuse_prior", "oaeca_m"))
        else:
            ours, base = (per_subject(ROOT / "results/t07/per_subject.csv", "dataset", ds, v) for v in ("fuse_prior", "oaeca_m"))
        s = sorted(ours)
        a, b = 100 * np.array([base[j] for j in s]), 100 * np.array([ours[j] for j in s])
        p = paired(b / 100, a / 100)["p_value"]  # 与判据表相同：差值取 12 位小数后再检验
        ax.plot([0, 100], [0, 100], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(a, b, s=7, color=AQUA, alpha=0.55, lw=0, zorder=3)
        mean_marker(ax, a.mean(), b.mean(), AQUA)
        ax.text(0.97, 0.04, f"Δ = {np.mean(b - a):+.1f} points\n{fmt_p(p)}\n{int((b > a).sum())}/{len(s)} above diagonal",
                transform=ax.transAxes, va="bottom", ha="right", fontsize=6.3, color=INK, zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
        ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.set_aspect("equal")
        ax.set_xticks([0, 50, 100]), ax.set_yticks([0, 50, 100])
        title(ax, "abcde"[i], ds)
        ax.set_xlabel("OAECA-M (%)")
    axes[0].set_ylabel("PILOT-OAECA (%)")
    fig.tight_layout(w_pad=1.0)
    save(fig, "subject_scatter")


def prior_quality_points():
    """{数据集: (pCIR − FBCCA, 教师使 OACCA、OAECA、在线 TDCA 提高的点数)}；后三项与表 5 相同，取 paper_result_tables.py 的结果。"""
    paper = ROOT / "results/paper"
    x = {r["dataset"]: float(r["mean_diff"]) for r in rows(paper / "extra_tests.csv") if (r["a"], r["b"]) == ("pCIR", "FBCCA")}
    gain = {(r["host"], r["dataset"]): float(r["mean_diff"]) for r in rows(paper / "routes.csv") if r["comparison"] == "labels"}
    return {ds: (x[ds], *(gain[h, ds] for h in HOSTS)) for ds in ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA")}


def fig_prior_quality():
    pts = prior_quality_points()
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    ax.axhline(0, color=INK2, lw=0.6), ax.axvline(0, color=INK2, lw=0.6)
    for name, (x, *gains) in pts.items():
        ax.plot([x, x], [min(gains), max(gains)], color=REF, lw=0.6, zorder=2)
        for dx, g, color, marker in zip((-0.7, 0, 0.7), gains, (BLUE, AQUA, VIOLET), "os^"):   # 横向略错开，避免重叠
            ax.plot(x + dx, g, marker, ms=5.5, color=color, mec="white", mew=0.8, zorder=4)
        offset, ha, va = {"Wearable": ((1, 7), "center", "bottom"), "Benchmark": ((-5, 5), "center", "bottom")}.get(name, ((0, 7), "center", "bottom"))
        ax.annotate(name, (x, max(gains)), textcoords="offset points", xytext=offset, fontsize=6.3, color=INK2, ha=ha, va=va)
    ax.plot([], [], "o", ms=5, color=BLUE, mec="white", label="OACCA host")
    ax.plot([], [], "s", ms=5, color=AQUA, mec="white", label="OAECA host")
    ax.plot([], [], "^", ms=5, color=VIOLET, mec="white", label="Online TDCA host")
    ax.set_xlim(-18, 27), ax.set_ylim(-2, 31)
    ax.set_xlabel("Zero-cal. prior − FBCCA, unseen accuracy (points)")
    ax.set_ylabel("Gain from prior teacher (points)")
    fig.tight_layout()
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.54, 0.98), handletextpad=0.2, columnspacing=1.2)
    save(fig, "prior_quality_vs_gain")
    with open(ROOT / "results/paper/figs/prior_quality_points.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "prior_minus_fbcca", "gain_oacca_host", "gain_oaeca_host", "gain_otdca_host"])
        for name, v in pts.items():
            w.writerow([name, *np.round(v, 2)])


def window_rows():
    """各时窗的逐被试结果，准确率为比例。T10 没有在线 TDCA，由 T12 已存的预测按 T10 的定义计算。"""
    out = rows(ROOT / "results/t10/per_subject.csv")
    out += [dict(r, dataset="eldBETA", acc_unseen=float(r["acc_unseen"]) / 100) for r in rows(ROOT / "results/e01/per_subject.csv")]
    for ds, n, targets in (("Benchmark", 35, 40), ("BETA", 70, 40), ("UCSD", 10, 12), ("Wearable", 102, 12)):
        for w in ("0.3", "0.5", "0.7", "1.0"):
            for s in range(1, n + 1):
                d = np.load(R / f"t12/B/online/{ds}_w{w}/S{s}.npz")
                for m in HOSTS["OTDCA"]:
                    c = d[m] == d["y"]
                    out.append(dict(dataset=ds, window=w, method=m, subject=s, acc_unseen=c[np.isin(d["y"], d["unseen"])].mean(),
                                    acc_all=c.mean(), itr=float(itr(c.mean(), targets, float(w) + 0.5))))
    return out


def fig_window_curves():
    t10 = window_rows()
    names = {"Benchmark": "Benchmark", "BETA": "BETA", "UCSD": "UCSD", "Wearable (wet)": "Wearable", "eldBETA": "eldBETA"}
    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE, 3.7), sharex=True)
    for i, ds in enumerate(DATASETS):
        sub = [r for r in t10 if r["dataset"] == names[ds]]
        windows = sorted({float(r["window"]) for r in sub})
        for row, key, label in ((0, "acc_unseen", "Unseen-target accuracy (%)"), (1, "itr", "ITR (bits/min)")):
            ax = axes[row, i]
            for m in CURVE_METHODS:
                vals = np.array([[float(r[key]) for r in sorted((r for r in sub if r["method"] == m and float(r["window"]) == w),
                                                               key=lambda r: int(r["subject"]))] for w in windows]).T
                band(ax, windows, vals * (100 if key == "acc_unseen" else 1), m)
            ax.set_xticks(windows)
            if i == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Window length (s)")
        title(axes[0, i], "abcde"[i], f"{ds}")
        title(axes[1, i], "fghij"[i])
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    shared_legend(fig, axes[0, 0])
    save(fig, "window_curves")


def template_traces():
    """Benchmark 10 折：每名被试作为新被试时，用其所在折的先验（只用训练被试见过频率拟合）生成未见频率的模板，
    并用同一折的空间滤波器投影该被试的实测平均；35 名被试分别取平均。子带 1。合成图见 paper_interpret.py。"""
    x, y, f, p = data.load(0.5)
    unseen = data.target_split(f, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    n = x.shape[-1]
    gens, reals = [], []
    for fold, train, test in data.folds():
        w, r = fit_cir(x, y, train, seen, f, p)
        g = (_design(f, p, n) @ r.T).reshape(40, n, -1)[:, :, 0]
        g = g / np.linalg.norm(g, axis=1, keepdims=True)              # 每折先验尺度不同，先单位化再平均
        means = x[test].reshape(len(test), 6, 40, *x.shape[2:])[:, :, :, 0].mean(1)
        for s in range(len(test)):
            gens.append(g)
            reals.append(np.einsum("fct,c->ft", means[s], w[0]))
    picks = [c for c in unseen if f[c] in (8.4, 11.4, 14.4)]
    gen, real = np.mean(gens, 0)[picks], np.mean(reals, 0)[picks]
    return 1000 * np.arange(n) / data.FS, f[picks], real, gen, len(reals)


def fig_latency():
    rs = [r for r in rows(ROOT / "results/t02b/sweep.csv") if r["metric"] == "acc40_unseen" and not r["band"]]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    ax.axhline(100 / 40, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(40, 100 / 40 + 0.8, "chance", ha="right", fontsize=6.3, color=INK2)
    for m, label, key in (("fbcca", "FBCCA", "fbcca"), ("cir", "pCIR (zero-cal.)", "cir")):
        pts = sorted((int(r["delta_ms"]), 100 * float(r["mean"]), 100 * float(r["sd"]) / np.sqrt(35))
                     for r in rs if r["method"] == m)
        d, mu, se = map(np.array, zip(*pts))
        _, color, ls = METHOD[key]
        ax.fill_between(d, mu - se, mu + se, color=color, alpha=0.13, lw=0)
        ax.plot(d, mu, color=color, ls=ls, lw=1.3, label=label)
    ax.set_xlabel("Test-time latency mismatch δ (ms)")
    ax.set_ylabel("Unseen-target accuracy (%)")
    fig.tight_layout()
    shared_legend(fig, ax, ncol=2)
    save(fig, "latency_sensitivity")


def fig_supplement():
    """T16，在线 TDCA 取自 R09：未见目标数（A）与源被试数（C）对未见目标准确率；C 的被试值先对 3 次抽取平均。"""
    t16 = rows(ROOT / "results/t16/per_subject.csv") + rows(ROOT / "results/r09/per_subject.csv")
    base = dict(every="10", rank="3", kernel="90")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 4.0))
    for i, ds in enumerate(("Benchmark", "BETA")):
        sub = [r for r in t16 if r["dataset"] == ds and all(r[k] == v for k, v in base.items())]
        panels = ((0, ("grid8", "grid20", "grid32"), "unseen", lambda r: r["n_source"] == "all",
                   ["8", "20", "32"], "Number of unseen targets (of 40)"),
                  (1, ("5", "10", "20", "all"), "n_source", lambda r: r["unseen"] == "grid8",
                   ["5", "10", "20", f"All ({'31–32' if ds == 'Benchmark' else '63'})"], "Number of source subjects"))
        for row, levels, key, keep, ticks, xlabel in panels:
            ax = axes[row, i]
            for m in CURVE_METHODS:
                vals = []
                for lv in levels:
                    acc = {}
                    for r in sub:
                        if r["method"] == m and r[key] == lv and keep(r):
                            acc.setdefault(int(r["subject"]), []).append(float(r["acc_unseen"]))
                    vals.append([np.mean(acc[s]) for s in sorted(acc)])
                band(ax, np.arange(len(levels)), 100 * np.array(vals).T, m)
            ax.set_xticks(np.arange(len(levels)), ticks)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Unseen-target accuracy (%)")
            title(ax, "abcd"[2 * row + i], ds)
    fig.tight_layout(w_pad=1.5, h_pad=1.0)
    shared_legend(fig, axes[0, 0])
    save(fig, "supplement_unseen_sources")


def fig_electrodes():
    """T21：可穿戴两个电极索引的逐被试指标；菱形为 Zhu 等（2021）报告的（湿，干）均值。"""
    t21 = rows(ROOT / "results/t21/electrode_per_subject.csv")
    get = lambda idx, k: np.array([float(r[k]) for r in t21 if r["index"] == str(idx)])
    panels = (("impedance", "Impedance (k$\\Omega$)", True, (19.20, 261.74)),
              ("raw_sd", "Raw signal SD ($\\mu$V)", True, None),
              ("line50", "50-Hz power ($\\mu$V$^2$/Hz)", True, None),
              ("fbcca_1s", "FBCCA accuracy (1 s)", False, (0.73, 0.53)))
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.3))
    for ax, (k, label, log, paper), letter in zip(axes, panels, "abcd"):
        x, y = get(1, k), get(0, k)
        ax.scatter(x, y, s=6, color=BLUE, alpha=0.6, lw=0)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        if paper:
            ax.scatter(*paper, marker="D", s=28, color=ORANGE, edgecolor="white", lw=0.6, zorder=3)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        pad = (hi / lo) ** 0.05 if log else 0.05 * (hi - lo)
        lim = (lo / pad, hi * pad) if log else (lo - pad, hi + pad)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Index 2 (documented dry)", fontsize=7)
        ax.set_ylabel("Index 1 (documented wet)" if letter == "a" else "", fontsize=7)
        title(ax, letter, label)
    fig.tight_layout(w_pad=0.8)
    save(fig, "supplement_electrodes")


def main():
    for fn in (fig_learning_curves, fig_subject_scatter, fig_prior_quality, fig_window_curves, fig_latency,
               fig_supplement, fig_electrodes):
        fn()


if __name__ == "__main__":
    main()
