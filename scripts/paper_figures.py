"""论文结果图（统一风格见 paper_style.py）。只读已有结果，不重新运行任何方法。

图与证据：
  learning_curves       在线学习曲线（5 个数据集，均值 ± 被试间标准误）——先验老师让适应更早起效
  subject_scatter       逐被试：OAECA + 老师 对 OAECA-M（5 个数据集）——提升是否普遍
  prior_quality_vs_gain 先验质量与老师收益（6 个条件 × 2 个宿主）——机制与适用边界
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
from scripts.paper_style import (AQUA, BLUE, DOUBLE, INK, INK2, METHOD, ORANGE, REF, SINGLE, band, fmt_p,
                                 mean_marker, plt, save, title)
from scripts.wp1_summarize import paired
from ssvep1 import data
from ssvep1.cir import _design, fit_cir

R = data.CACHE.parent / "results"
DATASETS = {"Benchmark": 35, "BETA": 70, "UCSD": 10, "Wearable (wet)": 102, "eldBETA": 100}
UNSEEN = {"Benchmark": np.arange(16, 24), "BETA": np.arange(16, 24), "UCSD": np.array([1, 4, 7, 10]),
          "Wearable (wet)": np.array([1, 4, 7, 10]), "eldBETA": np.array([3, 4, 5])}
CURVE_METHODS = ("fbcca", "cir", "oacca", "oacca_teacher", "oaeca_m", "fuse_prior")


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def predictions(ds, subject):
    """y (10, n) 与 {方法: 预测 (10, n)}；各任务的呈现顺序在运行时已断言一致，这里再核对一次。"""
    if ds in ("Benchmark", "BETA"):
        c = np.load(R / f"t05/C/{ds}/S{subject}.npz")
        a, b = np.load(R / f"t07/{ds}_S{subject}.npz"), np.load(R / f"t08/{ds}_S{subject}.npz")
        assert np.array_equal(c["order"], a["orders"]) and np.array_equal(a["orders"], b["orders"])
        return a["y"], dict(fbcca=c["fbcca"], cir=c["cir"], oacca=c["oacca_original"], oaeca_m=c["oaeca_m"],
                            oacca_teacher=b["oacca_teacher"], fuse_prior=a["fuse_prior"])
    if ds == "UCSD":
        c = np.load(R / f"t06/S{subject}.npz")
        a, b = np.load(R / f"t07/UCSD_S{subject}.npz"), np.load(R / f"t08/UCSD_S{subject}.npz")
        assert np.array_equal(c["orders"], a["orders"]) and np.array_equal(a["orders"], b["orders"])
        return a["y"], dict(fbcca=c["fbcca"], cir=c["cir"], oacca=c["oacca_original"], oaeca_m=c["oaeca_m"],
                            oacca_teacher=b["oacca_teacher"], fuse_prior=a["fuse_prior"])
    d = np.load(R / (f"t09/wet_S{subject}.npz" if ds == "Wearable (wet)" else f"e01/w0.5/S{subject}.npz"))
    if ds == "eldBETA":
        assert np.array_equal(d["unseen"], UNSEEN[ds])
    return d["y"], {k: d[k] for k in CURVE_METHODS}


def shared_legend(fig, ax, ncol=6, y=1.0):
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
    axes[0].set_ylabel("Unseen-frequency accuracy (%)")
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


def mean_of(path, filt, variant, key="acc_unseen"):
    return 100 * np.mean([float(r[key]) for r in rows(path) if filt(r) and r["variant"] == variant])


def prior_quality_points():
    t5 = rows(ROOT / "results/t05/C/per_subject.csv")
    m5 = lambda ds, m: 100 * np.mean([float(r["acc40_unseen"]) for r in t5 if r["dataset"] == ds and r["method"] == m])
    t07, t08, t06, t09 = (ROOT / f"results/{t}/per_subject.csv" for t in ("t07", "t08", "t06", "t09"))
    pts = {}
    for ds in ("Benchmark", "BETA"):
        same = lambda r, ds=ds: r["dataset"] == ds
        pts[ds] = (m5(ds, "cir") - m5(ds, "fbcca"), mean_of(t08, same, "oacca_teacher") - mean_of(t08, same, "oacca"),
                   mean_of(t07, same, "oaeca_prior") - mean_of(t07, same, "oaeca_m"))
    u = lambda r: r["dataset"] == "UCSD"
    pts["UCSD"] = (mean_of(t06, lambda r: True, "cir", "acc12_unseen") - mean_of(t06, lambda r: True, "fbcca", "acc12_unseen"),
                   mean_of(t08, u, "oacca_teacher") - mean_of(t08, u, "oacca"), mean_of(t07, u, "oaeca_prior") - mean_of(t07, u, "oaeca_m"))
    for el, name in (("wet", "Wearable, wet"), ("dry", "Wearable, dry")):
        f = lambda r, el=el: r["electrode"] == el
        pts[name] = (mean_of(t09, f, "cir") - mean_of(t09, f, "fbcca"), mean_of(t09, f, "oacca_teacher") - mean_of(t09, f, "oacca"),
                     mean_of(t09, f, "oaeca_prior") - mean_of(t09, f, "oaeca_m"))
    e01 = [r for r in rows(ROOT / "results/e01/per_subject.csv") if r["window"] == "0.5"]   # E01 的准确率已是百分数
    me = lambda m: np.mean([float(r["acc_unseen"]) for r in e01 if r["method"] == m])
    pts["eldBETA"] = (me("cir") - me("fbcca"), me("oacca_teacher") - me("oacca"), me("oaeca_prior") - me("oaeca_m"))
    return pts


def fig_prior_quality():
    pts = prior_quality_points()
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    ax.axhline(0, color=INK2, lw=0.6), ax.axvline(0, color=INK2, lw=0.6)
    for name, (x, g1, g2) in pts.items():
        hollow = name == "Wearable, dry"        # 干电极上 OACCA 低于 FBCCA，空心标出（见图注）
        ax.plot([x, x], [g1, g2], color=REF, lw=0.6, zorder=2)
        for g, color, marker in ((g1, BLUE, "o"), (g2, AQUA, "s")):
            ax.plot(x, g, marker, ms=5.5, color=color, mfc="white" if hollow else color, mec=color if hollow else "white",
                    mew=1.1 if hollow else 0.8, zorder=4)
        offset, ha, va = {"UCSD": ((-30, -14), "left", "bottom"), "Wearable, dry": ((7, -4), "left", "center"),
                          "Wearable, wet": ((7, 0), "left", "center"),
                          "eldBETA": ((0, 7), "center", "bottom")}.get(name, ((3, 5), "left", "bottom"))
        ax.annotate(name, (x, max(g1, g2) if name != "Wearable, dry" else g2),
                    textcoords="offset points", xytext=offset, fontsize=6.3, color=INK2, ha=ha, va=va)
    ax.plot([], [], "o", ms=5, color=BLUE, mec="white", label="OACCA host")
    ax.plot([], [], "s", ms=5, color=AQUA, mec="white", label="OAECA host")
    ax.set_xlim(-17, 30), ax.set_ylim(-9.5, 29)
    ax.set_xlabel("Zero-cal. prior − FBCCA, unseen accuracy (points)")
    ax.set_ylabel("Gain from prior teacher (points)")
    ax.legend(loc="upper left", handletextpad=0.3)
    fig.tight_layout()
    save(fig, "prior_quality_vs_gain")
    with open(ROOT / "results/paper/figs/prior_quality_points.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "prior_minus_fbcca", "gain_oacca_host", "gain_oaeca_host"])
        for name, v in pts.items():
            w.writerow([name, *np.round(v, 2)])


def fig_window_curves():
    t10 = rows(ROOT / "results/t10/per_subject.csv")
    # E01 的准确率是百分数，换成与 T10 相同的比例
    t10 += [dict(r, dataset="eldBETA", acc_unseen=float(r["acc_unseen"]) / 100) for r in rows(ROOT / "results/e01/per_subject.csv")]
    names = {"Benchmark": "Benchmark", "BETA": "BETA", "UCSD": "UCSD", "Wearable (wet)": "Wearable", "eldBETA": "eldBETA"}
    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE, 3.7), sharex=True)
    for i, ds in enumerate(DATASETS):
        sub = [r for r in t10 if r["dataset"] == names[ds]]
        windows = sorted({float(r["window"]) for r in sub})
        for row, key, label in ((0, "acc_unseen", "Unseen-frequency accuracy (%)"), (1, "itr", "ITR (bits/min)")):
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
    ax.set_ylabel("Unseen-frequency accuracy (%)")
    fig.tight_layout()
    shared_legend(fig, ax, ncol=2)
    save(fig, "latency_sensitivity")


def fig_supplement():
    """T16：未见目标数（A）与源被试数（C）对未见目标准确率；C 的被试值先对 3 次抽取平均。"""
    t16 = rows(ROOT / "results/t16/per_subject.csv")
    base = dict(every="10", rank="3", kernel="90")
    methods = ("fbcca", "cir", "oaeca_m", "on_dual", "fuse_prior")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 4.0))
    for i, ds in enumerate(("Benchmark", "BETA")):
        sub = [r for r in t16 if r["dataset"] == ds and all(r[k] == v for k, v in base.items())]
        panels = ((0, ("grid8", "grid20", "grid32"), "unseen", lambda r: r["n_source"] == "all",
                   ["8", "20", "32"], "Number of unseen targets (of 40)"),
                  (1, ("5", "10", "20", "all"), "n_source", lambda r: r["unseen"] == "grid8",
                   ["5", "10", "20", f"All ({'31–32' if ds == 'Benchmark' else '63'})"], "Number of source subjects"))
        for row, levels, key, keep, ticks, xlabel in panels:
            ax = axes[row, i]
            for m in methods:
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
    shared_legend(fig, axes[0, 0], ncol=5)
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
