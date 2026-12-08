"""§5.6、表 6 和补充材料图 S3：R08 的因果动态停止与同一方法固定时窗最高 ITR、各数据集最佳现有方法的比较，以及速度—准确率曲线。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_figures import CURVE_METHODS, HOSTS, rows, window_rows
from scripts.paper_result_tables import DATASETS, WINDOWS, compare, save
from scripts.paper_style import DOUBLE, INK2, METHOD, REF, plt, save as save_figure, title
from scripts.r08_stopping_three_hosts import SOURCE
from scripts.t06_ucsd import itr

TARGETS = dict(Benchmark=40, BETA=40, UCSD=12, Wearable=12, eldBETA=9)


def statistics():
    cds, fixed = {}, {}
    for r in rows(ROOT / "results/r08/per_subject.csv"):
        cds.setdefault((r["dataset"], r["method"]), {})[int(r["subject"])] = float(r["itr"])
    for r in window_rows():
        fixed.setdefault((r["dataset"], r["method"], r["window"]), {})[int(r["subject"])] = float(r["itr"])
    mean = lambda d: np.mean(list(d.values()))
    online = sum(HOSTS.values(), ())
    peak = {(ds, m): max((fixed[ds, m, w] for w in WINDOWS), key=mean) for ds in DATASETS for m in online}
    out = [compare(cds[ds, m], peak[ds, m], comparison=f"CDS - best fixed: {m}", dataset=ds) for ds in DATASETS for m in online]
    for ds in DATASETS:   # PILOT 的 CDS 与宿主的固定时窗最高值；各数据集最高的 PILOT 变体与最高的现有方法
        out += [compare(cds[ds, p], peak[ds, h], comparison=f"CDS {p} - best fixed {h}", dataset=ds) for h, p in HOSTS.values()]
        best = lambda ms: max(ms, key=lambda m: mean(cds[ds, m]))
        a, b = best([p for _, p in HOSTS.values()]), best(["fbcca", *(h for h, _ in HOSTS.values())])
        out.append(compare(cds[ds, a], cds[ds, b], comparison=f"best PILOT {a} - best existing {b}", dataset=ds))
    save("stopping", out)


def check_thresholds_and_curves():
    table = {}
    for r in rows(ROOT / "results/r08/summary.csv"):
        table.setdefault((r["dataset"], r["method"]), []).append(r)
    for (ds, m), rs in table.items():
        source = [float(r["itr"]) for r in table[SOURCE[ds], m]]
        if rs[int(np.flatnonzero(np.array(source) == max(source))[-1])]["selected"] != "True":
            print(f"按全部目标的 ITR 选出的 θ 不同：{ds} {m}")
    curve = lambda ds, m: np.array(sorted((float(r["stop"]), 100 * float(r["acc_all"])) for r in table[ds, m])).T
    for ds in DATASETS:
        for h, p in HOSTS.values():
            (xh, yh), (xp, yp) = curve(ds, h), curve(ds, p)
            x = np.linspace(max(xh[0], xp[0]), min(xh[-1], xp[-1], 0.9), 601)   # 0.94 s 附近 Benchmark 的 OAECA 两条曲线重合
            d = np.interp(x, xp, yp) - np.interp(x, xh, yh)
            assert d.min() > 0   # §5.6：0.9 s 以内 PILOT 的曲线高于宿主
            print(f"{ds:10s}{p:13s} 同一停止时间下的准确率差：最小 {d.min():+.1f}（{x[d.argmin()]:.2f} s），最大 {d.max():+.1f}；1.0 s 一侧 {yp[-1] - yh[-1]:+.1f}")
    return curve


def figure(curve):
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.3))
    for ax, name in zip(axes.flat, DATASETS):
        levels = (100, 150, 200) if TARGETS[name] == 40 else (50, 100, 150)
        grid = np.linspace(0.75, 1.55, 60)
        for b in levels:   # ITR 等值线：给定选择时间（停止时间 + 0.5 s）下达到该 ITR 所需的准确率
            accs = np.linspace(0.05, 1, 2000)
            need = np.array([accs[np.argmin(np.abs(itr(accs, TARGETS[name], t) - b))] for t in grid])
            ok = need < 0.995
            ax.plot(grid[ok] - 0.5, 100 * need[ok], color=REF, lw=0.5, ls=(0, (2, 2)))
            ax.text(1.03, 100 * need[ok][-1], str(b), fontsize=5.5, color=INK2, va="center")
        for m in CURVE_METHODS:
            label, color, ls = METHOD[m]
            ax.plot(*curve(name, m), color=color, ls=ls, marker="o", ms=2.2, lw=1.1, label=label)
        ax.set(xlim=(0.28, 1.02), xlabel="Mean stopping time (s)", ylabel="All-target accuracy (%)")
        title(ax, "abcde"[DATASETS.index(name)], "Wearable (wet)" if name == "Wearable" else name)
    axes[1, 2].axis("off")
    axes[1, 2].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", fontsize=7, handlelength=3)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save_figure(fig, "speed_accuracy")


if __name__ == "__main__":
    statistics()
    figure(check_thresholds_and_curves())
