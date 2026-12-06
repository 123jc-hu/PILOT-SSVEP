"""T20 A 组：已见/未见分列（A1）、全频率先验上界（A2）、先验与 FBCCA 择标的记录（A3）、速度—准确率曲线（A4）。

任务说明 docs/tasks/T20_review2_analyses.md。0.5 s，协议同 T10。A1、A4 只读已保存结果；A2、A3 需要回放。
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts import t11_dynamic_stopping as t11
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.paper_style import AQUA, DOUBLE, INK2, METHOD, ORANGE, REF, plt, save, title
from scripts.t06_ucsd import itr
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data, oaeca
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t20/A"
PREDICTIONS = data.CACHE.parent / "results/t20/A"
DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable")
BLOCKS = {"Benchmark": 6, "BETA": 4, "UCSD": 15, "Wearable": 10}
METHODS_A1 = ("fbcca", "cir", "oacca", "oaeca_m", "on_dual", "oacca_teacher", "fuse_teacher", "oaeca_prior", "fuse_prior")
DATA = {}


def fit_prior_targets(ds, train, targets):
    """与 t10.fit_prior 相同的拟合，只是拟合所用的目标集合由参数给定（targets = 已见目标时完全复现）。"""
    x, y, f, p = ds.x, ds.y, ds.freqs, ds.phases
    keep = np.flatnonzero(np.isin(y, targets))
    xs, ys = x[np.ix_(train, keep)], y[keep]
    w, r = fit_cir(xs, ys, np.arange(len(train)), targets, f, p, blocks=BLOCKS[ds.name])
    design = _design(f[targets], p[targets], x.shape[-1])
    basis = lowrank_basis([seen_means(s, ys, targets, BLOCKS[ds.name]) for s in xs], w, r, design, ridge_factor(design), 3)
    return w, r, basis


def dual_with_choice(x, fb, w, r, basis, f, p):
    """t07.dual_scores 的同一计算，另记录每次重估时历史试次的伪标签和来源（A3）。"""
    scores = np.empty((len(x), len(f)))
    model, log = (w, r), []
    for i in range(0, len(x), t02h.EVERY):
        if i:
            w_, r_, pred, from_fb = t02h.adapt(x[:i], fb[:i], w, r, basis, f, p, "dual", return_choice=True)
            model = (w_, r_)
            log.append((i, pred, from_fb))
        scores[i:i + t02h.EVERY] = cir_scores(x[i:i + t02h.EVERY], *model, f, p)
    return scores, log


def run_job(job):
    name, subject = job
    out = PREDICTIONS / f"{name}_S{subject + 1}.npz"
    if out.exists():
        return
    started = perf_counter()
    ds = DATA[name]
    train = next(tr for _, tr, te in ds.folds if subject in te)
    seen = np.setdiff1d(np.arange(len(ds.freqs)), ds.unseen)
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    prior_seen = fit_prior_targets(ds, train, seen)
    prior_all = fit_prior_targets(ds, train, np.arange(len(f)))
    saved = t10.saved_predictions(name, subject + 1)
    fb = fbcca_scores(x.astype(np.float64), f)
    ea = oaeca.prepare_trials(x, f, p, t10.NEIGHBORS[name])
    keys = ("on_dual", "cir_all", "on_dual_all", "oaeca_prior_all", "fuse_prior_all")
    pred = {k: np.empty(orders.shape, dtype=np.int16) for k in keys}
    pred["cir_all"][:] = cir_scores(x, *prior_all[:2], f, p).argmax(1)[orders]
    choice_pos, choice_fb, choice_lab = [], [], []
    for i, order in enumerate(orders):
        dual, log = dual_with_choice(x[order], fb[order], *prior_seen, f, p)
        np.testing.assert_array_equal(dual.argmax(1), saved["on_dual"][i], err_msg=f"{name} S{subject + 1} on_dual")
        pred["on_dual"][i] = dual.argmax(1)
        for n_hist, lab, from_fb in log:
            choice_pos.append(np.full(n_hist, n_hist))
            choice_fb.append(from_fb)
            choice_lab.append(lab == ds.y[order][:n_hist])   # 真实标签只用于这项事后统计
        dual_all = t07.dual_scores(x[order], fb[order], *prior_all, f, p)
        prior_scores = oaeca.score_stream(ea, order, baseline=dual_all)
        pred["on_dual_all"][i] = dual_all.argmax(1)
        pred["oaeca_prior_all"][i] = prior_scores.argmax(1)
        pred["fuse_prior_all"][i] = (t07.zscore(dual_all) + t07.zscore(prior_scores)).argmax(1)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".partial.npz"), orders=orders, y=ds.y[orders], unseen=ds.unseen, **pred,
             choice_hist=np.concatenate(choice_pos), choice_fb=np.concatenate(choice_fb), choice_correct=np.concatenate(choice_lab))
    out.with_suffix(".partial.npz").replace(out)
    print(f"T20-A {name} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def a1_seen_unseen():
    rows = []
    for name in DATASETS:
        for s in range(1, t10.SUBJECTS[name] + 1):
            ref = t10.saved_predictions(name, s)
            u = np.isin(ref["y"], DATA[name].unseen)
            for m in METHODS_A1:
                if m not in ref:  # Wearable 的 PILOT-OACCA 不在 T10 的保存结果中
                    continue
                c = ref[m] == ref["y"]
                rows.append(dict(dataset=name, subject=s, method=m, acc_seen=c[~u].mean(), acc_unseen=c[u].mean()))
    return rows


def a4_speed_accuracy():
    from scripts import t15_wearable_stopping as t15  # UCSD、Wearable 的动态停止结果来自 T15

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 5.0))
    for ax, name in zip(axes.flat, DATASETS):
        n_targets, levels = (40, (100, 150, 200)) if name in ("Benchmark", "BETA") else (12, (50, 100, 150))
        methods = t11.METHODS if n_targets == 40 else t15.METHODS
        stop_grid = np.linspace(0.75, 1.55, 60)
        for b in levels:  # ITR 等值线（bits/min）：给定选择时间（停止时间 + 0.5 s）下达到该 ITR 所需的准确率
            accs = np.linspace(0.05, 1, 2000)
            need = np.array([accs[np.argmin(np.abs(itr(accs, n_targets, t) - b))] for t in stop_grid])
            ok = need < 0.995
            ax.plot(stop_grid[ok] - 0.5, 100 * need[ok], color=REF, lw=0.5, ls=(0, (2, 2)))
            ax.text(stop_grid[ok][-1] - 0.5 + 0.01, 100 * need[ok][-1], f"{b} bits/min", fontsize=5.3, color=INK2, va="center")
        for m in ("fbcca", "cir", "oaeca_m", "fuse_prior"):
            stops, accs = [], []
            for ti in range(len(t11.THETA)):
                st, ac = [], []
                for s in range(1, t10.SUBJECTS[name] + 1):
                    d = np.load(data.CACHE.parent / f"results/t11/{name}/S{s}.npz" if n_targets == 40
                                else t15.prediction_path(name, s))
                    mi = methods.index(m)
                    st.append(d["stopped_at"][mi, ti].mean())
                    ac.append((d["prediction"][mi, ti] == d["y"]).mean())
                stops.append(np.mean(st)), accs.append(100 * np.mean(ac))
            label, color, ls = METHOD[m]
            ax.plot(stops, accs, color=color, ls=ls, marker="o", ms=2.5, lw=1.2, label=label)
        ax.set_xlabel("Mean stopping time (s)")
        ax.set_ylabel("All-target accuracy (%)")
        ax.set_xlim(0.28, 1.02)
        title(ax, "abcd"[DATASETS.index(name)], "Wearable (wet)" if name == "Wearable" else name)
    axes[0, 0].legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "speed_accuracy")


def summarize():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = a1_seen_unseen()
    write_csv(RESULTS / "a1_seen_unseen.csv", list(rows[0]), rows)
    lines = ["# T20 A 组", "", "## A1 已见/未见目标准确率（%，0.5 s）", "",
             "| 数据集 | 方法 | 已见 | 未见 | 已见 − 未见 |", "|---|---|---|---|---|"]
    for name in DATASETS:
        for m in METHODS_A1:
            r = [x for x in rows if x["dataset"] == name and x["method"] == m]
            if not r:
                continue
            se, un = 100 * np.mean([x["acc_seen"] for x in r]), 100 * np.mean([x["acc_unseen"] for x in r])
            lines.append(f"| {name} | {m} | {se:.2f} | {un:.2f} | {se - un:+.2f} |")
    lines += ["", "## A2 全频率先验上界（未见目标，%）", "",
              "| 数据集 | cir | cir（上界） | 差 | on_dual | 上界 | fuse_prior | 上界 | 差 |", "|---|---|---|---|---|---|---|---|---|"]
    choice = {}
    for name in DATASETS:
        acc = {}
        for s in range(1, t10.SUBJECTS[name] + 1):
            d = np.load(PREDICTIONS / f"{name}_S{s}.npz")
            ref = t10.saved_predictions(name, s)
            u = np.isin(d["y"], d["unseen"])
            for k, arr in (("cir", ref["cir"]), ("on_dual", d["on_dual"]), ("fuse_prior", ref["fuse_prior"]),
                           ("cir_all", d["cir_all"]), ("on_dual_all", d["on_dual_all"]), ("fuse_prior_all", d["fuse_prior_all"])):
                acc.setdefault(k, []).append(100 * (arr == d["y"])[u].mean())
            choice.setdefault(name, []).append((d["choice_hist"], d["choice_fb"], d["choice_correct"]))
        a = {k: np.array(v) for k, v in acc.items()}
        st_c, st_f = paired(a["cir_all"] / 100, a["cir"] / 100), paired(a["fuse_prior_all"] / 100, a["fuse_prior"] / 100)
        lines.append(f"| {name} | {a['cir'].mean():.2f} | {a['cir_all'].mean():.2f} | {st_c['mean_diff'] * 100:+.2f}（p = {st_c['p_value']:.2g}） | "
                     f"{a['on_dual'].mean():.2f} | {a['on_dual_all'].mean():.2f} | {a['fuse_prior'].mean():.2f} | {a['fuse_prior_all'].mean():.2f} | "
                     f"{st_f['mean_diff'] * 100:+.2f}（p = {st_f['p_value']:.2g}） |")
    lines += ["", "## A3 教师重估时选用 FBCCA 标签的比例与两类来源的标签准确率", "",
              "| 数据集 | 历史试次数 | 选 FBCCA 比例 (%) | 先验标签准确率 (%) | FBCCA 标签准确率 (%) |", "|---|---|---|---|---|"]
    for name, items in choice.items():
        hist = np.concatenate([h for h, _, _ in items])
        fbm = np.concatenate([f for _, f, _ in items])
        cor = np.concatenate([c for _, _, c in items])
        edges = (10, 40, 80, 160, 1000)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (hist >= lo) & (hist < hi)
            if m.any():
                lines.append(f"| {name} | {lo}–{hi - 1} | {100 * fbm[m].mean():.1f} | {100 * cor[m & ~fbm].mean():.1f} | "
                             f"{100 * cor[m & fbm].mean():.1f} |")
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    a4_speed_accuracy()
    print("\n".join(lines), flush=True)


def setup():
    for name in DATASETS:
        DATA[name] = t10.load_dataset(name, 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    setup()
    if args.mode == "summarize":
        summarize()
        return
    if args.mode == "pilot":
        for job in (("Benchmark", 0), ("Wearable", 0)):
            t = perf_counter()
            run_job(job)
            print(f"T20-A pilot {job} | {perf_counter() - t:.1f}s", flush=True)
        return
    jobs = [(n, s) for n in DATASETS for s in range(t10.SUBJECTS[n])]
    print(f"T20-A | CPU | 开始 {len(jobs)} 个任务", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs, chunksize=1):
            pass
    summarize()


if __name__ == "__main__":
    main()
