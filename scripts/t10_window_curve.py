"""T10 窗长曲线，复用 T05–T09 的方法与被试划分。"""

import argparse
import json
import multiprocessing as mp
import sys
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t05_stage_c as t05
from scripts import t06_ucsd as t06
from scripts import t07_prior_oaeca as t07
from scripts import t08_teacher_oacca as t08
from scripts import t09_wearable as t09
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import beta, data, oacca, oaeca, ucsd, wearable
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores

DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable")
WINDOWS = (0.3, 0.5, 0.7, 1.0)
NEW_WINDOWS = (0.3, 0.7, 1.0)
METHODS = ("fbcca", "cir", "oacca", "oaeca_m", "on_dual", "oacca_teacher", "fuse_teacher",
           "oaeca_prior", "fuse_prior")
NEIGHBORS = {**t05.NEIGHBORS, "UCSD": t06.N_NEIG, "Wearable": t09.N_NEIG}
SUBJECTS = {**t05.SUBJECTS, "UCSD": ucsd.N_SUBJECTS, "Wearable": wearable.N_SUBJECTS}
RESULTS = ROOT / "results/t10"
PREDICTIONS = data.CACHE.parent / "results/t10"
METRICS = ("acc_unseen", "acc_all", "itr")
DIAGNOSTICS = ("cca_oacca", "cca_oaeca")


class Dataset(NamedTuple):
    name: str
    x: np.ndarray
    y: np.ndarray
    freqs: np.ndarray
    phases: np.ndarray
    unseen: np.ndarray
    folds: list
    orders: np.ndarray


def presentation_orders(name):
    if name in t05.DATASETS:
        return np.stack([t05.order_for(name, seed) for seed in t05.SEEDS])
    order = t06.presentation_order if name == "UCSD" else t09.presentation_order
    return np.stack([order(seed) for seed in t05.SEEDS])


def load_dataset(name, window):
    if name in t05.DATASETS:
        if name == "Benchmark":
            x, y, f, p = data.load(window, t05.LATENCY)
        else:
            x, y = beta.load_all(window, t05.LATENCY)
            f, p = data.stimulus_table()
        folds = data.folds(name)
        unseen = data.target_split(f, "grid8")
    elif name == "UCSD":
        x, y, f, p = ucsd.load(window)
        folds = [(subject, train, [subject]) for subject, train in t06.subject_folds()]
        unseen = t06.UNSEEN
    else:
        x, y, f, p = wearable.load(window, "wet")
        folds = t09.folds()
        unseen = t09.UNSEEN
    assert x.shape[-1] == round(window * data.FS)
    assert sorted(s for _, _, test in folds for s in test) == list(range(SUBJECTS[name]))
    assert all(not set(train).intersection(test) for _, train, test in folds)
    np.testing.assert_array_equal(y, np.tile(np.arange(len(f)), len(y) // len(f)))
    return Dataset(name, x, y, f, p, unseen, folds, presentation_orders(name))


def fit_prior(ds, train):
    x, y, f, p = ds.x, ds.y, ds.freqs, ds.phases
    if ds.name == "UCSD":
        return t06.fit_prior(x, y, f, p, train)
    if ds.name == "Wearable":
        return t09.fit_prior(x, y, f, p, train)
    seen = np.setdiff1d(np.arange(len(f)), ds.unseen)
    blocks = t05.BLOCKS[ds.name]
    w, r = fit_cir(x, y, train, seen, f, p, blocks=blocks)
    design = _design(f[seen], p[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[s], y, seen, blocks) for s in train], w, r, design,
                          ridge_factor(design), rank=3)
    return w, r, basis


def predict(ds, subject, prior):
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    w, r, basis = prior
    fb = fbcca_scores(x.astype(np.float64), f)
    cir = cir_scores(x, w, r, f, p)
    ca = oacca.prepare_trials(x, f, p)
    ea = oaeca.prepare_trials(x, f, p, NEIGHBORS[ds.name])
    pred = {name: np.empty(orders.shape, dtype=np.uint8) for name in METHODS}
    pred["fbcca"], pred["cir"] = fb.argmax(1)[orders], cir.argmax(1)[orders]
    assert np.isfinite(fb).all() and np.isfinite(cir).all(), (ds.name, subject + 1)
    for i, order in enumerate(orders):
        dual = t07.dual_scores(x[order], fb[order], w, r, basis, f, p)
        taught = oacca.score_stream(ca, order, teacher=dual.argmax(1))
        prior_scores = oaeca.score_stream(ea, order, baseline=dual)
        for name, scores in (
            ("oacca", oacca.score_stream(ca, order)),
            ("oaeca_m", oaeca.score_stream(ea, order)),
            ("on_dual", dual),
            ("oacca_teacher", taught),
            ("fuse_teacher", t07.zscore(dual) + t07.zscore(taught)),
            ("oaeca_prior", prior_scores),
            ("fuse_prior", t07.zscore(dual) + t07.zscore(prior_scores)),
        ):
            assert np.isfinite(scores).all(), (ds.name, subject + 1, name, t05.SEEDS[i])
            pred[name][i] = scores.argmax(1)
    return dict(orders=orders, y=ds.y[orders], **pred,
                cca_oacca=(ca.weights @ ca.cca).argmax(1)[orders],
                cca_oaeca=(ea.weights @ ea.cca).argmax(1)[orders])


def wearable_fusion(ds, subject, prior):
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    reference = saved_predictions("Wearable", subject + 1)
    labels = ds.y[orders]
    np.testing.assert_array_equal(orders, reference["orders"])
    np.testing.assert_array_equal(labels, reference["y"])
    fb = fbcca_scores(x.astype(np.float64), f)
    ca = oacca.prepare_trials(x, f, p)
    fusion = np.empty(orders.shape, dtype=np.uint8)
    for i, order in enumerate(orders):
        dual = t07.dual_scores(x[order], fb[order], *prior, f, p)
        taught = oacca.score_stream(ca, order, teacher=dual.argmax(1))
        for key, scores in (("on_dual", dual), ("oacca_teacher", taught)):
            np.testing.assert_array_equal(scores.argmax(1), reference[key][i],
                                          err_msg=f"Wearable S{subject + 1} seed {t05.SEEDS[i]} {key}")
        scores = t07.zscore(dual) + t07.zscore(taught)
        assert np.isfinite(scores).all(), (subject + 1, t05.SEEDS[i])
        fusion[i] = scores.argmax(1)
    return dict(orders=orders, y=labels, fuse_teacher=fusion)


def saved_sources(name, subject):
    if name == "Wearable":
        return [(t09.PREDICTIONS / f"wet_S{subject}.npz", "orders", {m: m for m in t09.METHODS})]
    base = t06.PREDICTIONS / f"S{subject}.npz" if name == "UCSD" else t05.prediction_path(name, subject)
    order_key = "orders" if name == "UCSD" else "order"
    return [
        (base, order_key, dict(fbcca="fbcca", cir="cir", oacca="oacca_original", oaeca_m="oaeca_m",
                               on_dual="on_dual")),
        (t07.PREDICTIONS / f"{name}_S{subject}.npz", "orders",
         {m: m for m in ("cir", "on_dual", "oaeca_m", "oaeca_prior", "fuse_prior")}),
        (t08.PREDICTIONS / f"{name}_S{subject}.npz", "orders", {m: m for m in t08.METHODS}),
    ]


def saved_predictions(name, subject):
    reference = {}
    for path, order_key, methods in saved_sources(name, subject):
        with np.load(path) as saved:
            for output, key in {"orders": order_key, "y": "y", **methods}.items():
                values = saved[key]
                if output in reference:
                    np.testing.assert_array_equal(values, reference[output], err_msg=f"{path} {output}")
                reference[output] = values
    return reference


def check_subject(name):
    started = perf_counter()
    ds = load_dataset(name, 0.5)
    train = next(train for _, train, test in ds.folds if 0 in test)
    prior = fit_prior(ds, train)
    actual = predict(ds, 0, prior)
    reference = saved_predictions(name, 1)
    for key, expected in reference.items():
        np.testing.assert_array_equal(actual[key], expected, err_msg=f"{name} S1 {key}")
    if name == "Wearable":
        extra = wearable_fusion(ds, 0, prior)
        np.testing.assert_array_equal(actual["fuse_teacher"], extra["fuse_teacher"])
    checked = tuple(method for method in METHODS if method in reference)
    print(f"T10 {name} S1 0.5s | {len(checked)} archived methods match | {perf_counter() - started:.1f}s", flush=True)
    return checked


def prediction_path(name, window, subject):
    return PREDICTIONS / name / f"tw{window}" / f"S{subject}.npz"


def save_predictions(name, window, subject, values):
    path = prediction_path(name, window, subject)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **values)
    partial.replace(path)


def pilot_dataset(name):
    timings = []
    for window in NEW_WINDOWS:
        started = perf_counter()
        ds = load_dataset(name, window)
        setup = perf_counter() - started
        train = next(train for _, train, test in ds.folds if 0 in test)
        started = perf_counter()
        prior = fit_prior(ds, train)
        fit = perf_counter() - started
        started = perf_counter()
        pred = predict(ds, 0, prior)
        score = perf_counter() - started
        save_predictions(name, window, 1, pred)
        timing = dict(dataset=name, window=window, setup_s=setup, fit_s=fit, score_s=score)
        timings.append(timing)
        print(f"T10 pilot {name} {window:.1f}s S1 | load {setup:.2f}s | fit {fit:.2f}s | score {score:.2f}s", flush=True)
        del ds
    return timings


def pilot(workers):
    with mp.get_context("fork").Pool(len(DATASETS)) as pool:
        timings = [row for rows in pool.map(pilot_dataset, DATASETS, chunksize=1) for row in rows]
    # T05-C 的并行实测比用单人时间直接除以进程数约慢一倍。
    estimate = sum(row["setup_s"] + 10 * row["fit_s"] +
                   2.1 * ceil((SUBJECTS[row["dataset"]] - 1) / workers) * row["score_s"]
                   for row in timings)
    print(json.dumps(dict(workers=workers, remaining_estimate_s=estimate, timings=timings)), flush=True)


def run_subject(subject):
    ds, window, priors = RUN
    started = perf_counter()
    scorer = wearable_fusion if window == 0.5 else predict
    values = scorer(ds, subject, priors[subject])
    save_predictions(ds.name, window, subject + 1, values)
    print(f"T10 {ds.name} {window:.1f}s S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def run_group(ds, window, workers):
    global RUN
    pending = {s for s in range(SUBJECTS[ds.name]) if not prediction_path(ds.name, window, s + 1).is_file()}
    if not pending:
        return
    priors = {}
    for _, train, test in ds.folds:
        to_fit = pending.intersection(test)
        if to_fit:
            prior = fit_prior(ds, train)
            priors.update(dict.fromkeys(to_fit, prior))
    RUN = (ds, window, priors)
    with mp.get_context("fork").Pool(min(workers, len(pending))) as pool:
        for _ in pool.imap_unordered(run_subject, sorted(pending), chunksize=1):
            pass
    del RUN


def supplement(workers):
    started = perf_counter()
    ds = load_dataset("Wearable", 0.5)
    print(f"T10 | Wearable 0.5s fuse_teacher | CPU | {workers} workers | start", flush=True)
    run_group(ds, 0.5, workers)
    print(f"T10 | Wearable 0.5s fuse_teacher | {SUBJECTS['Wearable']} subjects | "
          f"{perf_counter() - started:.1f}s", flush=True)


def full(workers):
    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = dict(device="cpu", workers=workers, omp_num_threads=1, datasets=DATASETS, windows=WINDOWS,
                  methods=METHODS, seeds=t05.SEEDS, subject_folds={}, unseen={}, neighbor_count=NEIGHBORS,
                  delta=oaeca.DELTA, itr_overhead_s=0.5, prediction_root=str(PREDICTIONS),
                  wearable_electrode="wet", wearable_electrode_index=wearable.ELECTRODES["wet"],
                  data_delay_s=dict(Benchmark=t05.LATENCY, BETA=t05.LATENCY, UCSD=ucsd.LATENCY,
                                    Wearable=wearable.LATENCY),
                  prior_stimulus_delay_s=data.LATENCY, prior_rank=3,
                  wearable_0p5_fuse_teacher=dict(archive_reference=False, source="T08 fusion formula",
                                                verified_components=["on_dual", "oacca_teacher"]))
    print(f"T10 | CPU | {workers} workers | start", flush=True)
    for name in DATASETS:
        for window in NEW_WINDOWS:
            ds = load_dataset(name, window)
            config["subject_folds"][name] = [
                dict(fold=int(fold), train=[int(s + 1) for s in train], test=[int(s + 1) for s in test])
                for fold, train, test in ds.folds
            ]
            config["unseen"][name] = ds.unseen.tolist()
            (RESULTS / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            run_group(ds, window, workers)
            del ds
    print(f"T10 | all prediction files saved | {perf_counter() - started:.1f}s", flush=True)


def collect():
    config = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    rows, diagnostics, by_group, summary = [], {}, {}, []
    for name in DATASETS:
        n = 40 if name in t05.DATASETS else 12
        orders = presentation_orders(name)
        for window in WINDOWS:
            local = {m: [] for m in METHODS}
            cca = {m: [] for m in DIAGNOSTICS}
            for subject in range(1, SUBJECTS[name] + 1):
                if window == 0.5:
                    pred = saved_predictions(name, subject)
                    if name == "Wearable":
                        with np.load(prediction_path(name, window, subject)) as extra:
                            np.testing.assert_array_equal(extra["orders"], pred["orders"])
                            np.testing.assert_array_equal(extra["y"], pred["y"])
                            pred["fuse_teacher"] = extra["fuse_teacher"]
                else:
                    with np.load(prediction_path(name, window, subject)) as saved:
                        pred = dict(saved)
                y = pred["y"]
                np.testing.assert_array_equal(pred["orders"], orders)
                np.testing.assert_array_equal(y, orders % n)
                unseen = np.isin(y, config["unseen"][name])
                for method in METHODS:
                    correct = pred[method] == y
                    assert correct.shape == y.shape
                    unseen_acc, all_acc = float(correct[unseen].mean()), float(correct.mean())
                    row = dict(dataset=name, window=window, method=method, subject=subject,
                               acc_unseen=unseen_acc, acc_all=all_acc, itr=float(t06.itr(all_acc, n, window + 0.5)))
                    rows.append(row)
                    local[method].append((unseen_acc, all_acc, row["itr"]))
                if window != 0.5:
                    for method in DIAGNOSTICS:
                        correct = pred[method] == y
                        cca[method].append((correct[unseen].mean(), correct.mean()))
            for method, values in local.items():
                a = np.array(values)
                by_group[name, window, method] = a
                means = dict(zip(METRICS, a.mean(0)))
                sd = {f"{metric}_sd": value for metric, value in zip(METRICS, a.std(0, ddof=1))}
                summary.append(dict(dataset=name, window=window, method=method, n=len(a), **means, **sd))
            if window != 0.5:
                diagnostics[name, window] = {m: np.mean(cca[m], axis=0) for m in DIAGNOSTICS}
    write_csv(RESULTS / "per_subject.csv", tuple(rows[0]), rows)
    write_csv(RESULTS / "summary.csv", tuple(summary[0]), summary)
    return by_group, diagnostics


def gate(groups, diagnostics):
    title = dict(Benchmark="Benchmark", BETA="BETA", UCSD="UCSD", Wearable="Wearable 湿电极")
    lines = [
        "# T10 窗长曲线",
        "",
        "各被试的准确率先在 10 种呈现顺序上平均。ITR 由被试内全类准确率计算，"
        "视线转移时间为 0.5 s。0.5 s 的预测沿用 T05–T09 归档，Wearable 湿电极的 fuse_teacher 按用户确认补算。",
        "四个数据集各重跑 S1，具有历史参照的方法均逐试次一致。",
        "这项融合没有历史参照。102 名被试 × 10 种呈现顺序的 on_dual 和 oacca_teacher 预测均与 T09 逐试次一致。"
        "融合沿用 T08 的 z(on_dual) + z(oacca_teacher)，每个试次在类别维度标准化。",
        "",
        "## L1 · 未见目标准确率",
        "",
        "以下六项各自按差值 ≥ 3 个百分点且配对双侧 Wilcoxon p < 0.05 判读。未做多重比较校正。",
        "",
        "| 数据集 | 窗长 (s) | fuse_prior (%) | OAECA-M (%) | 差值 (百分点) | p | 胜/平/负 | 判读 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in DATASETS:
        if name == "UCSD":
            lines += [
                "", "## UCSD 与 Wearable 的同口径比较", "",
                "| 数据集 | 窗长 (s) | fuse_prior (%) | OAECA-M (%) | 差值 (百分点) | p | 胜/平/负 | 判读 |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        for window in NEW_WINDOWS:
            a, b = (groups[name, window, method][:, 0] for method in ("fuse_prior", "oaeca_m"))
            stats = paired(a, b)
            verdict = "仅描述"
            if name in t05.DATASETS:
                verdict = "通过" if stats["mean_diff"] >= 0.03 and stats["p_value"] < 0.05 else "不通过"
            lines.append(
                f"| {title[name]} | {window:.1f} | {100*a.mean():.2f} | {100*b.mean():.2f} | "
                f"{100*stats['mean_diff']:+.2f} | {stats['p_value']:.4g} | "
                f"{stats['wins']}/{stats['ties']}/{stats['losses']} | {verdict} |"
            )
    lines += [
        "", "## 预先写定的描述性预测", "",
        "CCA 伪标签取自对应在线宿主的 CCA 分量。历史归档没有保留 0.5 s 的 CCA 伪标签。",
        "老师增益按未见目标准确率计算，依次是 oacca_teacher − oacca 与 oaeca_prior − oaeca_m。",
        "",
        "| 数据集 | 窗长 (s) | OACCA 的 CCA 全类 / 未见 (%) | OAECA-M 的 CCA 全类 / 未见 (%) |"
        " OACCA 老师增益 (百分点) | OAECA 老师增益 (百分点) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    cca_rising, gain_falling = 0, 0
    for name in DATASETS:
        gains = []
        for window in WINDOWS:
            cca = ["—", "—"]
            if window != 0.5:
                cca = [f"{100*a[1]:.2f} / {100*a[0]:.2f}" for a in diagnostics[name, window].values()]
            oacca_gain = (groups[name, window, "oacca_teacher"] - groups[name, window, "oacca"])[:, 0].mean()
            oaeca_gain = (groups[name, window, "oaeca_prior"] - groups[name, window, "oaeca_m"])[:, 0].mean()
            gains.append((oacca_gain, oaeca_gain))
            lines.append(f"| {title[name]} | {window:.1f} | {cca[0]} | {cca[1]} | "
                         f"{100*oacca_gain:+.2f} | {100*oaeca_gain:+.2f} |")
        cca_rising += sum(all(np.diff([diagnostics[name, tw][m][0] for tw in NEW_WINDOWS]) > 0)
                          for m in DIAGNOSTICS)
        gain_falling += int(np.all(np.diff(gains, axis=0) < 0, axis=0).sum())
    lines += [
        "",
        f"四个数据集 × 两种宿主共 8 种组合。未见目标的 CCA 伪标签准确率在三个新窗长中逐档升高的有 "
        f"{cca_rising} 种，老师增益在四个窗长中逐档缩小的有 {gain_falling} 种。",
        "", "## 各方法的最高 ITR", "", "表中为四个实测窗长里的最高值，单位 bits/min。",
        "",
        "| 方法 | Benchmark | BETA | UCSD | Wearable 湿电极 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        peaks = []
        for name in DATASETS:
            values = [(window, groups[name, window, method][:, 2].mean()) for window in WINDOWS]
            maximum = max(value for _, value in values)
            windows = " / ".join(f"{window:.1f}" for window, value in values if value == maximum)
            peaks.append(f"{maximum:.2f}（{windows} s）")
        lines.append(f"| {method} | " + " | ".join(peaks) + " |")
    lines += ["", "[准确率与 ITR 曲线](curves.png) · [逐被试表](per_subject.csv) · [汇总表](summary.csv)"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(groups):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Unseen target accuracy (%)", "All-target accuracy (%)", "ITR (bits/min)")
    colors = ("#6d6d6d", "#5c3993", "#006b91", "#996100", "#12834e", "#008eb7", "#15437a", "#ad5200", "#b63553")
    styles = (":", ":", "--", "--", "-.", "-.", "-", "-.", "-")
    markers = ("o", "s", "^", "v", "D", "P", "^", "X", "o")
    fig, axes = plt.subplots(3, 4, figsize=(15, 8), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.18, top=0.94, wspace=0.12, hspace=0.19)
    for column, name in enumerate(DATASETS):
        axes[0, column].set_title(name if name != "Wearable" else "Wearable (wet)")
        for row, label in enumerate(labels):
            ax = axes[row, column]
            for method, color, style, marker in zip(METHODS, colors, styles, markers):
                values = [groups[name, tw, method][:, row].mean() for tw in WINDOWS]
                ax.plot(WINDOWS, np.array(values) * (100 if row < 2 else 1), color=color,
                        ls=style, marker=marker, lw=1.5, ms=4, label=method)
            ax.set_xticks(WINDOWS, [f"{window:.1f}" for window in WINDOWS])
            if row < 2:
                ax.set_ylim(0, 100)
                ax.set_yticks((0, 25, 50, 75, 100))
            if column == 0:
                ax.set_ylabel(label)
            ax.grid(axis="y", color="#e4e4e4")
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("Window length (s)", y=0.105)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.025),
               ncol=5, frameon=False, fontsize=10)
    fig.savefig(RESULTS / "curves.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("supplement", "pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "supplement":
        supplement(args.workers)
    elif args.mode == "pilot":
        pilot(args.workers)
    elif args.mode == "full":
        full(args.workers)
    else:
        groups, diagnostics = collect()
        gate(groups, diagnostics)
        plot(groups)


if __name__ == "__main__":
    main()
