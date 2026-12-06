"""T15：Wearable 湿电极与 UCSD 上的因果动态停止（判据 WD1、WD2 见任务说明），复用 T11 的回放。

θ 的主选法：配对集已见目标试次的 ITR（12 选 1，选择时间 = 已见试次平均停止 + 0.5 s）；全类选法只作对照。
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t10_window_curve as t10
from scripts import t11_dynamic_stopping as t11
from scripts.t06_ucsd import itr
from scripts.wp1_summarize import paired, write_csv

DATASETS = ("UCSD", "Wearable")
PAIRS = dict(UCSD="Wearable", Wearable="UCSD")
METHODS = ("fbcca", "cir", "oacca", "oacca_teacher", "oaeca_m", "fuse_prior")
FIXED_PEAK = 98.98       # T10：Wearable 湿电极 OAECA-M 固定窗长最高 ITR（0.7 s）
N_TARGETS = 12
RESULTS = ROOT / "results/t15"
PREDICTIONS = t11.PREDICTIONS.parent / "t15"


def prediction_path(name, subject):
    return PREDICTIONS / name / f"S{subject}.npz"


def pilot():
    timings = []
    for name in DATASETS:
        datasets = t11.load_inputs(name)
        train = next(train for _, train, test in datasets[0].folds if 0 in test)
        priors = tuple(t10.fit_prior(ds, train) for ds in datasets)
        start, cpu = perf_counter(), process_time()
        t11.simulate(t11.prepare_subject(datasets, 0, priors), t11.WINDOWS, datasets[0].orders[:2], t11.THETA, METHODS)
        timings.append(dict(dataset=name, theta=len(t11.THETA), seeds=2, wall_s=perf_counter() - start, cpu_s=process_time() - cpu))
        print(json.dumps(timings[-1]), flush=True)


def run_subject(subject):
    datasets, priors = RUN
    ds = datasets[0]
    started = perf_counter()
    pred, stop = t11.simulate(t11.prepare_subject(datasets, subject, priors[subject]), t11.WINDOWS, ds.orders,
                              t11.THETA, METHODS)
    path = prediction_path(ds.name, subject + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, prediction=pred, stopped_at=stop, orders=ds.orders, y=ds.y[ds.orders])
    tmp.replace(path)
    print(f"T15 {ds.name} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def full(workers):
    global RUN
    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = dict(device="cpu", workers=workers, omp_num_threads=1, windows=t11.WINDOWS, theta=t11.THETA.tolist(),
                  theta_source=PAIRS, theta_rule="paired dataset, seen-target ITR (12 targets), largest on ties",
                  methods=METHODS, seeds=t10.t05.SEEDS, gaze_shift_s=0.5, electrode="wet",
                  neighbors={n: t10.NEIGHBORS[n] for n in DATASETS}, fixed_oaeca_peak_itr=FIXED_PEAK,
                  predictions=str(PREDICTIONS), unseen={}, subject_folds={})
    print(f"T15 | CPU | {workers} workers | start", flush=True)
    # Wearable 先跑：它是判据数据集，人数多
    for name in ("Wearable", "UCSD"):
        datasets = t11.load_inputs(name)
        ds = datasets[0]
        config["unseen"][name] = ds.unseen.tolist()
        config["subject_folds"][name] = [dict(fold=int(k), train=[int(s + 1) for s in tr], test=[int(s + 1) for s in te])
                                         for k, tr, te in ds.folds]
        (RESULTS / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pending = {s for s in range(t10.SUBJECTS[name]) if not prediction_path(name, s + 1).is_file()}
        priors = {}
        for _, train, test in ds.folds:
            if pending.intersection(test):
                model = tuple(t10.fit_prior(d, train) for d in datasets)
                priors.update(dict.fromkeys(pending.intersection(test), model))
        if pending:
            RUN = datasets, priors
            with mp.get_context("fork").Pool(min(workers, len(pending))) as pool:
                for _ in pool.imap_unordered(run_subject, sorted(pending), chunksize=1):
                    pass
            del RUN
    print(f"T15 | all prediction files saved | {perf_counter() - started:.1f}s", flush=True)


def subject_table(name):
    """返回 (方法, θ, 被试, 指标)：已见 ITR、全类 ITR、全类准确率、未见准确率、平均停止。"""
    unseen = np.array(json.loads((RESULTS / "config.json").read_text())["unseen"][name])
    orders = t10.presentation_orders(name)
    out = []
    for s in range(1, t10.SUBJECTS[name] + 1):
        with np.load(prediction_path(name, s)) as d:
            np.testing.assert_array_equal(d["orders"], orders)
            y = d["y"]
            np.testing.assert_array_equal(y, orders % N_TARGETS)
            pred, stop = d["prediction"], d["stopped_at"]
            assert pred.shape == (len(METHODS), len(t11.THETA), *orders.shape)
        out.append(metrics(pred, stop, y, unseen))
    return np.stack(out, 2)


def metrics(pred, stop, y, unseen):
    seen = ~np.isin(y, unseen)
    correct = pred == y
    acc_seen = (correct * seen).sum((-2, -1)) / seen.sum()
    stop_seen = (stop * seen).sum((-2, -1)) / seen.sum()
    acc_all, stop_all = correct.mean((-2, -1)), stop.mean((-2, -1))
    acc_unseen = (correct * ~seen).sum((-2, -1)) / (~seen).sum()
    return np.stack([itr(acc_seen, N_TARGETS, stop_seen + 0.5), itr(acc_all, N_TARGETS, stop_all + 0.5),
                     acc_all, acc_unseen, stop_all], -1)


def select_theta(target, source, tables, column=0):
    """θ 只由配对集决定；column 0 为已见目标 ITR（主选法），1 为全类 ITR（对照）。"""
    assert PAIRS[target] == source and source != target
    means = tables[source][..., column].mean(-1)          # (方法, θ)
    return np.array([int(np.flatnonzero(m == m.max())[-1]) for m in means])


COLUMNS = ("itr_seen", "itr", "acc_all", "acc_unseen", "stop")


def buffers(name, indices):
    """每个检查点的缓冲区 = 停止时刻不早于该检查点的试次（同 T11）。"""
    data = []
    for s in range(1, t10.SUBJECTS[name] + 1):
        with np.load(prediction_path(name, s)) as d:
            stops = d["stopped_at"][np.arange(2, len(METHODS)), indices]
        ends = np.array([stops.shape[-1] * i // 4 for i in range(1, 5)]) - 1
        data.append(np.stack([(stops >= w).cumsum(-1)[..., ends].mean(1) for w in t11.WINDOWS], 1))
    return np.mean(data, 0)


def plot(tables, chosen):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#666666", "#999999", "#5c3993", "#8f6cc4", "#006b91", "#b63553")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True)
    fig.subplots_adjust(bottom=0.28, wspace=0.18)
    for n, ax in zip(DATASETS, axes):
        for mi, (m, c) in enumerate(zip(METHODS, colors)):
            y = tables[n][mi, :, :, 1].mean(-1)
            ax.plot(t11.THETA, y, color=c, lw=1.7, label=m)
            ax.plot(t11.THETA[chosen[n][mi]], y[chosen[n][mi]], "o", ms=5, mfc="white", mec=c, mew=1.3)
        ax.set_title(n)
        ax.set_xscale("log")
        ax.grid(axis="y", color="#e4e4e4")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("ITR (bits/min)")
    fig.supxlabel("Stopping threshold θ", y=0.145)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=6, frameon=False)
    fig.text(0.5, 0.018, "Curves use test data descriptively. Circles mark thresholds selected on the paired dataset.",
             ha="center", fontsize=9)
    fig.savefig(RESULTS / "theta_curves.png", dpi=200)
    plt.close(fig)


def summarize():
    tables = {n: subject_table(n) for n in DATASETS}
    chosen = {n: select_theta(n, PAIRS[n], tables) for n in DATASETS}
    chosen_all = {n: select_theta(n, PAIRS[n], tables, 1) for n in DATASETS}
    rows, lines = [], ["# T15 动态停止（Wearable 湿电极、UCSD）", "",
                       "θ 从配对数据集选：主选法为已见目标 ITR，对照为全类 ITR。", "",
                       "| 数据集 | 方法 | θ | θ（全类选法） | 平均停止 (s) | 全类准确率 (%) | 未见准确率 (%) | ITR (bits/min) | ITR（全类选法） |",
                       "|---|---|---|---|---|---|---|---|---|"]
    for n in DATASETS:
        for mi, m in enumerate(METHODS):
            t, ta = chosen[n][mi], chosen_all[n][mi]
            v = tables[n][mi, t]
            lines.append(f"| {n} | {m} | {t11.THETA[t]:.4f} | {t11.THETA[ta]:.4f} | {v[:, 4].mean():.3f} | {100 * v[:, 2].mean():.1f} | "
                         f"{100 * v[:, 3].mean():.1f} | {v[:, 1].mean():.1f} | {tables[n][mi, ta, :, 1].mean():.1f} |")
            rows += [dict(dataset=n, method=m, theta=t11.THETA[t], subject=s + 1, stop=v[s, 4], acc_all=v[s, 2],
                          acc_unseen=v[s, 3], itr=v[s, 1]) for s in range(v.shape[0])]
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    w = tables["Wearable"]
    f, o = METHODS.index("fuse_prior"), METHODS.index("oaeca_m")
    a, b = w[f, chosen["Wearable"][f], :, 1], w[o, chosen["Wearable"][o], :, 1]
    st = paired(a, b)
    wd1 = st["mean_diff"] >= 5 and st["p_value"] < 0.05
    wd2 = a.mean() >= 1.05 * FIXED_PEAK
    lines += ["", f"- **WD1**：PILOT-OAECA − OAECA-M（动态停止）= {st['mean_diff']:+.2f} bits/min（p = {st['p_value']:.2g}，"
                  f"{st['wins']}/{st['ties']}/{st['losses']}）**{'通过' if wd1 else '不通过'}**",
              f"- **WD2**：PILOT-OAECA 动态停止 {a.mean():.2f} bits/min，门槛 {1.05 * FIXED_PEAK:.2f}（OAECA-M 固定窗最高 {FIXED_PEAK}）"
              f"**{'通过' if wd2 else '不通过'}**"]
    lines += ["", "## 缓冲区随呈现位置的变化", "", "每格为呈现至 25%/50%/75%/100% 时的累计缓冲区大小（被试、顺序取均值），θ 为所选值。", "",
              "| 数据集 | 方法 | " + " | ".join(f"{x:.1f} s" for x in t11.WINDOWS) + " |", "|---|---|" + "---:|" * len(t11.WINDOWS)]
    for n in DATASETS:
        for m, counts in zip(METHODS[2:], buffers(n, chosen[n][2:])):
            lines.append(f"| {n} | {m} | " + " | ".join(" / ".join(f"{v:.1f}" for v in r) for r in counts) + " |")
    lines += ["", "[θ–ITR 曲线](theta_curves.png) · [逐被试指标](per_subject.csv) · [汇总](summary.csv)"]
    summary = [dict(dataset=n, method=m, theta=float(th), selected=bool(ti == chosen[n][mi]), n=tables[n].shape[2],
                    **{k: float(tables[n][mi, ti, :, j].mean()) for j, k in enumerate(COLUMNS)},
                    **{f"{k}_sd": float(tables[n][mi, ti, :, j].std(ddof=1)) for j, k in enumerate(COLUMNS)})
               for n in DATASETS for mi, m in enumerate(METHODS) for ti, th in enumerate(t11.THETA)]
    write_csv(RESULTS / "summary.csv", list(summary[0]), summary)
    plot(tables, chosen)
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(dict(chosen={n: chosen[n].tolist() for n in DATASETS}, chosen_all={n: chosen_all[n].tolist() for n in DATASETS},
                   wd1=dict(st, passed=bool(wd1)), wd2=dict(mean=float(a.mean()), passed=bool(wd2))),
              open(RESULTS / "summary.json", "w"), indent=2, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pilot":
        pilot()
    elif mode == "full":
        full(int(sys.argv[2]))
    else:
        summarize()
