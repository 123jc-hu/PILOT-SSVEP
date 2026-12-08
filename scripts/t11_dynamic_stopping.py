"""T11 动态停止，按检查点回放各阈值的因果在线历史。"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t06_ucsd as t06
from scripts import t10_window_curve as t10
from scripts.t02f_online_tta import EVERY
from scripts.t07_prior_oaeca import zscore
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data, oaeca, online_checkpoint as stream

WINDOWS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
THETA = np.geomspace(1e-3, 0.3, 8)
METHODS = ("fbcca", "cir", "oaeca_m", "fuse_prior")
FUSION_HOST = {"fuse_teacher": "oacca_teacher", "fuse_prior": "oaeca_prior", "fuse_otdca": "otdca_teacher"}
PAIRS = dict(Benchmark="BETA", BETA="Benchmark")
DATASETS = tuple(PAIRS)
FIXED_PEAK = dict(Benchmark=179.70, BETA=138.74)
RESULTS = ROOT / "results/t11"
PREDICTIONS = t10.PREDICTIONS.parent / "t11"
METRICS = ("acc_unseen", "acc_all", "mean_stop", "itr")
GATE_HEADER = (
    "# T11 动态停止",
    "",
    "## 运行前协议偏离（用户确认）",
    "",
    "- 数据集缩减为 Benchmark 和 BETA，二者互为 θ 配对数据集。",
    "- 方法缩减为 fuse_prior、OAECA-M、FBCCA 和 cir。前两者因果在线回放，后两者从各检查点的固定得分向量取预测。",
    "- θ 网格由 30 个缩减为 8 个对数间隔值，端点为 0.001 和 0.3。配对集并列时取最大 θ。",
    "- 保留八个窗长检查点、种子 0–9 的十种呈现顺序和原定 D1、D2 判据。",
    "",
)


def replay_checkpoint(checkpoint, order, observable_until, methods, seed=0):
    """只推进已经到达当前检查点的试次，刷新时钟仍按原始呈现位置。"""
    available = observable_until >= checkpoint.window
    indices = order[available]
    models = {base: stream.OnlineCheckpoint(checkpoint, base, seed)
              for base in dict.fromkeys(FUSION_HOST.get(m, m) for m in methods)
              if base not in ("fbcca", "cir")}
    dual = next((model.dual for model in models.values() if model.dual is not None), None)
    for model in models.values():
        if model.dual is not None:
            model.dual = dual

    scores = {m: np.empty((len(indices), len(checkpoint.freqs))) for m in methods}
    for static in ("fbcca", "cir"):
        if static in scores:
            scores[static] = getattr(checkpoint, static)[indices]
    if models:
        row = 0
        for step, index in enumerate(order):
            if step and step % EVERY == 0:
                for model in models.values():
                    model.refresh()
            if available[step]:
                current = {}
                for base, model in models.items():
                    current[base], update = model.score(index)
                    model.add(index, observable_until[step], update)
                for method in methods:
                    if method in FUSION_HOST:
                        host = current[FUSION_HOST[method]]
                        scores[method][row] = (zscore(dual.score(index)[None]) + zscore(host[None]))[0]
                    elif method in current:
                        scores[method][row] = current[method]
                row += 1

    buffers = {}
    outputs = {}
    for method, s in scores.items():
        assert np.isfinite(s).all(), (checkpoint.window, method)
        base = FUSION_HOST.get(method, method)
        buffers[method] = models[base].history if base in models else indices
        np.testing.assert_array_equal(buffers[method], indices)
        outputs[method] = s.argmax(-1), oaeca.reliability(s)
    return outputs, buffers


def simulate(checkpoints, windows, orders, theta, methods):
    # 更早检查点的停止决策决定后续窗口的数据可得性，可依赖顺序复放。
    windows = np.asarray(windows)
    shape = (len(methods), len(theta), *orders.shape)
    prediction = np.full(shape, 255, dtype=np.uint8)
    stop = np.full(shape, -1, dtype=np.int8)
    consumed = []
    for wi, checkpoint in enumerate(checkpoints):
        assert checkpoint.window == windows[wi]
        available = stop < 0
        consumed.append(available)
        for seed, order in enumerate(orders):
            groups = {}
            for mi in range(len(methods)):
                for ti in range(len(theta)):
                    mask = available[mi, ti, seed]
                    if mask.any():
                        groups.setdefault(mask.tobytes(), []).append((mi, ti))
            for group in groups.values():
                first_m, first_t = group[0]
                path = stop[first_m, first_t, seed]
                until = np.where(path < 0, windows[wi], windows[np.maximum(path, 0)])
                reached = np.flatnonzero(available[first_m, first_t, seed])
                requested = tuple(dict.fromkeys(methods[mi] for mi, _ in group))
                # 同一完整可得性掩码的路径具有同一因果历史，可复用这次打分。
                results, _ = replay_checkpoint(checkpoint, order, until, requested, seed)
                for mi, ti in group:
                    labels, reliability = results[methods[mi]]
                    accept = (reliability >= theta[ti]) | (wi == len(windows) - 1)
                    indices = reached[accept]
                    stop[mi, ti, seed, indices] = wi
                    prediction[mi, ti, seed, indices] = labels[accept]
    assert len(consumed) == len(windows)
    assert np.all(stop >= 0) and np.all(prediction < 255)
    for wi, used in enumerate(consumed):
        np.testing.assert_array_equal(used, stop >= wi)
    return prediction, windows[stop]


def select_theta(target, source, subject_itr):
    assert source == PAIRS[target], (target, source)
    means = subject_itr.mean(axis=0)
    tied = np.flatnonzero(means == means.max())
    return int(tied[-1]), tied


def subject_metrics(prediction, stopped_at, labels, unseen, n_targets):
    correct = prediction == labels
    unseen_acc = correct[..., np.isin(labels, unseen)].mean(axis=-1)
    acc = correct.mean(axis=(-2, -1))
    mean_stop = stopped_at.mean(axis=(-2, -1))
    return np.stack((unseen_acc, acc, mean_stop, t06.itr(acc, n_targets, mean_stop + 0.5)), axis=-1)


def load_inputs(name):
    if name == "Benchmark":
        data.prepare(WINDOWS)
    datasets = tuple(t10.load_dataset(name, window) for window in WINDOWS)
    first = datasets[0]
    for dataset in datasets[1:]:
        assert dataset.folds == first.folds
        for field in ("orders", "y", "freqs", "phases", "unseen"):
            np.testing.assert_array_equal(getattr(dataset, field), getattr(first, field))
    return datasets


def prepare_subject(datasets, subject, priors):
    for window, ds, prior in zip(WINDOWS, datasets, priors):
        yield stream.prepare(window, ds.x[subject], ds.freqs, ds.phases, prior, t10.NEIGHBORS[ds.name])


def pilot_dataset(name):
    started = perf_counter()
    datasets = load_inputs(name)
    setup = perf_counter() - started
    train = next(train for _, train, test in datasets[0].folds if 0 in test)
    started = perf_counter()
    priors = tuple(t10.fit_prior(ds, train) for ds in datasets)
    fit = perf_counter() - started
    theta = THETA[[0, len(THETA) // 2, -1]]
    elapsed, cpu = perf_counter(), process_time()
    simulate(prepare_subject(datasets, 0, priors), WINDOWS, datasets[0].orders[:1], theta, METHODS)
    timing = dict(dataset=name, subject=1, seed=0, theta=theta.tolist(), setup_s=setup, fit_s=fit,
                  score_s=perf_counter() - elapsed, cpu_s=process_time() - cpu)
    print(json.dumps(timing), flush=True)
    return timing


def pilot():
    print("T11 pilot | S1 per dataset | seed 0 | 3 grid points | start", flush=True)
    with mp.get_context("fork").Pool(len(DATASETS)) as pool:
        timings = list(pool.imap_unordered(pilot_dataset, DATASETS, chunksize=1))
    print(json.dumps(dict(pilot=sorted(timings, key=lambda row: row["dataset"]))), flush=True)


def prediction_path(name, subject):
    return PREDICTIONS / name / f"S{subject}.npz"


def run_subject(subject):
    datasets, by_subject = RUN
    ds = datasets[0]
    started = perf_counter()
    checkpoints = prepare_subject(datasets, subject, by_subject[subject])
    predictions, stops = simulate(checkpoints, WINDOWS, ds.orders, THETA, METHODS)
    path = prediction_path(ds.name, subject + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, prediction=predictions, stopped_at=stops, orders=ds.orders, y=ds.y[ds.orders])
    tmp.replace(path)
    print(f"T11 {ds.name} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def full(workers):
    global RUN
    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = dict(device="cpu", workers=workers, omp_num_threads=1, windows=WINDOWS,
                  theta=THETA.tolist(), theta_source=PAIRS, theta_tie_rule="largest",
                  methods=METHODS, seeds=t10.t05.SEEDS, gaze_shift_s=0.5, on_dual_every=EVERY,
                  on_dual_clock="global presentations", on_dual_restart="checkpoint prior",
                  oaeca_delta=oaeca.DELTA, oaeca_neighbors={name: t10.NEIGHBORS[name] for name in DATASETS},
                  prior_rank=3, predictions=str(PREDICTIONS), fixed_oaeca_peak_itr=FIXED_PEAK,
                  protocol_deviation=list(GATE_HEADER[4:-1]), subject_folds={}, unseen={})
    print(f"T11 | CPU | {workers} workers | start", flush=True)
    for name in DATASETS:
        datasets = load_inputs(name)
        ds = datasets[0]
        config["unseen"][name] = ds.unseen.tolist()
        config["subject_folds"][name] = [
            dict(fold=int(fold), train=[int(s + 1) for s in train], test=[int(s + 1) for s in test])
            for fold, train, test in ds.folds
        ]
        config_path = RESULTS / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pending = {s for s in range(t10.SUBJECTS[name]) if not prediction_path(name, s + 1).is_file()}
        priors = {}
        for _, train, test in ds.folds:
            selected = pending.intersection(test)
            if selected:
                model = tuple(t10.fit_prior(dataset, train) for dataset in datasets)
                priors.update(dict.fromkeys(selected, model))
        if pending:
            RUN = datasets, priors
            with mp.get_context("fork").Pool(min(workers, len(pending))) as pool:
                for _ in pool.imap_unordered(run_subject, sorted(pending), chunksize=1):
                    pass
            del RUN
        del datasets, ds
    print(f"T11 | all prediction files saved | {perf_counter() - started:.1f}s", flush=True)


def collect(config):
    metrics = {}
    for name in DATASETS:
        orders = t10.presentation_orders(name)
        n_targets = 40
        trials = orders % n_targets
        subjects = []
        for subject in range(1, t10.SUBJECTS[name] + 1):
            with np.load(prediction_path(name, subject)) as raw:
                np.testing.assert_array_equal(raw["orders"], orders)
                np.testing.assert_array_equal(raw["y"], trials)
                pred, stop = raw["prediction"], raw["stopped_at"]
                assert pred.shape == stop.shape == (len(METHODS), len(THETA), *orders.shape)
                assert np.isin(stop, WINDOWS).all() and np.all(pred < n_targets)
                subjects.append(subject_metrics(pred, stop, trials, config["unseen"][name], n_targets))
        metrics[name] = np.stack(subjects)
    return metrics


def summarize_tables(metrics, selected):
    per_subject, summary = [], []
    for name, values in metrics.items():
        source = PAIRS[name]
        for mi, method in enumerate(METHODS):
            chosen, _ = selected[name, method]
            for ti, theta in enumerate(THETA):
                a = values[:, mi, ti]
                condition = dict(dataset=name, method=method, theta=float(theta), selected=ti == chosen,
                                 selection_source=source)
                for subject, row in enumerate(a, 1):
                    per_subject.append(dict(**condition, subject=subject, **dict(zip(METRICS, row))))
                means = dict(zip(METRICS, a.mean(axis=0)))
                sd = {f"{m}_sd": v for m, v in zip(METRICS, a.std(axis=0, ddof=1))}
                summary.append(dict(**condition, n=len(a), **means, **sd))
    write_csv(RESULTS / "per_subject.csv", tuple(per_subject[0]), per_subject)
    write_csv(RESULTS / "summary.csv", tuple(summary[0]), summary)


def selected_buffers(name, selected):
    methods = METHODS[2:]
    indices = [selected[name, method][0] for method in methods]
    data = []
    for subject in range(1, t10.SUBJECTS[name] + 1):
        with np.load(prediction_path(name, subject)) as raw:
            stops = raw["stopped_at"][np.arange(2, len(METHODS)), indices]
        ends = [stops.shape[-1] * i // 4 for i in range(1, 5)]
        counts = [(stops >= w).cumsum(axis=-1)[..., np.array(ends) - 1].mean(axis=1) for w in WINDOWS]
        data.append(np.stack(counts, axis=1))
    return np.mean(data, axis=0)


def write_gate(metrics, chosen):
    lines = [
        *GATE_HEADER,
        "各检查点分别预处理并用训练折拟合先验。每个试次根据当前窗得分决定是否停止，"
        "到 1.0 s 强制输出。ITR 由被试内的全类准确率和平均用时（含 0.5 s 视线转移）计算，再在被试间平均。",
        "",
        "## 实现说明",
        "",
        "on_dual 按全局呈现位置计时，每 10 个试次后所有检查点刷新。每个检查点用本缓冲区的全部可得历史"
        "从该窗先验重拟合。空缓冲区保留先验，历史未变时复用同一确定性重拟合结果。"
        "OAECA 按各自检查点逐个更新已到达的试次。",
        "离线按检查点顺序回放，同窗、同顺序、可得性掩码相同的路径复用计算。"
        "逐试次参考实现验证了回放的等价性，且每个缓冲区只接收停止时刻不早于该检查点的试次。",
        "",
        "## D1 · 对比动态停止的 OAECA-M",
        "",
        "两列方法各用配对数据集选得的 θ。两库均须达到 +10 bits/min 且配对双侧 Wilcoxon p < 0.05。",
        "",
        "| 数据集 | fuse_prior ITR | OAECA-M ITR | 差值 | p | 胜/平/负 | 条件 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    def selected_values(name, method):
        ti, _ = chosen[name, method]
        return metrics[name][:, METHODS.index(method), ti]

    d1, d2 = [], []
    for name in FIXED_PEAK:
        a = selected_values(name, "fuse_prior")[:, -1]
        b = selected_values(name, "oaeca_m")[:, -1]
        stats = paired(a, b)
        ok = stats["mean_diff"] >= 10 and stats["p_value"] < 0.05
        d1.append(ok)
        lines.append(f"| {name} | {a.mean():.2f} | {b.mean():.2f} | {stats['mean_diff']:+.2f} | "
                     f"{stats['p_value']:.4g} | {stats['wins']}/{stats['ties']}/{stats['losses']} | "
                     f"{'满足' if ok else '未满足'} |")
    lines += [
        "", f"**D1 {'通过' if all(d1) else '不通过'}。**",
        "", "## D2 · 对比固定窗长的 OAECA-M", "",
        "| 数据集 | fuse_prior 动态 ITR | OAECA-M 固定窗最高 ITR | 相对差值 | 条件 |",
        "|---|---:|---:|---:|---|",
    ]
    for name, fixed in FIXED_PEAK.items():
        actual = selected_values(name, "fuse_prior")[:, -1].mean()
        change = (actual - fixed) / fixed
        ok = actual >= 1.05 * fixed
        d2.append(ok)
        lines.append(f"| {name} | {actual:.2f} | {fixed:.2f} | {100 * change:+.2f}% | "
                     f"{'满足' if ok else '未满足'} |")
    lines += ["", f"**D2 {'通过' if all(d2) else '不通过'}。** 阈值为两库均至少 +5%。", ""]
    if not all(d1):
        lines.append("按预设决策，论文按短窗可用性定位，固定窗长的 ITR 结果表述为不损失上限。")
    elif not all(d2):
        lines.append("按预设决策，动态停止下的优势限定在同样使用动态停止的 OAECA-M 对照。")
    else:
        lines.append("按预设决策，论文以更高的实际通信速率定位。")

    lines += [
        "", "## 配对选阈值与测试表现", "",
        "按配对数据集的被试平均 ITR 最大化选择 θ。并列最高时统一取最大 θ。"
        "下表列出是否并列及其范围。另图中的全网格曲线使用本数据集结果，仅作描述。",
        "",
        "| 测试集 | 方法 | 配对集 | θ | 并列范围（个数） | 停止时刻 (s) | 未见 (%) | 全类 (%) | ITR (bits/min) |",
        "|---|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for name in DATASETS:
        for method in METHODS:
            ti, ties = chosen[name, method]
            tie_range = f"是，{THETA[ties[0]]:.6g}–{THETA[ties[-1]]:.6g}（{len(ties)}）" if len(ties) > 1 else "否"
            unseen, acc, stop, itr = selected_values(name, method).mean(axis=0)
            lines.append(f"| {name} | {method} | {PAIRS[name]} | {THETA[ti]:.6g} | {tie_range} | "
                         f"{stop:.3f} | {100*unseen:.2f} | {100*acc:.2f} | {itr:.2f} |")
    lines += [
        "", "## 缓冲区随呈现位置的变化", "",
        "每格依次为呈现至 25%、50%、75%、100% 时的累计缓冲区大小，对被试和顺序取均值。"
        "各方法使用配对数据集选得的 θ。",
        "",
        "| 数据集 | 方法 | " + " | ".join(f"{w:.1f} s" for w in WINDOWS) + " |",
        "|---|---|" + "---:|" * len(WINDOWS),
    ]
    for name in DATASETS:
        for method, counts in zip(METHODS[2:], selected_buffers(name, chosen)):
            values = [" / ".join(f"{v:.1f}" for v in row) for row in counts]
            lines.append(f"| {name} | {method} | " + " | ".join(values) + " |")
    lines += ["", "[θ–ITR 曲线](theta_curves.png) · [逐被试指标](per_subject.csv) · [汇总](summary.csv)"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(metrics, selected):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#666666", "#5c3993", "#006b91", "#b63553")
    styles = (":", "-.", "--", "-")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.28, wspace=0.12)
    for name, ax in zip(DATASETS, axes):
        for mi, (method, color, style) in enumerate(zip(METHODS, colors, styles)):
            itr = metrics[name][:, mi, :, -1].mean(axis=0)
            ti, _ = selected[name, method]
            ax.plot(THETA, itr, color=color, ls=style, lw=1.7, label=method)
            ax.plot(THETA[ti], itr[ti], marker="o", ms=5, mfc="white", mec=color, mew=1.3)
        ax.set_title(name)
        ax.set_xscale("log")
        ax.grid(axis="y", color="#e4e4e4")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("ITR (bits/min)")
    fig.supxlabel("Stopping threshold θ", y=0.145)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=4, frameon=False)
    fig.text(0.5, 0.018, "Curves use test data descriptively. Circles mark thresholds selected on paired datasets.",
             ha="center", fontsize=9)
    fig.savefig(RESULTS / "theta_curves.png", dpi=200)
    plt.close(fig)


def summarize():
    path = RESULTS / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    metrics = collect(config)
    selected = {
        (name, method): select_theta(name, source, metrics[source][:, mi, :, -1])
        for name, source in PAIRS.items()
        for mi, method in enumerate(METHODS)
    }
    config["selection"] = {
        name: {
            method: dict(theta=float(THETA[ti]), tied_theta=THETA[ties].tolist())
            for (target, method), (ti, ties) in selected.items() if target == name
        }
        for name in DATASETS
    }
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summarize_tables(metrics, selected)
    write_gate(metrics, selected)
    plot(metrics, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "pilot":
        pilot()
    elif args.mode == "full":
        full(args.workers)
    else:
        summarize()


if __name__ == "__main__":
    main()
