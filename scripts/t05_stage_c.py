"""T05 阶段 C：两库内部、grid8、因果在线的十顺序对照。"""

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.t02f_online_tta import presentation_order as benchmark_order
from scripts.t04_cross_dataset import presentation_order as beta_order
from scripts.t05_baselines import BLOCKS, DATASETS, SEEDS, SUBJECTS, itr
from scripts.t05_stage_b import NEIGHBORS
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import beta, classical, data, oacca, oaeca
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t05/C"
PREDICTIONS = data.CACHE.parent / "results/t05/C"
WINDOW = 0.5
LATENCY = 0.14
METHODS = ("cca", "msi", "mec", "fbcca", "ttcca", "cir", "on_wr", "on_dual",
           "oacca_original", "oacca_simplified", "oaeca_m")
NAMES = dict(cca="CCA", msi="MSI", mec="MEC", fbcca="FBCCA", ttcca="tt-CCA（朴素扩展）",
             cir="cir", on_wr="on_wr", on_dual="on_dual", oacca_original="OACCA（原作者）",
             oacca_simplified="OACCA（简化，描述）", oaeca_m="OAECA-M")
METRICS = ("acc40_unseen", "acc40_seen", "acc40_all", "itr")
GATES = {"M1": ("oacca_original", 0.05), "M2": ("oaeca_m", 0.02)}
T02H_SCRIPT = ROOT / "scripts/t02h_reliable_pseudolabel.py"


class Dataset(NamedTuple):
    name: str
    bands: np.ndarray
    broadband: np.ndarray
    labels: np.ndarray
    freqs: np.ndarray
    phases: np.ndarray
    seen: np.ndarray
    unseen: np.ndarray
    folds: list
    fold_by_subject: dict
    models: dict


def order_for(name, seed):
    return (benchmark_order if name == "Benchmark" else beta_order)(seed)


def load_dataset(name):
    n_blocks = BLOCKS[name]
    labels = np.tile(np.arange(40), n_blocks)
    freqs, phases = data.stimulus_table()
    shape = (SUBJECTS[name], len(labels), len(data.CH), round(WINDOW * data.FS))
    wide = np.empty(shape)
    if name == "Benchmark":
        bands, y, _, _ = data.load(WINDOW, LATENCY)
        np.testing.assert_array_equal(y, labels)
        for s in range(SUBJECTS[name]):
            raw = loadmat(data.RAW / "benchmark/mat" / f"S{s + 1}.mat")["data"]
            raw = raw.transpose(3, 2, 0, 1).reshape(len(labels), 64, -1)[:, data.CH]
            wide[s] = data.preprocess_broadband(raw, WINDOW, LATENCY)
    else:
        bands = np.empty((*shape[:2], len(data.BANK), *shape[2:]), dtype=np.float32)
        for s in range(SUBJECTS[name]):
            raw, y = beta.subject_trials(s + 1)
            indexes = np.arange(n_blocks).repeat(40) * 40 + y
            wide[s, indexes] = data.preprocess_broadband(raw, WINDOW, LATENCY)
            bands[s] = data.filterbank(wide[s])
    unseen = data.target_split(freqs, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    folds = data.folds(name)
    fold_by_subject = {s + 1: fold for fold, _, test in folds for s in test}
    assert sorted(s + 1 for _, _, test in folds for s in test) == list(range(1, SUBJECTS[name] + 1))
    return Dataset(name, bands, wide, labels, freqs, phases, seen, unseen, folds, fold_by_subject, {})


def fit_fold(dataset, fold):
    if fold not in dataset.models:
        _, train, test = next(entry for entry in dataset.folds if entry[0] == fold)
        assert not set(train).intersection(test)
        x, y, f, p = dataset.bands, dataset.labels, dataset.freqs, dataset.phases
        seen = dataset.seen
        blocks = BLOCKS[dataset.name]
        w, r = fit_cir(x, y, train, seen, f, p, blocks=blocks)
        design = _design(f[seen], p[seen], x.shape[-1])
        basis = lowrank_basis([seen_means(x[s], y, seen, blocks) for s in train], w, r, design,
                             ridge_factor(design), rank=3)
        keep = np.flatnonzero(np.isin(y, seen))
        np.testing.assert_array_equal(y[keep], np.tile(seen, blocks))
        template_trials = dataset.broadband[np.ix_(train, keep)]
        transferred = template_trials.reshape(len(train), blocks, len(seen), *template_trials.shape[-2:]).mean((0, 1))
        dataset.models[fold] = (w, r, basis, transferred)
    return dataset.models[fold]


def verify_seed_zero(dataset, subject, order, predictions):
    fold = dataset.fold_by_subject[subject]
    with np.load(t02h.PREDS / f"{dataset.name}_fold{fold}.npz") as ref:
        np.testing.assert_array_equal(ref["order"], order)
        row, = np.flatnonzero(ref["subjects"] == subject)
        for method in ("on_wr", "on_dual"):
            np.testing.assert_array_equal(predictions[method], ref[method][row],
                                          err_msg=f"{dataset.name} S{subject} {method} seed=0")


def run_predictions(dataset, subject, seeds=SEEDS):
    x = dataset.bands[subject - 1]
    wide = dataset.broadband[subject - 1]
    f, p = dataset.freqs, dataset.phases
    w, r, basis, transferred = fit_fold(dataset, dataset.fold_by_subject[subject])
    fb = fbcca_scores(x.astype(np.float64), f)
    static = {
        "cca": classical.cca_scores(wide, f),
        "msi": classical.msi_scores(wide, f),
        "mec": classical.mec_scores(wide, f),
        "fbcca": fb,
        "ttcca": classical.ttcca_scores(wide, f, dataset.seen, transferred),
        "cir": cir_scores(x, w, r, f, p),
    }
    for name, scores in static.items():
        assert np.isfinite(scores).all(), (dataset.name, subject, name)
    orders = np.stack([order_for(dataset.name, seed) for seed in seeds])
    predictions = {name: scores.argmax(axis=-1)[orders] for name, scores in static.items()}
    online_methods = METHODS[len(static):]
    predictions.update({method: np.empty(orders.shape, dtype=np.uint8) for method in online_methods})
    original = oacca.prepare_trials(x, f, p)
    simple = oacca.prepare_trials(x, f, p, sample_offset=1)
    extended = oaeca.prepare_trials(x, f, p, NEIGHBORS[dataset.name])
    for i, (seed, order) in enumerate(zip(seeds, orders)):
        ours = t02h.online(x[order], fb[order], w, r, basis, f, p)
        if seed == 0:
            verify_seed_zero(dataset, subject, order, ours)
        for method in ("on_wr", "on_dual"):
            predictions[method][i] = ours[method]
        for method, scores in (
            ("oacca_original", oacca.score_stream(original, order)),
            ("oacca_simplified", oacca.score_stream(simple, order, simplified=True)),
            ("oaeca_m", oaeca.score_stream(extended, order)),
        ):
            assert np.isfinite(scores).all(), (dataset.name, subject, method, seed)
            predictions[method][i] = scores.argmax(axis=-1)
    return predictions


def prediction_path(name, subject):
    return PREDICTIONS / name / f"S{subject}.npz"


def run_subject(dataset, subject):
    path = prediction_path(dataset.name, subject)
    if path.is_file():
        with np.load(path) as ref:
            return subject, float(ref["elapsed_seconds"])
    started = perf_counter()
    predictions = run_predictions(dataset, subject)
    elapsed = perf_counter() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    order = np.stack([order_for(dataset.name, seed) for seed in SEEDS])
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, order=order, seeds=SEEDS, y=dataset.labels[order], subject=subject,
                 unseen=dataset.unseen, fold=dataset.fold_by_subject[subject],
                 elapsed_seconds=elapsed, **{key: value.astype(np.uint8) for key, value in predictions.items()})
    tmp.replace(path)
    return subject, elapsed


def set_worker_dataset(dataset):
    global WORKER_DATASET
    WORKER_DATASET = dataset


def run_worker(subject):
    return run_subject(WORKER_DATASET, subject)


def collect():
    per_subject, segments = [], []
    for name in DATASETS:
        n = BLOCKS[name] * 40
        orders = np.stack([order_for(name, seed) for seed in SEEDS])
        freqs, _ = data.stimulus_table()
        unseen = data.target_split(freqs, "grid8")
        labels = orders % 40
        is_unseen = np.isin(labels, unseen)
        spans = ((0, 40), (40, 80), (80, n))
        for fold, _, test in data.folds(name):
            for s in test:
                subject = s + 1
                path = prediction_path(name, subject)
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["order"], orders)
                    np.testing.assert_array_equal(saved["y"], labels)
                    np.testing.assert_array_equal(saved["seeds"], SEEDS)
                    np.testing.assert_array_equal(saved["unseen"], unseen)
                    assert saved["subject"] == subject and saved["fold"] == fold, path
                    for method in METHODS:
                        preds = saved[method]
                        assert preds.shape == labels.shape and np.all(preds < 40), (path, method)
                        ok = preds == labels
                        whole = ok.mean()
                        per_subject.append(dict(dataset=name, subject=subject, fold=fold, method=method,
                                                acc40_unseen=ok[is_unseen].mean(), acc40_seen=ok[~is_unseen].mean(),
                                                acc40_all=whole, itr=float(itr(whole, round(WINDOW * data.FS)))))
                        for a, b in spans:
                            acc = ok[:, a:b][is_unseen[:, a:b]].mean()
                            segments.append(dict(dataset=name, subject=subject, method=method,
                                                 segment=f"{a + 1}–{b}", acc40_unseen=acc))
    return per_subject, segments


def summarize(per_subject, segments):
    write_csv(RESULTS / "per_subject.csv", tuple(per_subject[0]), per_subject)
    write_csv(RESULTS / "per_subject_segments.csv", tuple(segments[0]), segments)
    rows, curves, gates = [], [], []
    for name in DATASETS:
        by_method = {}
        for method in METHODS:
            subset = sorted((r for r in per_subject if r["dataset"] == name and r["method"] == method),
                            key=lambda r: r["subject"])
            assert [r["subject"] for r in subset] == list(range(1, SUBJECTS[name] + 1))
            by_method[method] = {key: np.array([r[key] for r in subset]) for key in METRICS}
        cir = by_method["cir"]["acc40_unseen"]
        ours = by_method["on_dual"]["acc40_unseen"]
        for method, values in by_method.items():
            row = dict(dataset=name, method=method, n=len(cir),
                       harmed=int((np.round(cir - values["acc40_unseen"], 12) >= 0.05).sum()))
            for key, col in values.items():
                row[f"{key}_mean"], row[f"{key}_sd"] = col.mean(), col.std(ddof=1)
            rows.append(row)
            for label in ("1–40", "41–80", f"81–{BLOCKS[name] * 40}"):
                vals = np.array([r["acc40_unseen"] for r in segments
                                 if (r["dataset"], r["method"], r["segment"]) == (name, method, label)])
                assert len(vals) == len(cir)
                curves.append(dict(dataset=name, method=method, segment=label, n=len(vals),
                                   acc40_unseen=vals.mean(), sd=vals.std(ddof=1)))
        for gate, (baseline, threshold) in GATES.items():
            compare = paired(ours, by_method[baseline]["acc40_unseen"])
            gates.append(dict(gate=gate, dataset=name, baseline=baseline, threshold=threshold,
                              passed=compare["mean_diff"] >= threshold and compare["p_value"] < 0.05, **compare))
    write_csv(RESULTS / "summary.csv", tuple(rows[0]), rows)
    write_csv(RESULTS / "segments.csv", tuple(curves[0]), curves)
    write_csv(RESULTS / "comparisons.csv", tuple(gates[0]), gates)
    plot_segments(curves)
    write_gate(rows, curves, gates)


def plot_segments(curves):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = {
        "ttcca": "tt-CCA", "oacca_original": "OACCA original", "oacca_simplified": "OACCA simplified",
    }
    styles = ("--", ":", "-.", "-", "--", "--", ":", "-", "-", ":", "-")
    colors = ("#666666", "#8A6593", "#9A5B34", "#555B9A", "#738633", "#6C7784",
              "#516363", "#087E73", "#243B74", "#845962", "#BD5825")
    highlight = {"on_dual", "oacca_original", "oaeca_m"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.45), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.89, bottom=0.31, wspace=0.16)
    for ax, dataset in zip(axes, DATASETS):
        for method, color, style in zip(METHODS, colors, styles):
            values = [row["acc40_unseen"] for row in curves if (row["dataset"], row["method"]) == (dataset, method)]
            ax.plot(range(3), values, ls=style, color=color, marker="o", ms=4 if method in highlight else 2.8,
                    linewidth=2 if method in highlight else 1.2, label=labels.get(method, NAMES[method]),
                    clip_on=False)
        ax.set_title(f"{dataset} · n = {SUBJECTS[dataset]}", loc="left", fontsize=11)
        ax.set_xticks(range(3), ["1–40", "41–80", f"81–{BLOCKS[dataset] * 40}"])
        ax.set_xlabel("Presented trial range")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", color="#DCE1E5", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines["bottom"].set_position(("outward", 4))
    axes[0].set_ylabel("Unseen target accuracy")
    upper = np.ceil((max(row["acc40_unseen"] for row in curves) + 0.03) * 10) / 10
    axes[0].set_ylim(0, min(1, upper))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=4,
               frameon=False, fontsize=9, handlelength=2.7)
    fig.savefig(RESULTS / "segments.png", dpi=200)
    plt.close(fig)


def write_gate(rows, curves, gates):
    lines = ["# T05 阶段 C · 统一协议的基线比较", "",
             "Benchmark 35 人、BETA 70 人，数据集内 10 折，grid8，0.5 s，延迟 0.14 s。"
             "所有方法共享 10 种 block 内随机顺序。未见目标准确率按 40 选 1 计算。"
             "种子 0 的 on_wr、on_dual 已逐试次通过 T02h 一致性断言。", "",
             "## M1 和 M2", "",
             "| 判据 | 数据集 | 对照 | on_dual 提升（百分点） | 门槛（百分点） | 配对双侧 p | 胜 / 平 / 负 | 分项 |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for g in gates:
        lines.append(f"| {g['gate']} | {g['dataset']} | {NAMES[g['baseline']]} | {100*g['mean_diff']:+.2f} | "
                     f"{100*g['threshold']:.2f} | {g['p_value']:.5g} | {g['wins']} / {g['ties']} / {g['losses']} | "
                     f"{'通过' if g['passed'] else '不通过'} |")
    decisions = {gate: all(g["passed"] for g in gates if g["gate"] == gate) for gate in GATES}
    lines += ["", *(f"**{gate} {'通过' if ok else '不通过'}。** 两个数据集均须达到差值门槛且 p < 0.05。"
                   for gate, ok in decisions.items()), "",
              "## 准确率、ITR 和受损被试", "",
              "准确率先在每名被试的 10 种顺序上平均。ITR 用该被试的平均全类准确率计算，N = 40、T = 1.0 s。"
              "受损指未见准确率比 cir 低至少 5 个百分点。结果为被试间均值。"]
    for name in DATASETS:
        lines += ["", f"### {name}", "",
                  "| 方法 | 未见准确率 | 见过准确率 | 全类准确率 | ITR（bits/min） | 受损人数 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in (r for r in rows if r["dataset"] == name):
            acc = " | ".join(f"{row[f'{key}_mean']:.2%}" for key in METRICS[:3])
            lines.append(f"| {NAMES[row['method']]} | {acc} | {row['itr_mean']:.2f} | {row['harmed']} |")
    lines += ["", "## 未见准确率分段曲线", "", "![两库未见准确率随呈现阶段变化](segments.png)", ""]
    for name in DATASETS:
        labels = ("1–40", "41–80", f"81–{BLOCKS[name] * 40}")
        lines += [f"### {name}", "", "| 方法 | " + " | ".join(labels) + " |", "|---|---:|---:|---:|"]
        for method in METHODS:
            pts = [r["acc40_unseen"] for r in curves if r["dataset"] == name and r["method"] == method]
            lines.append(f"| {NAMES[method]} | " + " | ".join(f"{v:.2%}" for v in pts) + " |")
        lines.append("")
    lines += ["## 实现与原文协议差异", "",
              "- CCA、MSI、MEC 和 tt-CCA 用滤波器组前的项目宽带预处理。参考谐波数依次为 6、2、2、2。"
              "MEC 用 15 阶 AR 噪声谱和原文的 10% 残余能量分量规则。FBCCA 沿用项目实现。",
              "- tt-CCA 的两个迁移相关项只使用源被试见过类模板。未见类两项置零，原 CCA 项仍参与 40 类竞争。",
              "- OACCA 原作者版沿用动态门控及线性权重。简化版和 OAECA-M 沿用阶段 B 的更新口径和参考时间起点。"
              "全部方法改用项目预处理和 0.14 s 延迟。OAECA-M 的邻域固定为 12 / 10，δ = 0.015。",
              "- cir、on_wr 和 on_dual 使用 T02h 的训练折先验及低秩基。在线方法每 10 个试次更新，OACCA 和 OAECA-M 逐次更新。",
              "", "完整数据见 [逐被试结果](per_subject.csv)、[汇总](summary.csv)、"
              "[配对比较](comparisons.csv) 和 [分段表](segments.csv)。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("T05-C | " + " | ".join(f"{g} {'通过' if passed else '不通过'}" for g, passed in decisions.items()),
          flush=True)


def record_config(workers):
    config = dict(methods=METHODS, device="cpu", workers=workers, window=WINDOW, latency=LATENCY, split="grid8",
                  seeds=SEEDS, blocks=BLOCKS, neighbors=NEIGHBORS, delta=oaeca.DELTA, gates=GATES,
                  order={name: [order_for(name, seed).tolist() for seed in SEEDS] for name in DATASETS},
                  source_folds={name: [dict(fold=fold, train=[s + 1 for s in train], test=[s + 1 for s in test])
                                       for fold, train, test in data.folds(name)] for name in DATASETS},
                  t02h_script_sha256=hashlib.sha256(T02H_SCRIPT.read_bytes()).hexdigest(),
                  harmed_threshold_pp=5, itr_gaze_shift_seconds=0.5,
                  harmonics={m: getattr(classical, m.upper() + "_HARMONICS") for m in ("cca", "msi", "mec", "ttcca")},
                  mec_ar_order=classical.MEC_AR_ORDER, predictions=str(PREDICTIONS))
    (RESULTS / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"T05-C | {args.mode} | CPU | {args.workers} 进程", flush=True)
    if args.mode == "pilot":
        dataset = load_dataset("Benchmark")
        loaded = perf_counter()
        fit_fold(dataset, dataset.fold_by_subject[1])
        fitted = perf_counter()
        subject, seconds = run_subject(dataset, 1)
        timing = dict(dataset=dataset.name, subject=subject, prediction_seconds=seconds,
                      dataset_load_seconds=loaded - started, one_fold_fit_seconds=fitted - loaded)
        (RESULTS / "pilot_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(f"T05-C | Benchmark S{subject} | 预测 {seconds:.2f}s | 预处理 {loaded-started:.2f}s | "
              f"先验拟合 {fitted-loaded:.2f}s", flush=True)
        return

    record_config(args.workers)
    for name in DATASETS:
        tick = perf_counter()
        dataset = load_dataset(name)
        for fold, _, _ in dataset.folds:
            fit_fold(dataset, fold)
        print(f"T05-C | {name} 数据及 10 折先验就绪 | {perf_counter()-tick:.2f}s", flush=True)
        with mp.get_context("fork").Pool(processes=args.workers, initializer=set_worker_dataset,
                                         initargs=(dataset,)) as pool:
            for subject, seconds in pool.imap_unordered(run_worker, range(1, SUBJECTS[name] + 1)):
                print(f"T05-C | {name} S{subject} | {seconds:.2f}s", flush=True)
    summarize(*collect())
    print(f"T05-C | 完成 | {perf_counter()-started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
