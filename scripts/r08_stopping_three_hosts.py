"""R08：因果动态停止补全三种宿主和五个数据集，复用 T11 的回放。任务说明 docs/tasks/R08_stopping_three_hosts.md。

已有的方法取 T11（Benchmark、BETA）和 T15（UCSD、可穿戴）的逐试次预测，这里只运行缺少的方法。
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e01_eldbeta as e01
from scripts import t10_window_curve as t10
from scripts import t11_dynamic_stopping as t11
from scripts import t12_stage_b as t12
from scripts import t15_wearable_stopping as t15
from scripts.paper_table3_significance import holm
from scripts.t06_ucsd import itr
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data, eldbeta, online_checkpoint as stream

WINDOWS, THETA = t11.WINDOWS, t11.THETA
SOURCE = dict(Benchmark="BETA", BETA="Benchmark", UCSD="Wearable", Wearable="UCSD", eldBETA="Wearable")  # θ 的来源
DATASETS = tuple(SOURCE)          # 次序即随机数种子中的数据集编号，同 T12-B、E01
NEW = ("oacca", "fuse_teacher", "otdca", "fuse_otdca")
METHODS = {n: NEW for n in t10.DATASETS} | {"eldBETA": ("fbcca", "cir", "oaeca_m", "fuse_prior") + NEW}
PAIRS = (("PILOT-OACCA", "fuse_teacher", "oacca"), ("PILOT-OAECA", "fuse_prior", "oaeca_m"),
         ("PILOT-OTDCA", "fuse_otdca", "otdca"))
# BETA S16 第 7 种顺序：在线 TDCA 在 0.3 s 的 143 号试次前两名得分差约 1e-7，低于 float32 舍入，原始实现换内存布局也会翻转；此后的试次不核对
TIED = {("BETA", 15, "otdca"): (7, 143)}
COLUMNS = ("itr_seen", "itr", "acc_all", "acc_unseen", "stop")
RESULTS = ROOT / "results/r08"
PREDICTIONS = data.CACHE.parent / "results/r08"
OWN_ELDBETA = data.CACHE.parent / "eldbeta_norm5"


def load_inputs(name):
    if name != "eldBETA":
        return t11.load_inputs(name)
    shared, eldbeta.CACHE = eldbeta.CACHE, OWN_ELDBETA
    eldbeta.prepare(WINDOWS)
    orders = np.stack([eldbeta.presentation_order(seed) for seed in eldbeta.SEEDS])
    out = []
    for w in WINDOWS:
        x, y, f, p = eldbeta.load(w)
        if w in e01.WINDOWS:
            with np.load(shared / f"eldbeta_tw{w}_norm5.npz") as ref:
                np.testing.assert_array_equal(x, ref["x"])
        out.append(t10.Dataset(name, x, y, f, p, e01.UNSEEN, eldbeta.folds(), orders))
    return tuple(out)


def fit_prior(ds, train):
    return e01.fit_prior(ds.x, ds.y, ds.freqs, ds.phases, train) if ds.name == "eldBETA" else t10.fit_prior(ds, train)


def checkpoints(datasets, subject, priors):
    neighbors = e01.N_NEIG if datasets[0].name == "eldBETA" else t10.NEIGHBORS[datasets[0].name]
    for window, ds, prior in zip(WINDOWS, datasets, priors):
        yield stream.prepare(window, ds.x[subject], ds.freqs, ds.phases, prior, neighbors,
                             (DATASETS.index(ds.name), subject))


def fixed_window(name, subject, window):
    """固定时窗的已存预测（T10、T12-B、E01），被试编号从 1 起。"""
    if name == "eldBETA":
        files = [e01.PREDICTIONS / f"w{window}" / f"S{subject}.npz"]
    else:
        files = [t10.prediction_path(name, window, subject), t12.path("online", name, window, subject)]
    out = {}
    for file in files:
        with np.load(file) as d:
            out.update({k: d[k] for k in d.files})
    return out


def path(name, subject):
    return PREDICTIONS / name / f"S{subject}.npz"


def run_subject(subject):
    started = perf_counter()
    datasets, priors = RUN
    ds = datasets[0]
    pred, stop = t11.simulate(checkpoints(datasets, subject, priors[subject]), WINDOWS, ds.orders, THETA, METHODS[ds.name])
    # 0.3 s 检查点接收全部试次，在该处停止的预测必须与固定 0.3 s 时窗相同
    ref = fixed_window(ds.name, subject + 1, WINDOWS[0])
    np.testing.assert_array_equal(ref["orders"], ds.orders)
    for mi, m in enumerate(METHODS[ds.name]):
        first = stop[mi] == WINDOWS[0]
        if (ds.name, subject, m) in TIED:
            order, step = TIED[ds.name, subject, m]
            first[:, order, step:] = False
        np.testing.assert_array_equal(pred[mi][first], np.broadcast_to(ref[m], first.shape)[first], err_msg=m)
    file = path(ds.name, subject + 1)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file.with_suffix(".partial.npz"), prediction=pred, stopped_at=stop, orders=ds.orders, y=ds.y[ds.orders])
    file.with_suffix(".partial.npz").replace(file)
    print(f"R08 {ds.name} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def full(workers):
    global RUN
    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = dict(device="cpu", workers=workers, windows=WINDOWS, theta=THETA.tolist(), theta_source=SOURCE,
                  theta_rule="seen-target ITR on the source dataset, largest theta on ties", methods=METHODS,
                  seeds=t10.t05.SEEDS, gaze_shift_s=0.5, predictions=str(PREDICTIONS), unseen={}, subject_folds={})
    print(f"R08 | CPU | {workers} workers | start", flush=True)
    for name in ("UCSD", "Wearable", "eldBETA", "Benchmark", "BETA"):   # 小数据集在前，出错能早发现
        datasets = load_inputs(name)
        ds = datasets[0]
        config["unseen"][name] = ds.unseen.tolist()
        config["subject_folds"][name] = [dict(fold=int(k), train=[int(s + 1) for s in tr], test=[int(s + 1) for s in te])
                                         for k, tr, te in ds.folds]
        (RESULTS / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        pending = {s for _, _, te in ds.folds for s in te if not path(name, s + 1).is_file()}
        priors = {}
        for _, train, test in ds.folds:
            if pending.intersection(test):
                model = tuple(fit_prior(d, train) for d in datasets)
                priors.update(dict.fromkeys(pending.intersection(test), model))
        if pending:
            RUN = datasets, priors
            with mp.get_context("fork").Pool(workers) as pool:
                for _ in pool.imap_unordered(run_subject, sorted(pending), chunksize=1):
                    pass
            del RUN
        del datasets, ds
    print(f"R08 | 预测完成 | {perf_counter() - started:.1f}s", flush=True)


def metrics(pred, stop, y, unseen, n):
    seen = ~np.isin(y, unseen)
    correct = pred == y
    mean = lambda a, mask: (a * mask).sum((-2, -1)) / mask.sum()
    acc, t = correct.mean((-2, -1)), stop.mean((-2, -1))
    return np.stack([itr(mean(correct, seen), n, mean(stop, seen) + 0.5), itr(acc, n, t + 0.5), acc,
                     mean(correct, ~seen), t], -1)


def sources(name):
    """(逐试次文件的路径函数, 该文件中的方法次序)。"""
    if name in t11.DATASETS:
        yield t11.prediction_path, t11.METHODS
    elif name in t15.DATASETS:
        yield t15.prediction_path, t15.METHODS
    yield path, METHODS[name]


def tables(config):
    """{数据集: {方法: (θ, 被试, 指标)}}。同一方法在两处都有时（UCSD、可穿戴的 OACCA），断言逐试次相同。"""
    out = {}
    for name in DATASETS:
        unseen = config["unseen"][name]
        n_targets = 40 if name in t11.DATASETS else 9 if name == "eldBETA" else 12
        rows = {}
        for s in range(1, 1 + sum(len(f["test"]) for f in config["subject_folds"][name])):
            raw, ref = {}, None
            for where, methods in sources(name):
                with np.load(where(name, s)) as d:
                    ref = ref or (d["orders"], d["y"])
                    np.testing.assert_array_equal(d["orders"], ref[0])
                    np.testing.assert_array_equal(d["y"], ref[1])
                    pred, stop = d["prediction"], d["stopped_at"]
                for mi, m in enumerate(methods):
                    if m in raw:
                        np.testing.assert_array_equal(raw[m], (pred[mi], stop[mi]), err_msg=f"{name} S{s} {m}")
                    raw[m] = pred[mi], stop[mi]
            for m, (pred, stop) in raw.items():
                rows.setdefault(m, []).append(metrics(pred, stop, ref[1], unseen, n_targets))
        out[name] = {m: np.stack(v, 1) for m, v in rows.items()}
    return out


def summarize():
    config = json.loads((RESULTS / "config.json").read_text())
    table = tables(config)
    per_subject, summary, comparisons, chosen = [], [], [], {}
    for name, methods in table.items():
        for m, values in methods.items():
            means = table[SOURCE[name]][m][..., 0].mean(1)
            ti = chosen[name, m] = int(np.flatnonzero(means == means.max())[-1])
            per_subject += [dict(dataset=name, method=m, theta=THETA[ti], subject=s, **dict(zip(COLUMNS, v)))
                            for s, v in enumerate(values[ti], 1)]
            summary += [dict(dataset=name, method=m, theta=THETA[i], selected=i == ti, n=v.shape[0],
                             **dict(zip(COLUMNS, v.mean(0))), **dict(zip([f"{c}_sd" for c in COLUMNS], v.std(0, ddof=1))))
                        for i, v in enumerate(values)]
        block = []
        for label, pilot, host in PAIRS:
            a, b = methods[pilot][chosen[name, pilot]], methods[host][chosen[name, host]]
            for metric, scale in (("stop", 1), ("acc_all", 100), ("itr", 1)):
                x, y = scale * a[:, COLUMNS.index(metric)], scale * b[:, COLUMNS.index(metric)]
                block.append(dict(dataset=name, method=label, metric=metric, n=len(x), mean=x.mean(), host_mean=y.mean(),
                                  **paired(x, y)))
        for row, p in zip(block, holm(np.array([r["p_value"] for r in block]))):
            row["p_holm"] = p
        comparisons += block
    write_csv(RESULTS / "per_subject.csv", list(per_subject[0]), per_subject)
    write_csv(RESULTS / "summary.csv", list(summary[0]), summary)
    write_csv(RESULTS / "comparisons.csv", list(comparisons[0]), comparisons)
    for r in comparisons:
        print(f"{r['dataset']:10s} {r['method']:12s} {r['metric']:8s} {r['mean']:7.2f} vs {r['host_mean']:7.2f} "
              f"({r['mean_diff']:+.2f}) p={r['p_value']:.2g} holm={r['p_holm']:.2g} {r['wins']}/{r['ties']}/{r['losses']}")
    print("R08 | 完成", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "full":
        full(int(sys.argv[2]))
    summarize()
