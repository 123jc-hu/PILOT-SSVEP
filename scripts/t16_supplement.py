"""T16 补充分析（只作描述）：A 未见目标比例，B 超参数敏感性，C 源被试数量。0.5 s，协议同 T10。"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t05_stage_c as t05
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import cir as cirmod
from ssvep1 import data, oacca, oaeca
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores

WINDOW = 0.5
DATASETS = ("Benchmark", "BETA")
NEW = ("cir", "on_dual", "oacca_teacher", "fuse_teacher", "oaeca_prior", "fuse_prior")
OLD = ("fbcca", "oacca", "oaeca_m")
# GZSL-SSVEP（TNSRE 2023）图 7(g) 的 20 个未见类（棋盘格），2026-12-03 对照原文 300 dpi 图片核对。
GRID20 = np.array([1, 3, 5, 7, 8, 10, 12, 14, 17, 19, 21, 23, 24, 26, 28, 30, 33, 35, 37, 39])
DEFAULT = dict(unseen="grid8", every=10, rank=3, kernel=90, n_source=None, draw=None)
RESULTS = ROOT / "results/t16"
PREDICTIONS = data.CACHE.parent / "results/t16"


def configs():
    out = [dict(DEFAULT, part="A", dataset=n, unseen=u, tag=f"{n}_{u}")
           for n in DATASETS for u in ("grid20", "grid32")]
    out += [dict(DEFAULT, part="B", dataset="Benchmark", tag=f"{k}{v}", **{key: v})
            for k, key, values in (("E", "every", (5, 20)), ("D", "rank", (0, 1, 5)), ("L", "kernel", (60, 120)))
            for v in values]
    out += [dict(DEFAULT, part="C", dataset=n, n_source=k, draw=d, tag=f"{n}_K{k}_d{d}")
            for n in DATASETS for k in (5, 10, 20) for d in range(3)]
    return out


def unseen_set(split, freqs):
    return GRID20 if split == "grid20" else data.target_split(freqs, split)


def apply_params(cfg):
    t02h.EVERY = cfg["every"]
    cirmod.KERNEL = cfg["kernel"]


def source_subjects(cfg, fold, train):
    if cfg["n_source"] is None:
        return np.asarray(train)
    rng = np.random.default_rng([DATASETS.index(cfg["dataset"]), int(fold), cfg["n_source"], cfg["draw"]])
    return np.sort(rng.choice(np.asarray(train), cfg["n_source"], replace=False))


def fit_prior(ds, train, rank):
    """同 t10.fit_prior（Benchmark/BETA 分支），只把低秩基维数作为参数。"""
    x, y, f, p = ds.x, ds.y, ds.freqs, ds.phases
    seen = np.setdiff1d(np.arange(len(f)), ds.unseen)
    blocks = t05.BLOCKS[ds.name]
    w, r = fit_cir(x, y, train, seen, f, p, blocks=blocks)
    design = _design(f[seen], p[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[s], y, seen, blocks) for s in train], w, r, design,
                          ridge_factor(design), rank=rank)
    return w, r, basis


def predict(ds, subject, prior):
    """t10.predict 中依赖先验的部分。"""
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    w, r, basis = prior
    fb = fbcca_scores(x.astype(np.float64), f)
    ca = oacca.prepare_trials(x, f, p)
    ea = oaeca.prepare_trials(x, f, p, t10.NEIGHBORS[ds.name])
    pred = {m: np.empty(orders.shape, dtype=np.uint8) for m in NEW}
    pred["cir"] = cir_scores(x, w, r, f, p).argmax(1)[orders]
    for i, order in enumerate(orders):
        dual = t07.dual_scores(x[order], fb[order], w, r, basis, f, p)
        taught = oacca.score_stream(ca, order, teacher=dual.argmax(1))
        prior_scores = oaeca.score_stream(ea, order, baseline=dual)
        pred["on_dual"][i] = dual.argmax(1)
        pred["oacca_teacher"][i] = taught.argmax(1)
        pred["fuse_teacher"][i] = (t07.zscore(dual) + t07.zscore(taught)).argmax(1)
        pred["oaeca_prior"][i] = prior_scores.argmax(1)
        pred["fuse_prior"][i] = (t07.zscore(dual) + t07.zscore(prior_scores)).argmax(1)
    return dict(orders=orders, y=ds.y[orders], **pred)


def path(cfg, subject):
    return PREDICTIONS / cfg["part"] / cfg["tag"] / f"S{subject}.npz"


def run_subject(subject):
    cfg, ds, priors = RUN
    started = perf_counter()
    values = predict(ds, subject, priors[subject])
    out = path(cfg, subject + 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npz")
    np.savez(partial, **values)
    partial.replace(out)
    print(f"T16 {cfg['tag']} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def run(workers):
    global RUN
    started = perf_counter()
    print("T16 | CPU | 开始", flush=True)
    loaded = {}
    for cfg in configs():
        n = t10.SUBJECTS[cfg["dataset"]]
        pending = [s for s in range(n) if not path(cfg, s + 1).exists()]
        if not pending:
            continue
        apply_params(cfg)
        if cfg["dataset"] not in loaded:
            loaded = {cfg["dataset"]: t10.load_dataset(cfg["dataset"], WINDOW)}
        ds = loaded[cfg["dataset"]]
        ds = ds._replace(unseen=unseen_set(cfg["unseen"], ds.freqs))
        priors = {}
        for fold, train, test in ds.folds:
            if set(pending).intersection(test):
                src = source_subjects(cfg, fold, train)
                assert set(src) <= set(train) and not set(src) & set(test)
                priors.update(dict.fromkeys(test, fit_prior(ds, src, cfg["rank"])))
        RUN = (cfg, ds, priors)
        with mp.get_context("fork").Pool(min(workers, len(pending))) as pool:
            for _ in pool.imap_unordered(run_subject, pending, chunksize=1):
                pass
        print(f"T16 | {cfg['tag']} 完成 | {perf_counter() - started:.1f}s", flush=True)
    apply_params(DEFAULT)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=WINDOW, configs=configs(), default=DEFAULT, grid20=GRID20.tolist(), seeds=list(map(int, t05.SEEDS)),
        recomputed=NEW, reused_from_T10=OLD, elapsed_seconds=perf_counter() - started), indent=2,
        ensure_ascii=False), encoding="utf-8")


def itr(acc, n, window=WINDOW):
    bits = np.log2(n) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / (n - 1))) / np.log(2)
    return np.where(acc < 1 / n, 0, 60 * bits / (window + 0.5))


def metrics(values, unseen, methods):
    y = values["y"]
    mask = np.isin(y, unseen)
    out = {}
    for m in methods:
        c = values[m] == y
        out[m] = dict(acc_unseen=c[mask].reshape(len(y), -1).mean(1).mean(),
                      acc_seen=c[~mask].reshape(len(y), -1).mean(1).mean(),
                      acc_all=c.mean(1).mean())
        out[m]["itr"] = float(itr(out[m]["acc_all"], 40))
    return out


def collect():
    freqs = data.stimulus_table()[0]
    rows = []
    for cfg in [dict(DEFAULT, part="ref", dataset=n, tag=f"{n}_default") for n in DATASETS] + configs():
        unseen = unseen_set(cfg["unseen"], freqs)
        for s in range(1, t10.SUBJECTS[cfg["dataset"]] + 1):
            ref = t10.saved_predictions(cfg["dataset"], s)
            vals = metrics(ref, unseen, OLD + (NEW if cfg["part"] == "ref" else ()))
            if cfg["part"] != "ref":
                with np.load(path(cfg, s)) as d:
                    np.testing.assert_array_equal(d["orders"], ref["orders"])
                    vals.update(metrics(d, unseen, NEW))
            for m, v in vals.items():
                rows.append(dict(part=cfg["part"], tag=cfg["tag"], dataset=cfg["dataset"], unseen=cfg["unseen"],
                                 every=cfg["every"], rank=cfg["rank"], kernel=cfg["kernel"],
                                 n_source=cfg["n_source"] or "all", draw="" if cfg["draw"] is None else cfg["draw"],
                                 subject=s, method=m, **v))
    return rows


def subject_table(rows, keep, method, metric="acc_unseen"):
    """按被试取均值（C 部分先对 3 次抽取取平均）。"""
    acc = {}
    for r in rows:
        if keep(r) and r["method"] == method:
            acc.setdefault(r["subject"], []).append(r[metric])
    return np.array([np.mean(acc[s]) for s in sorted(acc)])


def summarize():
    rows = collect()
    out = RESULTS
    fields = list(rows[0])
    write_csv(out / "per_subject.csv", fields, rows)
    groups = {}
    for r in rows:
        key = (r["part"], r["dataset"], r["unseen"], r["every"], r["rank"], r["kernel"], r["n_source"], r["method"])
        groups.setdefault(key, []).append(r)
    summary = []
    for key, rs in groups.items():
        by_subj = {}
        for r in rs:
            by_subj.setdefault(r["subject"], []).append(r)
        mean = lambda m: float(np.mean([np.mean([x[m] for x in v]) for v in by_subj.values()]))
        summary.append(dict(zip(("part", "dataset", "unseen", "every", "rank", "kernel", "n_source", "method"), key),
                            n=len(by_subj), **{m: mean(m) for m in ("acc_unseen", "acc_seen", "acc_all", "itr")}))
    write_csv(out / "summary.csv", list(summary[0]), summary)
    lines = ["# T16 补充分析（只作描述，未做多重比较校正）", "",
             "未见目标准确率（%），每名被试先在 10 种顺序上平均（C 部分再对 3 次抽取平均）；配对双侧 Wilcoxon。", ""]

    def compare(title, settings, pairs):
        lines.extend([f"## {title}", "", "| 设置 | " + " | ".join(f"{a} − {b}" for a, b in pairs) + " |",
                      "|---|" + "---|" * len(pairs)])
        for label, keep in settings:
            cells = []
            for a, b in pairs:
                st = paired(100 * subject_table(rows, keep, a), 100 * subject_table(rows, keep, b))
                cells.append(f"{st['mean_diff']:+.2f}（p = {st['p_value']:.3g}，{st['wins']}/{st['ties']}/{st['losses']}）")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")

    for n in DATASETS:
        settings = [(u, (lambda u: lambda r: r["dataset"] == n and r["unseen"] == u and r["part"] in ("ref", "A"))(u))
                    for u in ("grid8", "grid20", "grid32")]
        compare(f"A 未见目标比例 · {n}", settings, (("fuse_prior", "oaeca_m"), ("cir", "fbcca")))
    b_settings = [("默认（E10 D3 L90）", lambda r: r["dataset"] == "Benchmark" and r["part"] == "ref")]
    b_settings += [(c["tag"], (lambda t: lambda r: r["tag"] == t)(c["tag"])) for c in configs() if c["part"] == "B"]
    compare("B 超参数敏感性 · Benchmark", b_settings, (("fuse_prior", "oaeca_m"), ("on_dual", "oaeca_m")))
    for n in DATASETS:
        settings = [(f"K = {k}", (lambda k: lambda r: r["dataset"] == n and r["part"] == "C" and r["n_source"] == k)(k))
                    for k in (5, 10, 20)]
        settings.append(("全部", lambda r: r["dataset"] == n and r["part"] == "ref"))
        compare(f"C 源被试数量 · {n}", settings, (("fuse_prior", "oaeca_m"), ("cir", "fbcca")))
    lines.extend(["## 各设置的平均未见目标准确率（%）", "",
                  "| part | 数据集 | 划分 | E | D | L | 源被试 | " + " | ".join(OLD + NEW) + " |",
                  "|---|---|---|---|---|---|---|" + "---|" * len(OLD + NEW)])
    table = {}
    for s in summary:
        table.setdefault(tuple(s[k] for k in ("part", "dataset", "unseen", "every", "rank", "kernel", "n_source")),
                         {})[s["method"]] = s["acc_unseen"]
    for key, v in table.items():
        lines.append("| " + " | ".join(map(str, key)) + " | " +
                     " | ".join(f"{100 * v[m]:.2f}" if m in v else "" for m in OLD + NEW) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T16 | 汇总完成 | {len(rows)} 行", flush=True)


def pilot():
    cfg = dict(DEFAULT, part="pilot", dataset="Benchmark", tag="pilot")
    ds = t10.load_dataset("Benchmark", WINDOW)
    train = next(train for _, train, test in ds.folds if 0 in test)
    started = perf_counter()
    predict(ds, 0, fit_prior(ds, train, cfg["rank"]))
    print(f"T16 pilot Benchmark S1 | {perf_counter() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "pilot":
        pilot()
    elif args.mode == "full":
        run(args.workers)
        summarize()
    else:
        summarize()


if __name__ == "__main__":
    main()
