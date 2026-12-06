"""T07：群体先验替代 CCA 作为 OAECA 数据清洗的基线，并与 on_dual 得分融合。Benchmark、BETA、UCSD，只用 CPU。"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t05_stage_c as c5
from scripts import t06_ucsd as t06
from scripts.t05_stage_b import NEIGHBORS
from scripts.wp1_summarize import paired
from ssvep1 import data, oaeca
from ssvep1.cir import cir_scores
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t07"
PREDICTIONS = data.CACHE.parent / "results/t07"
SEEDS = tuple(range(10))
METHODS = ("cir", "on_dual", "oaeca_m", "oaeca_prior", "fuse", "fuse_prior")
DATASETS = ("Benchmark", "BETA", "UCSD")
DATA = {}


def dual_scores(x, fb, w, r, basis, freqs, phases):
    """T02h `online` 中 dual 模式的类得分（x、fb 已按呈现顺序）。"""
    scores = np.empty((len(x), len(freqs)))
    model = (w, r)
    for i in range(0, len(x), t02h.EVERY):
        if i:
            model = t02h.adapt(x[:i], fb[:i], w, r, basis, freqs, phases, "dual")
        scores[i:i + t02h.EVERY] = cir_scores(x[i:i + t02h.EVERY], *model, freqs, phases)
    return scores


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)


def setup():
    for name in ("Benchmark", "BETA"):
        DATA[name] = c5.load_dataset(name)
    x, y, f, p = t06.load_trials()
    DATA["UCSD"] = dict(x=x, y=y, f=f, p=p, folds=dict(t06.subject_folds()))


def subject_inputs(name, subject):
    """返回 x、y、freqs、phases、未见类别、(w, r, basis)、10 种顺序、已保存的参照预测、OAECA 邻域。"""
    if name == "UCSD":
        d = DATA[name]
        prior = t06.fit_prior(d["x"], d["y"], d["f"], d["p"], d["folds"][subject - 1])
        orders = np.stack([t06.presentation_order(s) for s in SEEDS])
        with np.load(t06.PREDICTIONS / f"S{subject}.npz") as ref:
            assert np.array_equal(ref["orders"], orders)
            saved = {k: ref[k] for k in ("on_dual", "oaeca_m")}
        return d["x"][subject - 1], d["y"], d["f"], d["p"], t06.UNSEEN, prior, orders, saved, t06.N_NEIG
    ds = DATA[name]
    w, r, basis, _ = c5.fit_fold(ds, ds.fold_by_subject[subject])
    orders = np.stack([c5.order_for(name, s) for s in SEEDS])
    with np.load(c5.prediction_path(name, subject)) as ref:
        assert np.array_equal(ref["order"], orders)
        saved = {k: ref[k] for k in ("on_dual", "oaeca_m")}
    return (ds.bands[subject - 1], ds.labels, ds.freqs, ds.phases, ds.unseen, (w, r, basis), orders, saved,
            NEIGHBORS[name])


def run_job(job):
    name, subject = job
    started = perf_counter()
    x, y, f, p, unseen, (w, r, basis), orders, saved, n_neig = subject_inputs(name, subject)
    fb = fbcca_scores(x.astype(np.float64), f)
    trials = oaeca.prepare_trials(x, f, p, n_neig)
    pred = {m: np.empty(orders.shape, dtype=int) for m in METHODS}
    clean_acc = {m: np.empty(len(orders)) for m in ("oaeca_m", "oaeca_prior")}
    cir = cir_scores(x, w, r, f, p)
    for i, order in enumerate(orders):
        dual = dual_scores(x[order], fb[order], w, r, basis, f, p)
        plain = oaeca.score_stream(trials, order)
        prior = oaeca.score_stream(trials, order, baseline=dual)
        np.testing.assert_array_equal(dual.argmax(1), saved["on_dual"][i], err_msg=f"{name} S{subject} on_dual")
        np.testing.assert_array_equal(plain.argmax(1), saved["oaeca_m"][i], err_msg=f"{name} S{subject} oaeca_m")
        pred["cir"][i] = cir[order].argmax(1)
        pred["on_dual"][i], pred["oaeca_m"][i], pred["oaeca_prior"][i] = dual.argmax(1), plain.argmax(1), prior.argmax(1)
        pred["fuse"][i] = (zscore(dual) + zscore(plain)).argmax(1)
        pred["fuse_prior"][i] = (zscore(dual) + zscore(prior)).argmax(1)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(PREDICTIONS / f"{name}_S{subject}.npz", orders=orders, y=y[orders], **pred)
    print(f"T07 {name} S{subject} | {perf_counter() - started:.1f}s", flush=True)
    return name, subject, pred, y[orders], unseen


def main():
    started = perf_counter()
    print("T07 | CPU | 开始", flush=True)
    setup()
    jobs = [(n, s) for n, size in (("Benchmark", 35), ("BETA", 70), ("UCSD", 10)) for s in range(1, size + 1)]
    with mp.get_context("fork").Pool(16) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    rows, seg_rows = [], []
    for name, subject, pred, labels, unseen in results:
        is_unseen = np.isin(labels, unseen)
        n = labels.shape[1]
        spans = ((0, 45), (45, 90), (90, n)) if name == "UCSD" else ((0, 40), (40, 80), (80, n))
        for m in METHODS:
            correct = pred[m] == labels
            rows.append(dict(dataset=name, subject=subject, variant=m, acc_unseen=correct[is_unseen].mean(),
                             acc_all=correct.mean()))
            for a, b in spans:
                seg = np.zeros_like(is_unseen)
                seg[:, a:b] = True
                seg_rows.append(dict(dataset=name, subject=subject, variant=m, segment=f"{a + 1}-{b}",
                                     acc_unseen=correct[seg & is_unseen].mean()))
    RESULTS.mkdir(parents=True, exist_ok=True)
    for fname, table in (("per_subject.csv", rows), ("segments.csv", seg_rows)):
        with (RESULTS / fname).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        seeds=SEEDS, fusion="z(on_dual) + z(oaeca)，每试次对类得分 z 标准化，权重 1:1", delta=oaeca.DELTA,
        n_neig=dict(NEIGHBORS, UCSD=t06.N_NEIG), elapsed_seconds=perf_counter() - started), indent=2,
        ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T07 | 完成 | {perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows):
    pct = lambda v: f"{100 * v:.2f}"
    fmt = lambda s: f"{100 * s['mean_diff']:+.2f}（p = {s['p_value']:.3g}，{s['wins']}/{s['ties']}/{s['losses']}）"
    lines = ["# T07 群体先验与 OAECA 结合", "",
             "未见目标准确率（Benchmark、BETA 40 选 1；UCSD 12 选 1），每名被试先在 10 种顺序上平均；配对双侧 Wilcoxon。", ""]
    p1, p2, summary = [], [], []
    for name in DATASETS:
        sub = [r for r in rows if r["dataset"] == name]
        get = lambda v, k="acc_unseen": np.array([r[k] for r in sorted(sub, key=lambda r: r["subject"]) if r["variant"] == v])
        cir = get("cir")
        lines += [f"## {name}（n = {len(cir)}）", "",
                  "| 方法 | 未见准确率 (%) | 全类准确率 (%) | 相对 oaeca_m | 相对 on_dual | 受损人数 |", "|---|---|---|---|---|---|"]
        for m in METHODS:
            vs_o, vs_d = paired(get(m), get("oaeca_m")), paired(get(m), get("on_dual"))
            summary.append(dict(dataset=name, variant=m, acc_unseen=get(m).mean(), acc_all=get(m, "acc_all").mean(),
                                vs_oaeca_m=vs_o["mean_diff"], vs_oaeca_m_p=vs_o["p_value"],
                                vs_on_dual=vs_d["mean_diff"], vs_on_dual_p=vs_d["p_value"]))
            lines.append(f"| {m} | {pct(get(m).mean())} ± {pct(get(m).std(ddof=1))} | {pct(get(m, 'acc_all').mean())} | "
                         f"{fmt(vs_o)} | {fmt(vs_d)} | {int((get(m) < cir - 0.05).sum())} |")
        if name != "UCSD":
            s1, s2 = paired(get("fuse_prior"), get("oaeca_m")), paired(get("fuse_prior"), get("on_dual"))
            p1.append(s1["mean_diff"] >= 0.03 and s1["p_value"] < 0.05)
            p2.append(s2["mean_diff"] >= 0)
        segs = list(dict.fromkeys(r["segment"] for r in seg_rows if r["dataset"] == name))
        lines += ["", "| 方法 | " + " | ".join(segs) + " |", "|---|" + "---|" * len(segs)]
        for m in METHODS:
            vals = [np.mean([r["acc_unseen"] for r in seg_rows if r["dataset"] == name and r["variant"] == m
                             and r["segment"] == sg]) for sg in segs]
            lines.append(f"| {m} | " + " | ".join(pct(v) for v in vals) + " |")
        lines.append("")
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines += [f"**P1**（Benchmark 和 BETA 上 `fuse_prior` − `oaeca_m` 都 ≥ 3 点且 p < 0.05）：{'通过' if all(p1) else '不通过'}"
              f"（Benchmark {'满足' if p1[0] else '不满足'}，BETA {'满足' if p1[1] else '不满足'}）。",
              f"**P2**（两个数据集上 `fuse_prior` − `on_dual` 都 ≥ 0）：{'通过' if all(p2) else '不通过'}。",
              "", "UCSD 只作描述（n = 10，组成部分的结果此前已看过）。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
