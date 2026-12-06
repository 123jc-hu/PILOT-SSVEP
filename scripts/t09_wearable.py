"""T09：Wearable（湿、干电极分开）上的独立确认性检验，判据 W0–W3 见任务说明。只用 CPU。"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t07_prior_oaeca as t07
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.wp1_summarize import paired
from ssvep1 import data, oacca, oaeca, wearable
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t09"
PREDICTIONS = data.CACHE.parent / "results/t09"
WINDOW = 0.5
BLOCKS = wearable.N_BLOCKS
UNSEEN = np.array([1, 4, 7, 10])
N_NEIG = 5
SEEDS = tuple(range(10))
SEGMENTS = ((0, 30), (30, 60), (60, 120))
ELECTRODES = ("wet", "dry")
METHODS = ("fbcca", "cir", "on_dual", "oacca", "oacca_teacher", "oaeca_m", "oaeca_prior", "fuse_prior")
DATA, PRIORS = {}, {}


def folds():
    """第 k 折的测试被试为 (编号 − 1) mod 10 = k 的被试（索引从 0 开始）。"""
    subjects = np.arange(wearable.N_SUBJECTS)
    return [(k, subjects[subjects % 10 != k].tolist(), subjects[subjects % 10 == k].tolist()) for k in range(10)]


def presentation_order(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([b * 12 + rng.permutation(12) for b in range(BLOCKS)])


def fit_prior(x, y, f, p, train):
    seen = np.setdiff1d(np.arange(12), UNSEEN)
    w, r = fit_cir(x, y, train, seen, f, p, blocks=BLOCKS)
    design = _design(f[seen], p[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[t], y, seen, BLOCKS) for t in train], w, r, design, ridge_factor(design), 3)
    return w, r, basis


def run_job(job):
    electrode, subject = job
    started = perf_counter()
    x, y, f, p = DATA[electrode]
    w, r, basis = PRIORS[electrode, subject % 10]
    xs = x[subject]
    fb = fbcca_scores(xs.astype(np.float64), f)
    cir = cir_scores(xs, w, r, f, p)
    orders = np.stack([presentation_order(s) for s in SEEDS])
    pred = {m: np.empty(orders.shape, dtype=int) for m in METHODS}
    pred["fbcca"], pred["cir"] = fb.argmax(1)[orders], cir.argmax(1)[orders]
    ca, ea = oacca.prepare_trials(xs, f, p), oaeca.prepare_trials(xs, f, p, N_NEIG)
    for i, order in enumerate(orders):
        dual = t07.dual_scores(xs[order], fb[order], w, r, basis, f, p)
        prior = oaeca.score_stream(ea, order, baseline=dual)
        pred["on_dual"][i] = dual.argmax(1)
        pred["oacca"][i] = oacca.score_stream(ca, order).argmax(1)
        pred["oacca_teacher"][i] = oacca.score_stream(ca, order, teacher=dual.argmax(1)).argmax(1)
        pred["oaeca_m"][i] = oaeca.score_stream(ea, order).argmax(1)
        pred["oaeca_prior"][i] = prior.argmax(1)
        pred["fuse_prior"][i] = (t07.zscore(dual) + t07.zscore(prior)).argmax(1)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(PREDICTIONS / f"{electrode}_S{subject + 1}.npz", orders=orders, y=y[orders], **pred)
    print(f"T09 {electrode} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)
    return electrode, subject + 1, pred, y[orders]


def setup():
    for el in ELECTRODES:
        DATA[el] = wearable.load(WINDOW, el)
        x, y, f, p = DATA[el]
        for k, train, _ in folds():
            PRIORS[el, k] = fit_prior(x, y, f, p, train)


def main():
    started = perf_counter()
    print("T09 | CPU | 开始", flush=True)
    setup()
    jobs = [(el, s) for el in ELECTRODES for s in range(wearable.N_SUBJECTS)]
    with mp.get_context("fork").Pool(16) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    rows, seg_rows = [], []
    for el, subject, pred, labels in results:
        unseen = np.isin(labels, UNSEEN)
        for m in METHODS:
            correct = pred[m] == labels
            rows.append(dict(electrode=el, subject=subject, variant=m, acc_unseen=correct[unseen].mean(),
                             acc_seen=correct[~unseen].mean(), acc_all=correct.mean()))
            for a, b in SEGMENTS:
                seg = np.zeros_like(unseen)
                seg[:, a:b] = True
                seg_rows.append(dict(electrode=el, subject=subject, variant=m, segment=f"{a + 1}-{b}",
                                     acc_unseen=correct[seg & unseen].mean()))
    RESULTS.mkdir(parents=True, exist_ok=True)
    for fname, table in (("per_subject.csv", rows), ("segments.csv", seg_rows)):
        with (RESULTS / fname).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        dataset="Wearable（Zhu 2021），湿/干分开；电极索引 0 为干（已更正）", window=WINDOW, latency=wearable.LATENCY,
        unseen=UNSEEN.tolist(), seeds=SEEDS, n_neig=N_NEIG, delta=oaeca.DELTA,
        folds=[dict(fold=k, test=[s + 1 for s in te]) for k, _, te in folds()],
        elapsed_seconds=perf_counter() - started), indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T09 | 完成 | {perf_counter() - started:.1f}s", flush=True)


def itr(acc, n=12, t=1.0):
    from scipy.special import xlogy
    bits = np.log2(n) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / (n - 1))) / np.log(2)
    return np.where(acc < 1 / n, 0, 60 * bits / t)


def summarize(rows, seg_rows):
    pct = lambda v: f"{100 * v:.2f}"
    fmt = lambda s: f"{100 * s['mean_diff']:+.2f}，p = {s['p_value']:.3g}，{s['wins']}/{s['ties']}/{s['losses']}"
    gates = [("W1", "fuse_prior", "oaeca_m", 0.03), ("W2", "oacca_teacher", "oacca", 0.03), ("W3", "on_dual", "oacca", 0.05)]
    lines = ["# T09 Wearable 独立确认性检验", "",
             "湿、干电极分开，各 102 名被试；10 折；未见目标 9.75、11.25、12.75、14.25 Hz；0.5 s；12 选 1；"
             "每名被试先在 10 种顺序上平均；配对双侧 Wilcoxon。只有 W1（湿电极）是主要确认判据，其余为次要判据，未做多重比较校正。", ""]
    summary = []
    for el in ELECTRODES:
        sub = [r for r in rows if r["electrode"] == el]
        get = lambda v, k="acc_unseen": np.array([r[k] for r in sorted(sub, key=lambda r: r["subject"]) if r["variant"] == v])
        cir = get("cir")
        lines += [f"## {'湿' if el == 'wet' else '干'}电极（n = {len(cir)}）", "",
                  "| 方法 | 未见 (%) | 见过 (%) | 全类 (%) | ITR (bits/min) | 受损人数 |", "|---|---|---|---|---|---|"]
        for m in METHODS:
            summary.append(dict(electrode=el, variant=m, acc_unseen=get(m).mean(), acc_seen=get(m, "acc_seen").mean(),
                                acc_all=get(m, "acc_all").mean(), itr=float(itr(get(m, "acc_all")).mean())))
            lines.append(f"| {m} | {pct(get(m).mean())} ± {pct(get(m).std(ddof=1))} | {pct(get(m, 'acc_seen').mean())} | "
                         f"{pct(get(m, 'acc_all').mean())} | {itr(get(m, 'acc_all')).mean():.2f} | {int((get(m) < cir - 0.05).sum())} |")
        w0 = get("fbcca", "acc_all").mean() > 0.15 and get("oacca", "acc_all").mean() > get("fbcca", "acc_all").mean()
        lines += ["", f"- **W0**：{'通过' if w0 else '不通过'}（FBCCA 全类 {pct(get('fbcca', 'acc_all').mean())}%，"
                      f"OACCA 全类 {pct(get('oacca', 'acc_all').mean())}%）。"]
        if w0:
            for name, a, b, th in gates:
                s = paired(get(a), get(b))
                ok = s["mean_diff"] >= th and s["p_value"] < 0.05
                tag = "主要" if (name == "W1" and el == "wet") else "次要"
                lines.append(f"- **{name}**（{tag}，`{a}` − `{b}` ≥ {100 * th:.0f} 点且 p < 0.05）：{'通过' if ok else '不通过'}（{fmt(s)}）。")
        else:
            lines.append("- W0 不通过，按任务说明不判读 W1–W3。")
        segs = [f"{a + 1}-{b}" for a, b in SEGMENTS]
        lines += ["", "| 方法 | " + " | ".join(segs) + " |", "|---|" + "---|" * len(segs)]
        for m in METHODS:
            vals = [np.mean([r["acc_unseen"] for r in seg_rows if r["electrode"] == el and r["variant"] == m
                             and r["segment"] == sg]) for sg in segs]
            lines.append(f"| {m} | " + " | ".join(pct(v) for v in vals) + " |")
        lines.append("")
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
