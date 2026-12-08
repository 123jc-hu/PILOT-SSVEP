"""R06：从教师中每次去掉一项，十种呈现顺序，单独解码和接入 OAECA 各算一次。任务说明 docs/tasks/R06_ablation_ten_orders.md。"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02f_online_tta as t02f, t02h_reliable_pseudolabel as t02h, t05_stage_c as c5, t07_prior_oaeca as t07
from scripts.t02d_latent_cir import ridge_factor, solve_r, solve_w
from scripts.wp1_summarize import write_csv
from ssvep1 import data, oaeca
from ssvep1.cir import _design, cir_scores
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/r06"
PREDICTIONS = data.CACHE.parent / "results/r06"
WORKERS = 6
TEACHERS = ("noprior", "cir", "wr", "noprior_wr")


def adapt_noprior(x, fb, f, p):
    """t02f.tta_noprior 加上 t02h.adapt 的 dual 伪标签选择。"""
    pred = fb.argmax(1)
    for _ in range(t02f.ROUNDS):
        classes, means = t02f.class_means(x, pred)
        design = _design(f[classes], p[classes], x.shape[-1])
        ridge = ridge_factor(design)
        w = np.zeros(means.shape[1:3])
        w[:, 7] = 1   # Oz
        for _ in range(t02f.ALS_ITERS):
            r = solve_r(means, w, design, ridge)
            w = solve_w(means, r, design)
        sc = cir_scores(x, w, r, f, p)
        pred = np.where(t02h.reliability(sc) < t02h.reliability(fb), fb.argmax(1), sc.argmax(1))
    return w, r


def stream_scores(x, fb, f, p, update, start):
    """start：首次更新前的得分；update(i)：只用前 i 个试次得到的 (w, r)。"""
    scores = start.copy()
    for i in range(t02h.EVERY, len(x), t02h.EVERY):
        scores[i:i + t02h.EVERY] = cir_scores(x[i:i + t02h.EVERY], *update(i), f, p)
    return scores


def run(job):
    name, s = job
    started = perf_counter()
    ds = DATA[name]
    fold = ds.fold_by_subject[s]
    w, r, basis, _ = c5.fit_fold(ds, fold)
    x, f, p = ds.bands[s - 1], ds.freqs, ds.phases
    ref = np.load(t07.PREDICTIONS / f"{name}_S{s}.npz")
    orders = np.stack([c5.order_for(name, seed) for seed in t07.SEEDS])
    np.testing.assert_array_equal(orders, ref["orders"])
    fb_all, cir_all = fbcca_scores(x.astype(np.float64), f), cir_scores(x, w, r, f, p)
    trials = oaeca.prepare_trials(x, f, p, t07.NEIGHBORS[name])
    pred = {k: np.empty(orders.shape, dtype=np.int16) for t in TEACHERS for k in (t, f"pilot_{t}")}
    for i, order in enumerate(orders):
        xs, fb, cir = x[order], fb_all[order], cir_all[order].astype(np.float64)
        scores = dict(
            noprior=stream_scores(xs, fb, f, p, lambda n: adapt_noprior(xs[:n], fb[:n], f, p), fb),
            cir=cir,
            wr=stream_scores(xs, fb, f, p, lambda n: t02h.adapt(xs[:n], fb[:n], w, r, basis, f, p, "wr"), cir),
            noprior_wr=stream_scores(xs, fb, f, p, lambda n: t02f.tta_noprior(xs[:n], fb[:n], f, p), fb))
        for t, sc in scores.items():
            pred[t][i] = sc.argmax(1)
            pred[f"pilot_{t}"][i] = (t07.zscore(sc) + t07.zscore(oaeca.score_stream(trials, order, baseline=sc))).argmax(1)
    np.testing.assert_array_equal(pred["cir"], ref["cir"])
    j = list(next(test for k, _, test in ds.folds if k == fold)).index(s - 1)
    for key, path, old in (("wr", t02h.PREDS / f"{name}_fold{fold}.npz", "on_wr"),
                           ("noprior_wr", t02h.SAVED[name] / f"fold{fold}.npz", "on_noprior")):
        saved = np.load(path)
        np.testing.assert_array_equal(saved["order"], orders[0])
        np.testing.assert_array_equal(saved[old].reshape(-1, orders.shape[1])[j], pred[key][0], err_msg=f"{name} S{s} {key}")
    y = ds.labels[orders]
    np.savez(PREDICTIONS / f"{name}_S{s}.npz", orders=orders, y=y, **pred)
    print(f"R06 {name} S{s} | {perf_counter() - started:.1f}s", flush=True)
    mask = np.isin(y, ds.unseen)
    return [dict(dataset=name, method=k, subject=s, acc_unseen=100 * (v == y)[mask].mean()) for k, v in pred.items()]


def main():
    global DATA
    started = perf_counter()
    print("R06 | CPU | 开始", flush=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    DATA = {name: c5.load_dataset(name) for name in ("Benchmark", "BETA")}
    for ds in DATA.values():
        for fold, _, _ in ds.folds:
            c5.fit_fold(ds, fold)
    jobs = [(n, s) for n, size in (("Benchmark", 35), ("BETA", 70)) for s in range(1, size + 1)]
    with mp.get_context("fork").Pool(WORKERS) as pool:
        rows = sum(pool.imap(run, jobs), [])
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=0.5, order_seeds=t07.SEEDS, teachers=TEACHERS, host="OAECA-M", fusion="z(teacher) + z(host), 1:1",
        elapsed_seconds=perf_counter() - started), indent=2), encoding="utf-8")
    print(f"R06 | 完成 | {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
