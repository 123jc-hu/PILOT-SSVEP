"""R07：先验在 Benchmark 上拟合并冻结，在 BETA 上在线自适应，十种呈现顺序。任务说明 docs/tasks/R07_cross_dataset_ten_orders.md。"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h, t04_cross_dataset as t04
from scripts.t17_two_routes import PREDICTIONS as T17
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import beta, data
from ssvep1.cir import cir_scores
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/r07"
PREDICTIONS = data.CACHE.parent / "results/r07"
WORKERS = 6
METHODS = ("cir", "dual", "dual_d", "wr_d")


def stream(x, fb, fixed, order, f, p):
    """x、fixed：{δ: 数组}，试次按存放次序；只用此前的试次更新。"""
    maxima = np.stack([fixed[d][order].max(1) for d in t04.GRID])
    pred = {m: np.empty(len(order), dtype=np.int16) for m in METHODS}
    pred["cir"][:] = fixed[0][order].argmax(1)
    for i in range(0, len(order), t04.EVERY):
        past, nxt = order[:i], order[i:i + t04.EVERY]
        delta = t04.pick_delta(maxima[:, :i].mean(1)) if i else 0
        for m, d, mode in (("dual", 0, "dual"), ("dual_d", delta, "dual"), ("wr_d", delta, "wr")):
            model = t02h.adapt(x[d][past], fb[past], *PRIOR, f, p, mode) if i else PRIOR[:2]
            pred[m][i:i + t04.EVERY] = cir_scores(x[d][nxt], *model, f, p).argmax(1)
    return pred


def run(s):
    started = perf_counter()
    f, p = data.stimulus_table()
    shifted, y = beta.load_subject(s, t04.WINDOW, [t04.latency(d) for d in t04.GRID])   # 试次 = block*40 + BETA 条件
    to_sorted = np.arange(beta.N_BLOCKS).repeat(40) * 40 + y
    back = np.argsort(to_sorted)                                                         # 改为 block*40 + Benchmark 类别，与表 3 相同
    x = {d: shifted[t04.latency(d)][back] for d in t04.GRID}
    fb = fbcca_scores(x[0].astype(np.float64), f)
    fixed = {d: cir_scores(x[d], *PRIOR[:2], f, p) for d in t04.GRID}
    old = np.load(t04.PREDS / "predictions.npz")
    np.testing.assert_array_equal(stream(x, fb, fixed, to_sorted[old["order"]], f, p)["wr_d"], old["on_wrd"][s - 1])
    ref = np.load(T17 / f"BETA_S{s}.npz")
    np.testing.assert_array_equal(y[back][ref["orders"]], ref["y"])
    runs = [stream(x, fb, fixed, o, f, p) for o in ref["orders"]]
    pred = {m: np.stack([r[m] for r in runs]) for m in METHODS}
    np.savez(PREDICTIONS / f"S{s}.npz", orders=ref["orders"], y=ref["y"], **pred)
    pred.update(oacca=ref["oacca"], fbcca=fb.argmax(1)[ref["orders"]])
    mask = np.isin(ref["y"], ref["unseen"])
    print(f"R07 S{s} | {perf_counter() - started:.1f}s", flush=True)
    return [dict(method=m, subject=s, acc_unseen=100 * (v == ref["y"])[mask].mean()) for m, v in pred.items()]


def main():
    global PRIOR
    started = perf_counter()
    print("R07 | CPU | 开始", flush=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    PRIOR = t04.fit_prior()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        rows = sum(pool.imap(run, range(1, beta.N_SUBJECTS + 1)), [])
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    acc = {m: np.array([r["acc_unseen"] for r in rows if r["method"] == m]) for m in (*METHODS, "oacca", "fbcca")}
    summary = [dict(method=m, reference=ref, mean=acc[m].mean(), reference_mean=acc[ref].mean(), **paired(acc[m], acc[ref]))
               for m in METHODS for ref in ("oacca", "fbcca")]
    write_csv(RESULTS / "summary.csv", list(summary[0]), summary)
    for r in summary:
        print(f"{r['method']:7s} {r['mean']:5.1f} - {r['reference']} {r['reference_mean']:5.1f} = {r['mean_diff']:+6.2f} p={r['p_value']:.2g}", flush=True)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        train="Benchmark, 35 subjects, 32 seen targets", test="BETA, 70 subjects", window=t04.WINDOW, grid_ms=t04.GRID,
        order_seeds=list(range(10)), elapsed_seconds=perf_counter() - started), indent=2), encoding="utf-8")
    print(f"R07 | 完成 | {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
