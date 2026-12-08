"""R05：补齐消融表（BETA，D = 0）和两条途径表（eldBETA，在线 TDCA 只融合）。任务说明 docs/tasks/R05_ablation_cells.md。"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e01_eldbeta as e01, t07_prior_oaeca as t07, t10_window_curve as t10, t16_supplement as t16
from scripts.wp1_summarize import write_csv
from ssvep1 import data, eldbeta
from ssvep1.fbcca import fbcca_scores
from ssvep1.online_ls import run_stream

RESULTS = ROOT / "results/r05"
PREDICTIONS = data.CACHE.parent / "results/r05"
WORKERS = 6


def rank0(s):
    pred = t16.predict(BETA, s, PRIOR[s])
    np.testing.assert_array_equal(pred["cir"], t10.saved_predictions("BETA", s + 1)["cir"])   # 秩不影响零校准先验
    np.savez(PREDICTIONS / f"BETA_D0_S{s + 1}.npz", **pred)
    mask = np.isin(pred["y"], BETA.unseen)
    print(f"R05 BETA D0 S{s + 1}", flush=True)
    return [dict(dataset="BETA", setting="D0", method=m, subject=s + 1, acc_unseen=100 * (pred[m] == pred["y"])[mask].mean())
            for m in t16.NEW]


def fusion_only(s):
    x, y, f, p = e01.DATA[e01.MAIN]
    ref = np.load(e01.PREDICTIONS / f"w{e01.MAIN}/S{s + 1}.npz")
    fb = fbcca_scores(x[s].astype(np.float64), f)
    pred = np.empty(ref["orders"].shape, dtype=np.int16)
    for i, order in enumerate(ref["orders"]):
        dual = t07.dual_scores(x[s][order], fb[order], *e01.PRIORS[e01.MAIN, s % 10], f, p)
        stream = np.ascontiguousarray(x[s].transpose(0, 1, 3, 2)[order])
        plain = run_stream("otdca", stream, y[order], f, p, data.FS, e01.FB, np.random.default_rng([4, s, i, 5, 0]))[0]
        np.testing.assert_array_equal(dual.argmax(1), ref["on_dual"][i])   # 与 E01 已存的预测一致
        np.testing.assert_array_equal(plain.argmax(1), ref["otdca"][i])
        pred[i] = (t07.zscore(dual) + t07.zscore(plain)).argmax(1)
    np.savez(PREDICTIONS / f"eldBETA_S{s + 1}.npz", orders=ref["orders"], y=ref["y"], fuse_otdca_plain=pred)
    print(f"R05 eldBETA S{s + 1}", flush=True)
    return [dict(dataset="eldBETA", setting="default", method="fuse_otdca_plain", subject=s + 1,
                 acc_unseen=100 * (pred == ref["y"])[np.isin(ref["y"], e01.UNSEEN)].mean())]


def main():
    global BETA, PRIOR
    started = perf_counter()
    print("R05 | CPU | 开始", flush=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    x, y, f, p = e01.DATA[e01.MAIN] = eldbeta.load(e01.MAIN)
    for k, train, _ in eldbeta.folds():
        e01.PRIORS[e01.MAIN, k] = e01.fit_prior(x, y, f, p, train)
    BETA, PRIOR = t10.load_dataset("BETA", t16.WINDOW), {}
    for _, train, test in BETA.folds:
        assert not set(train) & set(test)
        PRIOR.update(dict.fromkeys(test, t16.fit_prior(BETA, np.asarray(train), 0)))
    with mp.get_context("fork").Pool(WORKERS) as pool:
        rows = sum(pool.imap(fusion_only, range(eldbeta.N_SUBJECTS)), []) + sum(pool.imap(rank0, range(70)), [])
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=0.5, BETA=dict(t16.DEFAULT, rank=0), eldBETA="z(pCIR-OA)+z(online TDCA), seeds as E01",
        order_seeds=[int(v) for v in eldbeta.SEEDS], elapsed_seconds=perf_counter() - started), indent=2), encoding="utf-8")
    print(f"R05 | 完成 | {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
