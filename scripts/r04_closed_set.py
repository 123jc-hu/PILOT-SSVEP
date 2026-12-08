"""R04：UCSD、Wearable 湿电极、eldBETA 上的 ott-CCA 和 CSSFT（0.5 s），补齐表 3。任务说明 docs/tasks/R04_closed_set_baselines.md。"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e01_eldbeta as e01
from scripts import t06_ucsd as t06
from scripts import t10_window_curve as t10
from scripts import t12_stage_b as t12
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import classical, data, eldbeta, wearable
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/r04"
PREDICTIONS = data.CACHE.parent / "results/r04"
DATASETS = ("UCSD", "Wearable", "eldBETA")
WINDOW = 0.5
DATA, WIDE = {}, {}


class Closed(NamedTuple):
    bands: np.ndarray
    labels: np.ndarray
    freqs: np.ndarray
    seen: np.ndarray
    unseen: np.ndarray
    folds: list
    orders: np.ndarray


def load(name):
    if name == "eldBETA":
        x, y, f, _ = eldbeta.load(WINDOW)
        unseen, folds = e01.UNSEEN, eldbeta.folds()
        orders = np.stack([eldbeta.presentation_order(s) for s in eldbeta.SEEDS])
        wide = [data.preprocess_broadband(eldbeta.subject_raw(s)[0][:, data.CH], WINDOW)
                for s in range(1, eldbeta.N_SUBJECTS + 1)]
    else:
        ds = t10.load_dataset(name, WINDOW)
        x, y, f, unseen, folds, orders = ds.x, ds.y, ds.freqs, ds.unseen, ds.folds, ds.orders
        wide = t06.broadband() if name == "UCSD" else [
            data.preprocess_broadband(wearable.subject_trials(i, "wet")[0], WINDOW) for i in range(1, wearable.N_SUBJECTS + 1)]
    return Closed(x, y, f, np.setdiff1d(np.arange(len(f)), unseen), unseen, folds, orders), np.stack(wide)


def transferred(wide, ds, train):
    """tt-CCA 的迁移模板：源被试已见目标试次的均值，同 T21。"""
    keep = np.flatnonzero(np.isin(ds.labels, ds.seen))
    blocks = len(ds.labels) // len(ds.freqs)
    np.testing.assert_array_equal(ds.labels[keep], np.tile(ds.seen, blocks))
    tr = wide[np.ix_(train, keep)]
    return tr.reshape(len(train), blocks, len(ds.seen), *tr.shape[-2:]).mean((0, 1))


def run_fold(job):
    name, i = job
    started = perf_counter()
    ds, wide = DATA[name], WIDE[name]
    _, train, test = ds.folds[i]
    assert not set(train) & set(test)
    blocks = len(ds.labels) // len(ds.freqs)
    templates = transferred(wide, ds, train)
    transfer = t12.cssft_transfer_subject(ds, train, squared=False)
    filt = t12.cssft_filters(t12.class_means(ds.bands[transfer], ds.labels, ds.seen, blocks), ds.freqs, ds.seen)
    for s in test:
        pred = dict(
            fbcca=fbcca_scores(ds.bands[s].astype(np.float64), ds.freqs).argmax(1)[ds.orders],
            ttcca=classical.ttcca_scores(wide[s], ds.freqs, ds.seen, templates).argmax(1)[ds.orders],
            cssft=t12.cssft_scores(ds.bands[s], ds.freqs, ds.seen, filt, squared=False).argmax(1)[ds.orders],
            ottcca=np.stack([t12.ottcca_stream(wide[s], ds.freqs, ds.seen, templates, len(train), o) for o in ds.orders]))
        t12.save(PREDICTIONS / name / f"S{s + 1}.npz", orders=ds.orders, y=ds.labels[ds.orders], unseen=ds.unseen,
                 transfer_subject=transfer + 1, **pred)
    print(f"R04 {name} fold {i} | {perf_counter() - started:.1f}s", flush=True)


def reference_ttcca():
    """T21 和 E01 已存的 tt-CCA 逐被试未见准确率（0–1），用来核对宽带信号和迁移模板。"""
    t21 = json.loads((ROOT / "results/t21/per_subject.json").read_text())
    with (ROOT / "results/e01/per_subject.csv").open() as fh:
        eld = {int(r["subject"]): float(r["acc_unseen"]) / 100 for r in csv.DictReader(fh)
               if r["method"] == "ttcca" and float(r["window"]) == WINDOW}
    return dict(UCSD=t21["UCSD"]["ttcca"], Wearable=t21["Wearable-wet"]["ttcca"], eldBETA=[eld[s] for s in sorted(eld)])


def summarize():
    ref, rows = reference_ttcca(), []
    lines = ["# R04 ott-CCA 与 CSSFT 的补充结果", "",
             "0.5 s，未见目标准确率（%），均值 ± SD；与 FBCCA 的配对双侧 Wilcoxon 检验，未做多重比较校正。CSSFT 用原文 UCSD 的相加融合。", "",
             "| 数据集 | 方法 | 未见 | 已见 | 全类 | 未见：与 FBCCA 之差 |", "|---|---|---|---|---|---|"]
    for name in DATASETS:
        acc = {}
        for s in range(1, len(ref[name]) + 1):
            with np.load(PREDICTIONS / name / f"S{s}.npz") as d:
                unseen = np.isin(d["y"], d["unseen"])
                for m in ("fbcca", "ttcca", "ottcca", "cssft"):
                    c = d[m] == d["y"]
                    v = dict(acc_unseen=100 * c[unseen].mean(), acc_seen=100 * c[~unseen].mean(), acc_all=100 * c.mean())
                    acc.setdefault(m, []).append(v)
                    rows.append(dict(dataset=name, method=m, subject=s, transfer_subject=int(d["transfer_subject"]), **v))
        col = lambda m, k: np.array([v[k] for v in acc[m]])
        np.testing.assert_allclose(col("ttcca", "acc_unseen") / 100, ref[name], atol=1e-9)
        for m in acc:
            st = paired(col(m, "acc_unseen"), col("fbcca", "acc_unseen")) if m != "fbcca" else None
            diff = f"{st['mean_diff']:+.2f}（p = {st['p_value']:.2g}，{st['wins']}/{st['ties']}/{st['losses']}）" if st else "—"
            u = col(m, "acc_unseen")
            lines.append(f"| {name} | {m} | {u.mean():.1f} ± {u.std(ddof=1):.1f} | {col(m, 'acc_seen').mean():.1f} | "
                         f"{col(m, 'acc_all').mean():.1f} | {diff} |")
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("R04 | CPU | start", flush=True)
    for name in DATASETS:
        DATA[name], WIDE[name] = load(name)
    config = dict(window=WINDOW, seeds=list(range(10)), cssft_fusion="p_Z + p_X", ottcca_threshold=0,
                  ottcca_initial_count="number of source subjects", predictions=str(PREDICTIONS),
                  unseen={n: d.unseen.tolist() for n, d in DATA.items()},
                  test_subjects={n: [[int(s) + 1 for s in te] for _, _, te in d.folds] for n, d in DATA.items()})
    (RESULTS / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with mp.get_context("fork").Pool(8) as pool:
        for _ in pool.imap_unordered(run_fold, [(n, i) for n in DATASETS for i in range(len(DATA[n].folds))]):
            pass
    summarize()


if __name__ == "__main__":
    main()
