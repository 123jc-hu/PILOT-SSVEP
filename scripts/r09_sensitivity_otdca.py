"""R09：T16 的敏感性分析补上在线 TDCA 宿主。任务说明 docs/tasks/R09_sensitivity_online_tdca.md。"""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t10_window_curve as t10
from scripts import t11_dynamic_stopping as t11
from scripts import t12_stage_b as t12
from scripts import t16_supplement as t16
from scripts.wp1_summarize import write_csv
from ssvep1 import data, online_checkpoint as stream

RESULTS = ROOT / "results/r09"
PREDICTIONS = data.CACHE.parent / "results/r09"
CONFIGS = [c for c in t16.configs() if c["rank"]]   # 表 7 不用 D = 0


def path(cfg, subject):
    return PREDICTIONS / cfg["tag"] / f"S{subject}.npz"


def run_subject(subject):
    cfg, ds, priors = RUN
    started = perf_counter()
    ck = stream.prepare(t16.WINDOW, ds.x[subject], ds.freqs, ds.phases, priors[subject], t10.NEIGHBORS[ds.name],
                        (t16.DATASETS.index(ds.name), subject))
    out = [t11.replay_checkpoint(ck, order, np.ones(len(order)), ("on_dual", "fuse_otdca"), seed)[0]
           for seed, order in enumerate(ds.orders)]
    with np.load(t16.path(cfg, subject + 1)) as ref:
        np.testing.assert_array_equal(ref["orders"], ds.orders)
        np.testing.assert_array_equal([o["on_dual"][0] for o in out], ref["on_dual"], err_msg=f"{cfg['tag']} S{subject + 1}")
    file = path(cfg, subject + 1)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file.with_suffix(".partial.npz"), orders=ds.orders, y=ds.y[ds.orders],
             fuse_otdca=np.array([o["fuse_otdca"][0] for o in out]))
    file.with_suffix(".partial.npz").replace(file)
    print(f"R09 {cfg['tag']} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def run(workers):
    global RUN
    print(f"R09 | CPU | {workers} workers | start", flush=True)
    for name in t16.DATASETS:
        base = t10.load_dataset(name, t16.WINDOW)
        for cfg in (c for c in CONFIGS if c["dataset"] == name):
            pending = [s for s in range(t10.SUBJECTS[name]) if not path(cfg, s + 1).exists()]
            if not pending:
                continue
            t16.apply_params(cfg)
            t11.EVERY = cfg["every"]
            ds = base._replace(unseen=t16.unseen_set(cfg["unseen"], base.freqs))
            priors = {}
            for fold, train, test in ds.folds:
                src = t16.source_subjects(cfg, fold, train)
                assert set(src) <= set(train) and not set(src) & set(test)
                priors.update(dict.fromkeys(test, t16.fit_prior(ds, src, cfg["rank"])))
            RUN = cfg, ds, priors
            with mp.get_context("fork").Pool(workers) as pool:
                for _ in pool.imap_unordered(run_subject, pending, chunksize=1):
                    pass


def summarize():
    freqs, rows = data.stimulus_table()[0], []
    reference = [dict(t16.DEFAULT, part="ref", dataset=n, tag=f"{n}_default") for n in t16.DATASETS]
    for cfg in reference + CONFIGS:
        unseen = t16.unseen_set(cfg["unseen"], freqs)
        for s in range(1, t10.SUBJECTS[cfg["dataset"]] + 1):
            with np.load(t12.path("online", cfg["dataset"], t16.WINDOW, s)) as d:
                values = {k: d[k] for k in ("orders", "y", "otdca", "fuse_otdca")}
            if cfg["part"] != "ref":
                with np.load(path(cfg, s)) as d:
                    np.testing.assert_array_equal(d["orders"], values["orders"])
                    values["fuse_otdca"] = d["fuse_otdca"]
            rows += [dict({k: cfg[k] for k in ("part", "tag", "dataset", "unseen", "every", "rank", "kernel")},
                          n_source=cfg["n_source"] or "all", draw=cfg["draw"], subject=s, method=m, **v)
                     for m, v in t16.metrics(values, unseen, ("otdca", "fuse_otdca")).items()]
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    print(f"R09 | 完成 | {len(rows)} 行", flush=True)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "config.json").write_text(json.dumps(dict(window=t16.WINDOW, configs=CONFIGS, seeds=list(map(int, t10.t05.SEEDS)),
                                                         predictions=str(PREDICTIONS)), indent=2) + "\n", encoding="utf-8")
    run(int(sys.argv[1]))
    summarize()
