"""R10：教师选用 FBCCA 标签的历史试次上，先验标签本来有多准。任务说明 docs/tasks/R10_label_selection.md。"""

import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t10_window_curve as t10
from scripts import t20_group_a as t20a
from scripts.wp1_summarize import paired
from ssvep1.cir import cir_scores
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/r10"
DATA = t20a.DATA


def run_job(job):
    name, subject = job
    started = perf_counter()
    ds = DATA[name]
    train = next(tr for _, tr, te in ds.folds if subject in te)
    seen = np.setdiff1d(np.arange(len(ds.freqs)), ds.unseen)
    x, f, p = ds.x[subject], ds.freqs, ds.phases
    w, r, basis = t20a.fit_prior_targets(ds, train, seen)
    fb = fbcca_scores(x.astype(np.float64), f)
    last = {}

    def scores(*args):      # adapt 最后一轮评分用的就是先验标签的得分
        last["prior"] = cir_scores(*args)
        return last["prior"]

    t02h.cir_scores = scores
    chosen, final, prior = [], [], []
    for order in ds.orders:
        y = ds.y[order]
        for i in range(t02h.EVERY, len(order), t02h.EVERY):
            _, _, pred, from_fb = t02h.adapt(x[order][:i], fb[order][:i], w, r, basis, f, p, "dual", return_choice=True)
            chosen.append(from_fb)
            final.append(pred == y[:i])
            prior.append(last["prior"].argmax(1) == y[:i])
    chosen, final, prior = map(np.concatenate, (chosen, final, prior))
    with np.load(t20a.PREDICTIONS / f"{name}_S{subject + 1}.npz") as d:
        assert np.array_equal(chosen, d["choice_fb"]) and np.array_equal(final, d["choice_correct"])
    assert np.array_equal(final[~chosen], prior[~chosen])
    print(f"R10 {name} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)
    return dict(dataset=name, subject=subject + 1, chosen=chosen.mean(), fbcca_on_chosen=final[chosen].mean(),
                prior_on_chosen=prior[chosen].mean(), prior_on_kept=prior[~chosen].mean(),
                labels_selected=final.mean(), labels_prior_only=prior.mean())


def main(workers):
    t20a.setup()
    jobs = [(n, s) for n in t20a.DATASETS for s in range(t10.SUBJECTS[n])]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pd.DataFrame(pool.map(run_job, jobs, chunksize=1))
    rows.to_csv(RESULTS / "per_subject.csv", index=False)
    lines = ["# R10 教师内部标签选择的对照（%，被试间平均）", ""]
    for name, g in rows.groupby("dataset", sort=False):
        a, b = paired(g.fbcca_on_chosen.values, g.prior_on_chosen.values), paired(g.labels_selected.values, g.labels_prior_only.values)
        m = 100 * g.mean(numeric_only=True)
        lines.append(f"- {name}：选用 FBCCA {m.chosen:.1f}；这些试次上 FBCCA {m.fbcca_on_chosen:.1f}，先验 {m.prior_on_chosen:.1f}，"
                     f"差 {100 * a['mean_diff']:+.2f}（p = {a['p_value']:.2g}）；保留先验的试次 {m.prior_on_kept:.1f}；"
                     f"全部历史试次：选择后 {m.labels_selected:.1f}，只用先验 {m.labels_prior_only:.1f}，差 {100 * b['mean_diff']:+.2f}（p = {b['p_value']:.2g}）")
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines) + "\nR10 | 完成", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
