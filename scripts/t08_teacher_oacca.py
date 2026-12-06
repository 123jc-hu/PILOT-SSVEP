"""T08：on_dual 作为 OACCA 的伪标签老师。复用 T07 的数据准备、dual 得分和融合方式。"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t05_stage_c as c5
from scripts import t06_ucsd as t06
from scripts import t07_prior_oaeca as t07
from scripts.wp1_summarize import paired
from ssvep1 import data, oacca
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t08"
PREDICTIONS = data.CACHE.parent / "results/t08"
METHODS = ("on_dual", "oacca", "oacca_teacher", "fuse_teacher")


def saved_oacca(name, subject):
    path = t06.PREDICTIONS / f"S{subject}.npz" if name == "UCSD" else c5.prediction_path(name, subject)
    with np.load(path) as ref:
        return ref["oacca_original"]


def run_job(job):
    name, subject = job
    started = perf_counter()
    x, y, f, p, unseen, (w, r, basis), orders, saved, _ = t07.subject_inputs(name, subject)
    reference = saved_oacca(name, subject)
    fb = fbcca_scores(x.astype(np.float64), f)
    trials = oacca.prepare_trials(x, f, p)
    pred = {m: np.empty(orders.shape, dtype=int) for m in METHODS}
    for i, order in enumerate(orders):
        dual = t07.dual_scores(x[order], fb[order], w, r, basis, f, p)
        plain = oacca.score_stream(trials, order)
        taught = oacca.score_stream(trials, order, teacher=dual.argmax(1))
        np.testing.assert_array_equal(dual.argmax(1), saved["on_dual"][i], err_msg=f"{name} S{subject} on_dual")
        np.testing.assert_array_equal(plain.argmax(1), reference[i], err_msg=f"{name} S{subject} oacca")
        pred["on_dual"][i], pred["oacca"][i], pred["oacca_teacher"][i] = dual.argmax(1), plain.argmax(1), taught.argmax(1)
        pred["fuse_teacher"][i] = (t07.zscore(dual) + t07.zscore(taught)).argmax(1)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(PREDICTIONS / f"{name}_S{subject}.npz", orders=orders, y=y[orders], **pred)
    print(f"T08 {name} S{subject} | {perf_counter() - started:.1f}s", flush=True)
    return name, subject, pred, y[orders], unseen


def main():
    started = perf_counter()
    print("T08 | CPU | 开始", flush=True)
    t07.setup()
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
    (RESULTS / "config.json").write_text(json.dumps(dict(seeds=t07.SEEDS, teacher="on_dual 的因果预测",
                                                         elapsed_seconds=perf_counter() - started), indent=2,
                                                    ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T08 | 完成 | {perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows):
    pct = lambda v: f"{100 * v:.2f}"
    fmt = lambda s: f"{100 * s['mean_diff']:+.2f}（p = {s['p_value']:.3g}，{s['wins']}/{s['ties']}/{s['losses']}）"
    t07_rows = list(csv.DictReader((ROOT / "results/t07/per_subject.csv").open()))
    lines = ["# T08 先验作为 OACCA 的伪标签老师", "",
             "未见目标准确率（Benchmark、BETA 40 选 1；UCSD 12 选 1），每名被试先在 10 种顺序上平均；配对双侧 Wilcoxon。", ""]
    q1, summary = [], []
    for name in t07.DATASETS:
        sub = [r for r in rows if r["dataset"] == name]
        get = lambda v: np.array([r["acc_unseen"] for r in sorted(sub, key=lambda r: r["subject"]) if r["variant"] == v])
        oaeca_prior = np.array([float(r["acc_unseen"]) for r in sorted(
            (r for r in t07_rows if r["dataset"] == name and r["variant"] == "oaeca_prior"), key=lambda r: int(r["subject"]))])
        lines += [f"## {name}（n = {len(get('oacca'))}）", "",
                  "| 方法 | 未见准确率 (%) | 相对 oacca | 相对 on_dual |", "|---|---|---|---|"]
        for m in METHODS:
            so, sd = paired(get(m), get("oacca")), paired(get(m), get("on_dual"))
            summary.append(dict(dataset=name, variant=m, acc_unseen=get(m).mean(), vs_oacca=so["mean_diff"],
                                vs_oacca_p=so["p_value"], vs_on_dual=sd["mean_diff"], vs_on_dual_p=sd["p_value"]))
            lines.append(f"| {m} | {pct(get(m).mean())} ± {pct(get(m).std(ddof=1))} | {fmt(so)} | {fmt(sd)} |")
        lines.append(f"\n描述：`oacca_teacher` − T07 `oaeca_prior`：{fmt(paired(get('oacca_teacher'), oaeca_prior))}。")
        if name != "UCSD":
            s = paired(get("oacca_teacher"), get("oacca"))
            q1.append(s["mean_diff"] >= 0.03 and s["p_value"] < 0.05)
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
    lines.append(f"**Q1**（Benchmark 和 BETA 上 `oacca_teacher` − `oacca` 都 ≥ 3 点且 p < 0.05）：{'通过' if all(q1) else '不通过'}"
                 f"（Benchmark {'满足' if q1[0] else '不满足'}，BETA {'满足' if q1[1] else '不满足'}）。UCSD 只作描述。")
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
