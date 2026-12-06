"""T17：先验的两条途径（替换伪标签 × 得分融合）的 2×2 消融，以及宿主实际使用的伪标签准确率。

任务说明 docs/tasks/T17_two_routes_ablation.md。复用 T07（Benchmark、BETA、UCSD）与 T09（Wearable 湿电极）的数据和先验；
每个任务内把已有单元的预测与 T07–T09 保存的结果逐一断言一致。真实标签只用于事后统计。
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t07_prior_oaeca as t07
from scripts import t08_teacher_oacca as t08
from scripts import t09_wearable as t09
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data, oacca, oaeca
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t17"
PREDICTIONS = data.CACHE.parent / "results/t17"
DATASETS = {"Benchmark": 35, "BETA": 70, "UCSD": 10, "Wearable": 102}
SEGMENTS = {"Benchmark": ((0, 40), (40, 80), (80, 240)), "BETA": ((0, 40), (40, 80), (80, 160)),
            "UCSD": ((0, 45), (45, 90), (90, 180)), "Wearable": ((0, 30), (30, 60), (60, 120))}
CELLS = {  # 宿主 → (宿主, 只替换, 只融合, 完整)
    "OACCA": ("oacca", "oacca_teacher", "fuse_oacca", "fuse_teacher"),
    "OAECA": ("oaeca_m", "oaeca_prior", "fuse", "fuse_prior"),
}
LABELS = ("lab_oacca", "lab_oacca_teacher", "lab_oaeca_m", "lab_oaeca_prior", "lab_teacher")


def inputs(name, subject):
    """返回 x、y、freqs、phases、未见类别、先验、顺序、OAECA 邻域、已保存的参照预测 {方法: (顺序, 试次)}。"""
    if name == "Wearable":
        x, y, f, p = t09.DATA["wet"]
        orders = np.stack([t09.presentation_order(s) for s in t09.SEEDS])
        with np.load(t09.PREDICTIONS / f"wet_S{subject}.npz") as ref:
            assert np.array_equal(ref["orders"], orders)
            saved = {k: ref[k] for k in ("on_dual", "oacca", "oacca_teacher", "oaeca_m", "oaeca_prior", "fuse_prior")}
        return x[subject - 1], y, f, p, t09.UNSEEN, t09.PRIORS["wet", (subject - 1) % 10], orders, t09.N_NEIG, saved
    x, y, f, p, unseen, prior, orders, _, n_neig = t07.subject_inputs(name, subject)
    saved = {}
    with np.load(t07.PREDICTIONS / f"{name}_S{subject}.npz") as ref:
        assert np.array_equal(ref["orders"], orders)
        saved.update({k: ref[k] for k in ("on_dual", "oaeca_m", "oaeca_prior", "fuse", "fuse_prior")})
    with np.load(t08.PREDICTIONS / f"{name}_S{subject}.npz") as ref:
        assert np.array_equal(ref["orders"], orders)
        saved.update({k: ref[k] for k in ("oacca", "oacca_teacher", "fuse_teacher")})
    return x, y, f, p, unseen, prior, orders, n_neig, saved


def run_job(job):
    name, subject = job
    path = PREDICTIONS / f"{name}_S{subject}.npz"
    if path.exists():
        return
    started = perf_counter()
    x, y, f, p, unseen, (w, r, basis), orders, n_neig, saved = inputs(name, subject)
    fb = fbcca_scores(x.astype(np.float64), f)
    ca, ea = oacca.prepare_trials(x, f, p), oaeca.prepare_trials(x, f, p, n_neig)
    z = t07.zscore
    out = {k: np.empty(orders.shape, dtype=np.int16) for k in CELLS["OACCA"] + CELLS["OAECA"] + ("on_dual",) + LABELS}
    out["gate_oacca"] = np.empty(orders.shape, dtype=bool)
    out["gate_oacca_teacher"] = np.empty(orders.shape, dtype=bool)
    for i, order in enumerate(orders):
        dual = t07.dual_scores(x[order], fb[order], w, r, basis, f, p)
        teach = dual.argmax(1)
        c_plain, out["lab_oacca"][i], out["gate_oacca"][i] = oacca.score_stream(ca, order, return_labels=True)
        c_taught, out["lab_oacca_teacher"][i], out["gate_oacca_teacher"][i] = oacca.score_stream(
            ca, order, teacher=teach, return_labels=True)
        e_plain, out["lab_oaeca_m"][i] = oaeca.score_stream(ea, order, return_labels=True)
        e_prior, out["lab_oaeca_prior"][i] = oaeca.score_stream(ea, order, baseline=dual, return_labels=True)
        np.testing.assert_array_equal(out["lab_oacca_teacher"][i], teach)  # 接入教师后 OMSCCA 用的就是教师标签
        out["lab_teacher"][i] = teach
        out["on_dual"][i] = teach
        out["oacca"][i], out["oacca_teacher"][i] = c_plain.argmax(1), c_taught.argmax(1)
        out["fuse_oacca"][i] = (z(dual) + z(c_plain)).argmax(1)
        out["fuse_teacher"][i] = (z(dual) + z(c_taught)).argmax(1)
        out["oaeca_m"][i], out["oaeca_prior"][i] = e_plain.argmax(1), e_prior.argmax(1)
        out["fuse"][i] = (z(dual) + z(e_plain)).argmax(1)
        out["fuse_prior"][i] = (z(dual) + z(e_prior)).argmax(1)
    for k, ref in saved.items():  # 已有单元与 T07–T09 逐试次一致
        np.testing.assert_array_equal(out[k], ref, err_msg=f"{name} S{subject} {k}")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".partial.npz"), orders=orders, y=y[orders], unseen=unseen, **out)
    path.with_suffix(".partial.npz").replace(path)
    print(f"T17 {name} S{subject} | {perf_counter() - started:.1f}s", flush=True)


def setup():
    """T07 的三个数据集；Wearable 只载湿电极（与 t09.setup 相同的载入与逐折先验拟合）。"""
    t07.setup()
    t09.DATA["wet"] = t09.wearable.load(t09.WINDOW, "wet")
    x, y, f, p = t09.DATA["wet"]
    for k, train, _ in t09.folds():
        t09.PRIORS["wet", k] = t09.fit_prior(x, y, f, p, train)


def label_accuracy(labels, y, mask):
    return (labels == y)[mask].mean() if mask.any() else np.nan


def summarize():
    rows, lab_rows, summary, report = [], [], [], ["# T17 两条途径的 2×2 消融与伪标签准确率", "",
              "0.5 s，未见目标准确率（%），每名被试先在 10 种顺序上平均；差值为配对双侧 Wilcoxon，未做多重比较校正。", ""]
    for name, n in DATASETS.items():
        acc = {}
        lab = {}
        for s in range(1, n + 1):
            d = np.load(PREDICTIONS / f"{name}_S{s}.npz")
            y, unseen = d["y"], np.isin(d["y"], d["unseen"])
            for host, cells in CELLS.items():
                for m in cells:
                    acc.setdefault(m, []).append(100 * (d[m] == y)[unseen].mean())
            for k in LABELS:
                for (a, b) in SEGMENTS[name]:
                    seg = np.zeros_like(unseen)
                    seg[:, a:b] = True
                    for part, mask in (("unseen", seg & unseen), ("seen", seg & ~unseen)):
                        lab_rows.append(dict(dataset=name, subject=s, source=k, segment=f"{a + 1}-{b}", targets=part,
                                             accuracy=label_accuracy(d[k], y, mask)))
                lab.setdefault(k, []).append(100 * (d[k] == y).mean())
            for g in ("gate_oacca", "gate_oacca_teacher"):
                lab.setdefault(g + "_rate", []).append(100 * d[g].mean())
                lab.setdefault(g + "_acc", []).append(100 * (d[g.replace("gate", "lab")] == y)[d[g]].mean())
        acc = {k: np.array(v) for k, v in acc.items()}
        lab = {k: np.array(v) for k, v in lab.items()}
        report += [f"## {name}（n = {n}）", "",
                   "| 宿主 | 宿主 | 只替换 | 只融合 | 完整 | 只替换−宿主 | 只融合−宿主 | 完整−只融合 | 完整−只替换 | 归类 |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
        for host, (h, rep, fus, full) in CELLS.items():
            diffs = {}
            for key, (a, b) in dict(rep_h=(rep, h), fus_h=(fus, h), full_fus=(full, fus), full_rep=(full, rep),
                                    full_h=(full, h)).items():
                st = paired(acc[a], acc[b])
                diffs[key] = st
                summary.append(dict(dataset=name, host=host, comparison=key, **st))
            g = diffs["full_h"]["mean_diff"]
            r_, f_ = diffs["rep_h"]["mean_diff"], diffs["fus_h"]["mean_diff"]
            if g <= 1:
                kind = "无收益"
            elif r_ >= 0.7 * g and f_ >= 0.7 * g:
                kind = "重叠"
            elif r_ >= 0.7 * g:
                kind = "以伪标签为主"
            elif f_ >= 0.7 * g:
                kind = "以融合为主"
            else:
                kind = "互补"
            fmt = lambda st: f"{st['mean_diff']:+.2f}（p = {st['p_value']:.2g}）"
            report.append(f"| {host} | {acc[h].mean():.2f} | {acc[rep].mean():.2f} | {acc[fus].mean():.2f} | {acc[full].mean():.2f} | "
                          f"{fmt(diffs['rep_h'])} | {fmt(diffs['fus_h'])} | {fmt(diffs['full_fus'])} | {fmt(diffs['full_rep'])} | {kind} |")
            for m in (h, rep, fus, full):
                rows += [dict(dataset=name, subject=i + 1, method=m, acc_unseen=v) for i, v in enumerate(acc[m])]
        report += ["", "宿主实际使用的伪标签准确率（全类试次，%）："]
        for k in LABELS:
            report.append(f"- {k}：{lab[k].mean():.2f}")
        for g in ("gate_oacca", "gate_oacca_teacher"):
            report.append(f"- {g}：通过率 {lab[g + '_rate'].mean():.1f}%，通过试次的标签准确率 {np.nanmean(lab[g + '_acc']):.2f}%")
        for host, (h, rep, _, _), (lh, lr) in (("OACCA", CELLS["OACCA"], ("lab_oacca", "lab_oacca_teacher")),
                                               ("OAECA", CELLS["OAECA"], ("lab_oaeca_m", "lab_oaeca_prior"))):
            rho = spearmanr(lab[lr] - lab[lh], acc[rep] - acc[h])
            report.append(f"- {host}：伪标签准确率提升与只替换带来的准确率提升，被试间 Spearman ρ = {rho.statistic:.2f}（p = {rho.pvalue:.2g}）")
        report.append("")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    write_csv(RESULTS / "pseudolabel_accuracy.csv", list(lab_rows[0]), lab_rows)
    write_csv(RESULTS / "summary.csv", list(summary[0]), summary)
    (RESULTS / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (RESULTS / "config.json").write_text(json.dumps(dict(window=0.5, seeds=list(range(10)), datasets=DATASETS,
                                                         cells=CELLS, labels=LABELS, segments=SEGMENTS), indent=2))
    print("\n".join(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize()
        return
    setup()
    if args.mode == "pilot":
        for job in (("Benchmark", 1), ("Wearable", 1)):
            started = perf_counter()
            run_job(job)
            print(f"T17 pilot {job} | {perf_counter() - started:.1f}s", flush=True)
        return
    jobs = [(n, s) for n, size in DATASETS.items() for s in range(1, size + 1)]
    print(f"T17 | CPU | 开始 {len(jobs)} 个任务", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs, chunksize=1):
            pass
    summarize()


if __name__ == "__main__":
    main()
