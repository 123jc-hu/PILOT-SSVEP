"""T20 C 组：连续频段外推（C1）、只用源数据的事前检验（C2，判据 R1）、起始感知设计矩阵（C3，判据 O1）。

任务说明 docs/tasks/T20_review2_analyses.md。协议同 T10。
- C1：Benchmark/BETA 最高 10 个频率、UCSD/Wearable 最高 3 个频率为未见；先验只用其余目标拟合。0.5 s。
- C2：每折对每名源被试，用其余源被试拟合先验（只用已见目标），在线回放 PILOT-OAECA 与 OAECA-M（呈现顺序种子 0–2），
  只在已见目标上计分，得到该折的预测收益；与该折测试被试的实际未见目标收益（T10 已存）比较。
- C3：生成模板时把刺激开始前的回归量置零（`stimulus_harmonics` 的包装），重新拟合先验；Benchmark、BETA，0.3 与 0.5 s。
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts.t20_group_a import fit_prior_targets
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import cir as cirmod
from ssvep1 import data, models, oaeca
from ssvep1.cir import cir_scores
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t20/C"
PREDICTIONS = data.CACHE.parent / "results/t20/C"
DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable")
C3_DATASETS = ("Benchmark", "BETA")
C3_WINDOWS = (0.3, 0.5)
DATA = {}
_ORIGINAL_HARMONICS = models.stimulus_harmonics


def onset_aware_harmonics(freqs, phases, n, kernel, n_harm):
    """与 models.stimulus_harmonics 相同，但刺激开始前（τ < 0）的回归量置零。"""
    out = _ORIGINAL_HARMONICS(freqs, phases, n, kernel, n_harm)
    t = models.LATENCY + (np.arange(n + kernel - 1) - (kernel - 1)) / models.FS
    out[..., torch.from_numpy(t < 0)] = 0
    return out


def extrap_unseen(ds):
    """最高的若干个频率：40 目标取 10 个，12 目标取 3 个。"""
    k = 10 if len(ds.freqs) == 40 else 3
    return np.sort(np.argsort(ds.freqs)[-k:])


def online_pair(ds, subject, prior, orders, n_neig):
    """返回 (PILOT-OAECA, OAECA-M, cir) 的预测，形状 (顺序, 试次)。"""
    x, f, p = ds.x[subject], ds.freqs, ds.phases
    fb = fbcca_scores(x.astype(np.float64), f)
    ea = oaeca.prepare_trials(x, f, p, n_neig)
    fuse, plain = np.empty(orders.shape, dtype=np.int16), np.empty(orders.shape, dtype=np.int16)
    for i, o in enumerate(orders):
        dual = t07.dual_scores(x[o], fb[o], *prior, f, p)
        fuse[i] = (t07.zscore(dual) + t07.zscore(oaeca.score_stream(ea, o, baseline=dual))).argmax(1)
        plain[i] = oaeca.score_stream(ea, o).argmax(1)
    return fuse, plain, cir_scores(x, *prior[:2], f, p).argmax(1)[orders]


# ---------- C1 ----------
def c1_job(job):
    name, subject = job
    out = PREDICTIONS / "C1" / f"{name}_S{subject + 1}.npz"
    if out.exists():
        return
    ds = DATA[name, 0.5]
    unseen = extrap_unseen(ds)
    seen = np.setdiff1d(np.arange(len(ds.freqs)), unseen)
    train = next(tr for _, tr, te in ds.folds if subject in te)
    prior = fit_prior_targets(ds, train, seen)
    fuse, _, cir = online_pair(ds, subject, prior, ds.orders, t10.NEIGHBORS[name])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, orders=ds.orders, y=ds.y[ds.orders], unseen=unseen, fuse_prior=fuse, cir=cir)


# ---------- C2 ----------
def c2_job(job):
    """一折中一名源被试：用其余源被试拟合先验，回放 3 种顺序，只在已见目标上计分。"""
    name, fold, s = job
    out = PREDICTIONS / "C2" / f"{name}_fold{fold}_S{s + 1}.npz"
    if out.exists():
        return
    ds = DATA[name, 0.5]
    train = ds.folds[fold][1]
    rest = [t for t in train if t != s]
    assert s in train and s not in rest and not set(rest) & set(ds.folds[fold][2])
    seen = np.setdiff1d(np.arange(len(ds.freqs)), ds.unseen)
    prior = fit_prior_targets(ds, rest, seen)
    orders = ds.orders[:3]
    fuse, plain, _ = online_pair(ds, s, prior, orders, t10.NEIGHBORS[name])
    y = ds.y[orders]
    sm = ~np.isin(y, ds.unseen)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, gain=(fuse == y)[sm].mean() - (plain == y)[sm].mean())


# ---------- C3 ----------
def c3_job(job):
    name, window, subject = job
    out = PREDICTIONS / "C3" / f"{name}_w{window}_S{subject + 1}.npz"
    if out.exists():
        return
    assert models.stimulus_harmonics is onset_aware_harmonics or cirmod.stimulus_harmonics is onset_aware_harmonics
    ds = DATA[name, window]
    train = next(tr for _, tr, te in ds.folds if subject in te)
    prior = t10.fit_prior(ds, train)
    fuse, _, cir = online_pair(ds, subject, prior, ds.orders, t10.NEIGHBORS[name])
    on_dual = np.empty(ds.orders.shape, dtype=np.int16)
    x = ds.x[subject]
    fb = fbcca_scores(x.astype(np.float64), ds.freqs)
    for i, o in enumerate(ds.orders):
        on_dual[i] = t07.dual_scores(x[o], fb[o], *prior, ds.freqs, ds.phases).argmax(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, orders=ds.orders, y=ds.y[ds.orders], unseen=ds.unseen, fuse_prior=fuse, cir=cir, on_dual=on_dual)


def baseline(name, window, subject):
    """原设计（稳态延续）的 T10 预测。"""
    if window == 0.5:
        return t10.saved_predictions(name, subject)
    with np.load(t10.prediction_path(name, window, subject)) as d:
        return {k: d[k] for k in d.files}


def acc_unseen(pred, y, unseen):
    u = np.isin(y, unseen)
    return (pred == y)[u].mean()


def summarize():
    RESULTS.mkdir(parents=True, exist_ok=True)
    lines, rows = ["# T20 C 组", ""], []
    # C1
    lines += ["## C1 连续频段外推（未见目标准确率，%，0.5 s）", "",
              "| 数据集 | FBCCA | pCIR | OAECA-M | PILOT-OAECA | pCIR − FBCCA | PILOT-OAECA − OAECA-M | grid8 下的 PILOT-OAECA − OAECA-M |",
              "|---|---|---|---|---|---|---|---|"]
    for name in DATASETS:
        a = {k: [] for k in ("fbcca", "cir", "oaeca_m", "fuse_prior", "g8_fuse", "g8_oaeca")}
        for s in range(1, t10.SUBJECTS[name] + 1):
            d = np.load(PREDICTIONS / "C1" / f"{name}_S{s}.npz")
            ref = t10.saved_predictions(name, s)
            for k, arr in (("fbcca", ref["fbcca"]), ("oaeca_m", ref["oaeca_m"]), ("cir", d["cir"]), ("fuse_prior", d["fuse_prior"])):
                a[k].append(100 * acc_unseen(arr, d["y"], d["unseen"]))
            a["g8_fuse"].append(100 * acc_unseen(ref["fuse_prior"], ref["y"], DATA[name, 0.5].unseen))
            a["g8_oaeca"].append(100 * acc_unseen(ref["oaeca_m"], ref["y"], DATA[name, 0.5].unseen))
        a = {k: np.array(v) for k, v in a.items()}
        s1, s2 = paired(a["cir"] / 100, a["fbcca"] / 100), paired(a["fuse_prior"] / 100, a["oaeca_m"] / 100)
        lines.append(f"| {name} | {a['fbcca'].mean():.2f} | {a['cir'].mean():.2f} | {a['oaeca_m'].mean():.2f} | {a['fuse_prior'].mean():.2f} | "
                     f"{100 * s1['mean_diff']:+.2f}（p = {s1['p_value']:.2g}） | {100 * s2['mean_diff']:+.2f}（p = {s2['p_value']:.2g}） | "
                     f"{(a['g8_fuse'] - a['g8_oaeca']).mean():+.2f} |")
        rows += [dict(part="C1", dataset=name, method=k, subject=i + 1, value=v) for k, vv in a.items() for i, v in enumerate(vv)]
    # C2
    pred_gain, actual_gain, labels = [], [], []
    for name in DATASETS:
        ds = DATA[name, 0.5]
        for fold, (_, train, test) in enumerate(ds.folds):
            pred_gain.append(100 * np.mean([float(np.load(PREDICTIONS / "C2" / f"{name}_fold{fold}_S{s + 1}.npz")["gain"]) for s in train]))
            actual = []
            for s in test:
                ref = t10.saved_predictions(name, s + 1)
                actual.append(acc_unseen(ref["fuse_prior"], ref["y"], ds.unseen) - acc_unseen(ref["oaeca_m"], ref["y"], ds.unseen))
            actual_gain.append(100 * np.mean(actual))
            labels.append(f"{name}_fold{fold}")
    rho = spearmanr(pred_gain, actual_gain)
    r1 = rho.statistic >= 0.5 and rho.pvalue < 0.05
    lines += ["", "## C2 只用源数据的事前检验", "",
              f"- 折数 {len(pred_gain)}；预测收益（源被试已见目标）与实际收益（测试被试未见目标）的 Spearman ρ = {rho.statistic:.2f}（p = {rho.pvalue:.3g}）",
              f"- **R1 {'通过' if r1 else '不通过'}**（ρ ≥ 0.5 且 p < 0.05）", ""]
    rows += [dict(part="C2", dataset=l, method="pred_gain", subject=0, value=p) for l, p in zip(labels, pred_gain)]
    rows += [dict(part="C2", dataset=l, method="actual_gain", subject=0, value=a) for l, a in zip(labels, actual_gain)]
    # C3
    lines += ["## C3 起始感知设计（未见目标准确率，%）", "",
              "| 数据集 | 窗长 | pCIR 原 | pCIR 起始感知 | 差 | pCIR-OA 原 | 起始感知 | PILOT-OAECA 原 | 起始感知 | 差 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    o1 = []
    for name in C3_DATASETS:
        for w in C3_WINDOWS:
            a = {k: [] for k in ("cir", "cir_o", "on_dual", "on_dual_o", "fuse_prior", "fuse_prior_o")}
            for s in range(1, t10.SUBJECTS[name] + 1):
                d = np.load(PREDICTIONS / "C3" / f"{name}_w{w}_S{s}.npz")
                ref = baseline(name, w, s)
                for k in ("cir", "on_dual", "fuse_prior"):
                    a[k].append(100 * acc_unseen(ref[k], ref["y"], d["unseen"]))
                    a[k + "_o"].append(100 * acc_unseen(d[k], d["y"], d["unseen"]))
            a = {k: np.array(v) for k, v in a.items()}
            sc, sf = paired(a["cir_o"] / 100, a["cir"] / 100), paired(a["fuse_prior_o"] / 100, a["fuse_prior"] / 100)
            if w == 0.5:
                o1.append(sc["mean_diff"] * 100 >= 2 and sc["p_value"] < 0.05)
            lines.append(f"| {name} | {w} | {a['cir'].mean():.2f} | {a['cir_o'].mean():.2f} | {100 * sc['mean_diff']:+.2f}（p = {sc['p_value']:.2g}） | "
                         f"{a['on_dual'].mean():.2f} | {a['on_dual_o'].mean():.2f} | {a['fuse_prior'].mean():.2f} | {a['fuse_prior_o'].mean():.2f} | "
                         f"{100 * sf['mean_diff']:+.2f}（p = {sf['p_value']:.2g}） |")
            rows += [dict(part="C3", dataset=f"{name}_w{w}", method=k, subject=i + 1, value=v) for k, vv in a.items() for i, v in enumerate(vv)]
    lines += ["", f"**O1 {'通过' if all(o1) else '不通过'}**（0.5 s 时两个数据集的 pCIR 都提高 ≥ 2 个点且 p < 0.05）"]
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def setup(windows=(0.5,)):
    for name in DATASETS:
        for w in windows:
            if name in C3_DATASETS or w == 0.5:
                DATA[name, w] = t10.load_dataset(name, w)


def patch_onset():
    """C3：之后拟合与打分都使用起始感知的回归量（cir 模块按名字引用，两处都替换）。"""
    models.stimulus_harmonics = onset_aware_harmonics
    cirmod.stimulus_harmonics = onset_aware_harmonics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    setup(C3_WINDOWS)
    if args.mode == "summarize":
        summarize()
        return
    c2_jobs = [(n, k, s) for n in DATASETS for k, (_, train, _) in enumerate(DATA[n, 0.5].folds) for s in train]
    if args.mode == "pilot":
        for fn, job in ((c1_job, ("Benchmark", 0)), (c2_job, c2_jobs[0]), (c2_job, [j for j in c2_jobs if j[0] == "Wearable"][0])):
            t = perf_counter()
            fn(job)
            print(f"T20-C pilot {fn.__name__} {job} | {perf_counter() - t:.1f}s", flush=True)
        patch_onset()
        t = perf_counter()
        c3_job(("Benchmark", 0.5, 0))
        print(f"T20-C pilot c3 | {perf_counter() - t:.1f}s", flush=True)
        return
    print(f"T20-C | CPU | 开始（C2 共 {len(c2_jobs)} 个源被试任务）", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for fn, jobs in ((c1_job, [(n, s) for n in DATASETS for s in range(t10.SUBJECTS[n])]), (c2_job, c2_jobs)):
            for _ in pool.imap_unordered(fn, jobs, chunksize=1):
                pass
            print(f"T20-C {fn.__name__} 完成", flush=True)
    patch_onset()  # 之后新建的进程池继承替换后的模块
    with mp.get_context("fork").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(c3_job, [(n, w, s) for n in C3_DATASETS for w in C3_WINDOWS for s in range(t10.SUBJECTS[n])], chunksize=1):
            pass
    print("T20-C c3_job 完成", flush=True)
    summarize()


if __name__ == "__main__":
    main()
