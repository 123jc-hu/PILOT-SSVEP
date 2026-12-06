"""T14：先验老师加 ±4 ms 单试次延迟搜索。只在 BETA、Wearable 湿电极（判据）与 UCSD（描述）上运行，不读取 Benchmark。

带搜索的老师与 T02h 的 on_dual 只有一处不同：凡是老师给试次打分（输出得分、适应时生成伪标签），都取
Δ = {−4, 0, +4} ms 三个平移中的最高分；更新模型时的类平均仍用 δ = 0 的数据。宿主（OACCA、OAECA）不变，只换老师。
对照组（不带搜索）读取 T05–T10 已保存的逐试次预测。
"""

import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts.t02d_latent_cir import lowrank_r, solve_w
from scripts.t02f_online_tta import EVERY, class_means
from scripts.wp1_summarize import paired
from ssvep1 import beta, data, oacca, oaeca, ucsd, wearable
from ssvep1.cir import _design, cir_scores
from ssvep1.fbcca import fbcca_scores

DATASETS = ("BETA", "Wearable", "UCSD")
assert "Benchmark" not in DATASETS            # 假设来自 Benchmark，检验不得使用它
WINDOWS = (0.3, 0.5, 0.7, 1.0)
DELTAS = (-4, 0, 4)
LATENCY = {"BETA": data.LATENCY, "UCSD": ucsd.LATENCY, "Wearable": wearable.LATENCY}
N_CLASSES = {"BETA": 40, "UCSD": 12, "Wearable": 12}
NEW = ("on_dual_s", "oacca_teacher_s", "fuse_teacher_s", "oaeca_prior_s", "fuse_prior_s")
OLD = ("oacca", "oaeca_m", "on_dual", "oacca_teacher", "fuse_teacher", "oaeca_prior", "fuse_prior")
RESULTS = ROOT / "results/t14"
PREDICTIONS = data.CACHE.parent / "results/t14"
GROUP = {}


def shifted_latency(name, delta):
    return round(LATENCY[name] + delta / 1000, 4)


def load_shift(name, window, delta):
    """δ = 0 用 T10 的数据；其余平移按同一流程在内存中重新预处理（4 ms = 1 个采样点）。"""
    if delta == 0:
        return t10.load_dataset(name, window).x
    lat = shifted_latency(name, delta)
    if name == "BETA":
        return beta.load_all(window, lat)[0]
    if name == "UCSD":
        return np.stack([ucsd.preprocess(ucsd.subject_trials(i)[0], window, lat) for i in range(1, ucsd.N_SUBJECTS + 1)])
    return np.stack([data.preprocess(wearable.subject_trials(i, "wet")[0], window, lat)
                     for i in range(1, wearable.N_SUBJECTS + 1)])


def search_scores(xs, w, r, f, p):
    """xs：各平移下同一批试次的列表。返回 (逐类最高分, 每个试次预测类所用的平移下标)。"""
    stacked = np.stack([cir_scores(x, w, r, f, p) for x in xs])          # (D, n, F)
    best = stacked.max(0)
    pick = stacked[:, np.arange(stacked.shape[1]), best.argmax(1)].argmax(0)
    return best, pick


def adapt_s(xs, x0, fb, w, r, basis, f, p):
    """同 t02h.adapt(…, "dual")，只是打分改用搜索打分；类平均用 δ = 0 的数据 x0。"""
    r0 = r
    for _ in range(t02h.ROUNDS):
        sc, _ = search_scores(xs, w, r, f, p)
        pred = np.where(t02h.reliability(sc) >= t02h.reliability(fb), sc.argmax(1), fb.argmax(1))
        classes, means = class_means(x0, pred)
        design = _design(f[classes], p[classes], x0.shape[-1])
        w = solve_w(means, r, design)
        r = lowrank_r(means, w, r0, basis, design)
    return w, r


def dual_scores_s(xs, x0, fb, w, r, basis, f, p):
    """同 t07.dual_scores，打分改用搜索打分。xs、x0、fb 已按呈现顺序排列。"""
    n = len(x0)
    scores, picks = np.empty((n, len(f))), np.empty(n, dtype=int)
    model = (w, r)
    for i in range(0, n, EVERY):
        if i:
            model = adapt_s([x[:i] for x in xs], x0[:i], fb[:i], w, r, basis, f, p)
        nxt = slice(i, i + EVERY)
        scores[nxt], picks[nxt] = search_scores([x[nxt] for x in xs], *model, f, p)
    return scores, picks


def reference(name, window, subject):
    """对照组（不带搜索）的已保存预测。"""
    if window == 0.5:
        ref = t10.saved_predictions(name, subject)
        if name == "Wearable":
            with np.load(t10.prediction_path(name, 0.5, subject)) as extra:
                assert np.array_equal(extra["orders"], ref["orders"])
                ref["fuse_teacher"] = extra["fuse_teacher"]
        return ref
    with np.load(t10.prediction_path(name, window, subject)) as saved:
        return {k: saved[k] for k in saved.files}


def run_subject(subject):
    name, window, xs_all, ds, priors = GROUP["name"], GROUP["window"], GROUP["xs"], GROUP["ds"], GROUP["priors"]
    started = perf_counter()
    f, p, orders = ds.freqs, ds.phases, ds.orders
    w, r, basis = priors[subject]
    x0 = xs_all[DELTAS.index(0)][subject]
    fb = fbcca_scores(x0.astype(np.float64), f)
    ca, ea = oacca.prepare_trials(x0, f, p), oaeca.prepare_trials(x0, f, p, t10.NEIGHBORS[name])
    pred = {m: np.empty(orders.shape, dtype=np.uint8) for m in NEW}
    pick = np.empty(orders.shape, dtype=np.int8)
    for i, order in enumerate(orders):
        dual, pick[i] = dual_scores_s([x[subject][order] for x in xs_all], x0[order], fb[order], w, r, basis, f, p)
        taught = oacca.score_stream(ca, order, teacher=dual.argmax(1))
        prior = oaeca.score_stream(ea, order, baseline=dual)
        for key, sc in (("on_dual_s", dual), ("oacca_teacher_s", taught), ("fuse_teacher_s", t07.zscore(dual) + t07.zscore(taught)),
                        ("oaeca_prior_s", prior), ("fuse_prior_s", t07.zscore(dual) + t07.zscore(prior))):
            assert np.isfinite(sc).all(), (name, window, subject + 1, key)
            pred[key][i] = sc.argmax(1)
    ref = reference(name, window, subject + 1)
    assert np.array_equal(ref["orders"], orders) and np.array_equal(ref["y"], ds.y[orders])
    out = dict(orders=orders, y=ds.y[orders], delta_pick=np.array(DELTAS)[pick], **pred,
               **{m: ref[m] for m in OLD})
    path = PREDICTIONS / name / f"tw{window}" / f"S{subject + 1}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    print(f"T14 {name} {window}s S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)
    return subject


def prepare_group(name, window):
    ds = t10.load_dataset(name, window)
    xs = [ds.x if d == 0 else load_shift(name, window, d) for d in DELTAS]
    for x in xs:
        assert x.shape == ds.x.shape
    priors = {}
    for _, train, test in ds.folds:
        prior = t10.fit_prior(ds, train)
        for s in test:
            priors[s] = prior
    GROUP.update(name=name, window=window, xs=xs, ds=ds, priors=priors)


def run(workers, subjects=None):
    for name in DATASETS:
        for window in WINDOWS:
            prepare_group(name, window)
            todo = [s for s in (subjects or range(t10.SUBJECTS[name]))
                    if not (PREDICTIONS / name / f"tw{window}" / f"S{s + 1}.npz").exists()]
            with mp.get_context("fork").Pool(workers) as pool:
                pool.map(run_subject, todo, chunksize=1)


def itr(acc, n, window):
    bits = np.log2(n) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / (n - 1))) / np.log(2)
    return np.where(acc < 1 / n, 0, 60 * bits / (window + 0.5))


def collect():
    rows, picks = [], []
    for name in DATASETS:
        unseen_set = t10.load_dataset(name, 0.5).unseen
        for window in WINDOWS:
            for s in range(1, t10.SUBJECTS[name] + 1):
                d = np.load(PREDICTIONS / name / f"tw{window}" / f"S{s}.npz")
                unseen = np.isin(d["y"], unseen_set)
                for m in NEW + OLD:
                    correct = d[m] == d["y"]
                    acc_all = correct.mean(1).mean()
                    rows.append(dict(dataset=name, window=window, subject=s, method=m, acc_unseen=correct[unseen].mean(),
                                     acc_all=acc_all, itr=float(np.mean(itr(correct.mean(1), N_CLASSES[name], window)))))
                vals, cnt = np.unique(d["delta_pick"], return_counts=True)
                picks.append(dict(dataset=name, window=window, subject=s, **{f"delta_{v:+d}": c / d["delta_pick"].size
                                                                             for v, c in zip(vals, cnt)}))
    return rows, picks


def summarize():
    rows, picks = collect()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for fname, table in (("per_subject.csv", rows), ("delta_choice.csv", picks)):
        keys = list(dict.fromkeys(k for r in table for k in r))
        with (RESULTS / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval=0)
            w.writeheader()
            w.writerows(table)
    get = lambda name, window, m, key="acc_unseen": np.array([r[key] for r in sorted(rows, key=lambda r: r["subject"])
                                                              if r["dataset"] == name and r["window"] == window and r["method"] == m])
    summary, lines = [], ["# T14 先验老师加 ±4 ms 单试次延迟搜索", "",
                          "BETA（n = 70）、Wearable 湿电极（n = 102）为判据数据集，UCSD（n = 10）只作描述；不使用 Benchmark。"
                          "未见目标准确率，每名被试先在 10 种顺序上平均；配对双侧 Wilcoxon。", ""]
    for name in DATASETS:
        for window in WINDOWS:
            for m in NEW + OLD:
                summary.append(dict(dataset=name, window=window, method=m, acc_unseen=get(name, window, m).mean(),
                                    acc_all=get(name, window, m, "acc_all").mean(), itr=get(name, window, m, "itr").mean()))
    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    def test(name, window, a, b, th):
        s = paired(get(name, window, a), get(name, window, b))
        return s, (s["mean_diff"] >= th and (s["p_value"] < 0.05 if th > 0 else True))

    fmt = lambda s: f"{100 * s['mean_diff']:+.2f}（p = {s['p_value']:.3g}，{s['wins']}/{s['ties']}/{s['losses']}）"
    gates = {"H1": (0.7, "fuse_prior_s", "fuse_prior", 0.02), "H2": (1.0, "fuse_prior_s", "oaeca_m", 0.02),
             "H3": (0.5, "fuse_prior_s", "fuse_prior", 0.0)}
    verdict = {}
    lines += ["## 判据", "", "| 判据 | 内容 | BETA | Wearable 湿电极 | 判定 |", "|---|---|---|---|---|"]
    for g, (window, a, b, th) in gates.items():
        res = [test(name, window, a, b, th) for name in ("BETA", "Wearable")]
        verdict[g] = all(ok for _, ok in res)
        rule = f"{window} s：`{a}` − `{b}` ≥ {100 * th:.0f} 点" + ("且 p < 0.05" if th > 0 else "（不要求显著）")
        lines.append(f"| {g} | {rule} | {fmt(res[0][0])} | {fmt(res[1][0])} | {'通过' if verdict[g] else '不通过'} |")
    decision = ("H1 与 H3 均通过：`fuse_prior_s` 取代 `fuse_prior` 成为主方法，延迟搜索写入方法部分。" if verdict["H1"] and verdict["H3"]
                else "H1 或 H3 未通过：主方法不变，延迟搜索只在讨论中作为 Benchmark 上的开发观察报告。")
    lines += ["", f"**决策**：{decision}H2 单独报告，不影响决策。", "", "## 各窗长的未见目标准确率（%，描述）", ""]
    show = ("on_dual", "on_dual_s", "oacca", "oacca_teacher", "oacca_teacher_s", "oaeca_m", "fuse_prior", "fuse_prior_s")
    for name in DATASETS:
        lines += [f"### {name}", "", "| 方法 | " + " | ".join(f"{w} s" for w in WINDOWS) + " |", "|---|" + "---|" * len(WINDOWS)]
        for m in show:
            lines.append(f"| {m} | " + " | ".join(f"{100 * get(name, w, m).mean():.2f}" for w in WINDOWS) + " |")
        lines += ["", "`fuse_prior_s` − `fuse_prior`：" + "；".join(f"{w} s {fmt(test(name, w, 'fuse_prior_s', 'fuse_prior', 0)[0])}" for w in WINDOWS), ""]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = perf_counter()
    if args.mode == "pilot":
        for name in DATASETS:
            for window in (0.5, 1.0):
                prepare_group(name, window)
                tick = perf_counter()
                run_subject(0)
                print(f"T14 pilot {name} {window}s | {perf_counter() - tick:.1f}s", flush=True)
        return
    if args.mode == "full":
        print("T14 | CPU | 开始", flush=True)
        run(args.workers)
        (RESULTS / "config.json").parent.mkdir(parents=True, exist_ok=True)
        (RESULTS / "config.json").write_text(json.dumps(dict(
            datasets=DATASETS, windows=WINDOWS, deltas_ms=DELTAS, latency=LATENCY, update_every=EVERY,
            rounds=t02h.ROUNDS, seeds=list(map(int, t10.t05.SEEDS)), comparators="T05–T10 已保存的逐试次预测",
            elapsed_seconds=perf_counter() - started), indent=2, ensure_ascii=False), encoding="utf-8")
    summarize()
    print(f"T14 | 完成 | {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
