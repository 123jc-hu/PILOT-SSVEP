"""T20 B 组：OAECA-M 邻域数的嵌套选择（B1）、非均衡目标流（B2）、受控标签准确率的剂量—反应（B3）。

任务说明 docs/tasks/T20_review2_analyses.md。0.5 s，协议同 T10。
- B1：可穿戴湿电极。每折在源被试上选 N_neig ∈ {3, 5, 7}（按任务说明，以源被试的 OAECA-M 未见准确率为准；
  只用于加强基线，不进入本文方法），再在测试被试上重跑 OAECA-M 与 PILOT-OAECA（同一邻域数）。
- B2：每名被试、每个种子，按类分层、无放回地抽取约原长 60% 的试次构成试次流：(a) Zipf(s=1)，目标排名按种子随机；
  (b) 未见目标权重为已见的 1/4；另加 (c) 均匀权重的同长度对照，用来区分"非均衡"与"变短"的影响。
- B3：伪标签以概率 q 取真实标签，否则随机换成一个错误标签，喂给 OACCA（teacher=）和 OAECA（独热编码作清洗基线）。
真实标签只用于构造 B3 的输入和事后统计。
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data, oacca, oaeca
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t20/B"
PREDICTIONS = data.CACHE.parent / "results/t20/B"
NEIG_GRID = (3, 5, 7)
B2_DATASETS = ("Benchmark", "BETA", "Wearable")
B2_SETTINGS = ("zipf", "unseen_quarter", "uniform")
B2_FRACTION = 0.6
Q_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
DATA, PRIORS, NEIG = {}, {}, {}


def prior_for(name, subject):
    ds = DATA[name]
    fold = next(i for i, (_, _, te) in enumerate(ds.folds) if subject in te)
    if (name, fold) not in PRIORS:
        PRIORS[name, fold] = t10.fit_prior(ds, ds.folds[fold][1])
    return PRIORS[name, fold]


def unseen_acc(pred, y, unseen):
    u = np.isin(y, unseen)
    return (pred == y)[..., u].mean() if pred.ndim == 1 else np.mean([(p == yy)[np.isin(yy, unseen)].mean() for p, yy in zip(pred, y)])


# ---------- B1 ----------
def b1_source_job(job):
    """源被试 s 在邻域数 n 下的 OAECA-M 未见准确率（10 种顺序平均）。"""
    s, n = job
    ds = DATA["Wearable"]
    ea = oaeca.prepare_trials(ds.x[s], ds.freqs, ds.phases, n)
    accs = [unseen_acc(oaeca.score_stream(ea, o).argmax(1), ds.y[o], ds.unseen) for o in ds.orders]
    return (s, n), float(np.mean(accs))


def b1_test_job(job):
    subject, n = job  # 邻域数随任务传入（进程池在选择之前已 fork）
    out = PREDICTIONS / "B1" / f"S{subject + 1}.npz"
    if out.exists():
        return
    ds = DATA["Wearable"]
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    w, r, basis = prior_for("Wearable", subject)
    fb = fbcca_scores(x.astype(np.float64), f)
    ea = oaeca.prepare_trials(x, f, p, n)
    pred = {k: np.empty(orders.shape, dtype=np.int16) for k in ("oaeca_m", "fuse_prior")}
    for i, o in enumerate(orders):
        dual = t07.dual_scores(x[o], fb[o], w, r, basis, f, p)
        plain = oaeca.score_stream(ea, o)
        prior = oaeca.score_stream(ea, o, baseline=dual)
        pred["oaeca_m"][i] = plain.argmax(1)
        pred["fuse_prior"][i] = (t07.zscore(dual) + t07.zscore(prior)).argmax(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, orders=orders, y=ds.y[orders], n_neig=n, **pred)


# ---------- B2 ----------
def b2_stream(name, subject, setting, seed):
    """按类分层、无放回地抽取该被试自己的试次，总数为原长的 60%，再随机排序。
    每类的抽取比例与目标权重成正比（超过 1 的截断为 1，再用二分法调整比例使总数为 60%），
    这样 (b) 中未见与已见目标的出现率之比精确为 1/4。"""
    ds = DATA[name]
    rng = np.random.default_rng([B2_DATASETS.index(name), subject, B2_SETTINGS.index(setting), seed])
    n_cls = len(ds.freqs)
    if setting == "zipf":
        w_cls = 1.0 / (rng.permutation(n_cls) + 1)
    elif setting == "unseen_quarter":
        w_cls = np.where(np.isin(np.arange(n_cls), ds.unseen), 0.25, 1.0)
    else:
        w_cls = np.ones(n_cls)
    counts = np.bincount(ds.y, minlength=n_cls)
    target = B2_FRACTION * len(ds.y)
    lo, hi = 0.0, 1.0 / w_cls.min()
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (np.minimum(1, mid * w_cls) * counts).sum() < target else (lo, mid)
    k = np.round(np.minimum(1, hi * w_cls) * counts).astype(int)
    picked = np.concatenate([rng.choice(np.flatnonzero(ds.y == c), size=k[c], replace=False) for c in range(n_cls)])
    return rng.permutation(picked)


def b2_job(job):
    name, subject = job
    out = PREDICTIONS / "B2" / f"{name}_S{subject + 1}.npz"
    if out.exists():
        return
    ds = DATA[name]
    x, f, p = ds.x[subject], ds.freqs, ds.phases
    w, r, basis = prior_for(name, subject)
    fb = fbcca_scores(x.astype(np.float64), f)
    ca, ea = oacca.prepare_trials(x, f, p), oaeca.prepare_trials(x, f, p, t10.NEIGHBORS[name])
    res = {}
    for setting in B2_SETTINGS:
        for seed in range(10):
            o = b2_stream(name, subject, setting, seed)
            dual = t07.dual_scores(x[o], fb[o], w, r, basis, f, p)
            preds = dict(
                oacca=oacca.score_stream(ca, o).argmax(1),
                oacca_teacher=oacca.score_stream(ca, o, teacher=dual.argmax(1)).argmax(1),
                oaeca_m=oaeca.score_stream(ea, o).argmax(1),
                fuse_prior=(t07.zscore(dual) + t07.zscore(oaeca.score_stream(ea, o, baseline=dual))).argmax(1))
            for k, v in preds.items():
                res[f"{setting}_{seed}_{k}"] = v
            res[f"{setting}_{seed}_order"] = o
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, y=ds.y, unseen=ds.unseen, **res)


# ---------- B3 ----------
def noisy_labels(y, q, rng, n_cls):
    """以概率 q 保留真实标签，否则均匀换成另一个类别。"""
    keep = rng.random(len(y)) < q
    wrong = (y + rng.integers(1, n_cls, len(y))) % n_cls
    return np.where(keep, y, wrong)


def b3_job(job):
    name, subject = job
    out = PREDICTIONS / "B3" / f"{name}_S{subject + 1}.npz"
    if out.exists():
        return
    ds = DATA[name]
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    n_cls = len(f)
    ca, ea = oacca.prepare_trials(x, f, p), oaeca.prepare_trials(x, f, p, t10.NEIGHBORS[name])
    res = {}
    for qi, q in enumerate(Q_GRID):
        for i, o in enumerate(orders):
            rng = np.random.default_rng([B2_DATASETS.index(name), subject, qi, i])
            lab = noisy_labels(ds.y[o], q, rng, n_cls)        # 真实标签只用于构造这一输入
            res[f"q{qi}_{i}_label_acc"] = np.array((lab == ds.y[o]).mean())
            res[f"q{qi}_{i}_oacca"] = oacca.score_stream(ca, o, teacher=lab).argmax(1)
            base = np.zeros((len(o), n_cls))
            base[np.arange(len(o)), lab] = 1.0
            res[f"q{qi}_{i}_oaeca"] = oaeca.score_stream(ea, o, baseline=base).argmax(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, orders=orders, y=ds.y[orders], unseen=ds.unseen, q=np.array(Q_GRID), **res)


# ---------- 汇总 ----------
def summarize():
    RESULTS.mkdir(parents=True, exist_ok=True)
    lines = ["# T20 B 组", ""]
    # B1
    ds = DATA["Wearable"]
    a, b, ns = [], [], []
    for s in range(t10.SUBJECTS["Wearable"]):
        d = np.load(PREDICTIONS / "B1" / f"S{s + 1}.npz")
        a.append(unseen_acc(d["fuse_prior"], d["y"], ds.unseen))
        b.append(unseen_acc(d["oaeca_m"], d["y"], ds.unseen))
        ns.append(int(d["n_neig"]))
    st = paired(np.array(a), np.array(b))
    w1 = st["mean_diff"] * 100 >= 3 and st["p_value"] < 0.05
    lines += ["## B1 OAECA-M 邻域数嵌套选择（Wearable 湿电极）", "",
              f"- 各折选出的邻域数（按被试计数）：{dict(zip(*np.unique(ns, return_counts=True)))}",
              f"- OAECA-M {100 * np.mean(b):.2f}%，PILOT-OAECA {100 * np.mean(a):.2f}%",
              f"- **W1′**：PILOT-OAECA − OAECA-M = {100 * st['mean_diff']:+.2f}（p = {st['p_value']:.3g}，"
              f"{st['wins']}/{st['ties']}/{st['losses']}）**{'通过' if w1 else '不通过'}**", ""]
    # B2
    lines += ["## B2 非均衡目标流（未见目标准确率，%，流长为原长 60%）", "",
              "| 数据集 | 设置 | OACCA | OACCA+T | OAECA-M | PILOT-OAECA | PILOT-OAECA − OAECA-M |", "|---|---|---|---|---|---|---|"]
    rows = []
    for name in B2_DATASETS:
        dsn = DATA[name]
        for setting in B2_SETTINGS:
            acc = {k: [] for k in ("oacca", "oacca_teacher", "oaeca_m", "fuse_prior")}
            for s in range(t10.SUBJECTS[name]):
                d = np.load(PREDICTIONS / "B2" / f"{name}_S{s + 1}.npz")
                for k in acc:
                    v = [(d[f"{setting}_{sd}_{k}"] == dsn.y[d[f"{setting}_{sd}_order"]])[np.isin(dsn.y[d[f"{setting}_{sd}_order"]], dsn.unseen)].mean()
                         for sd in range(10)]
                    acc[k].append(100 * np.nanmean(v))
            acc = {k: np.array(v) for k, v in acc.items()}
            st = paired(acc["fuse_prior"] / 100, acc["oaeca_m"] / 100)
            lines.append(f"| {name} | {setting} | {acc['oacca'].mean():.2f} | {acc['oacca_teacher'].mean():.2f} | {acc['oaeca_m'].mean():.2f} | "
                         f"{acc['fuse_prior'].mean():.2f} | {100 * st['mean_diff']:+.2f}（p = {st['p_value']:.2g}） |")
            rows += [dict(part="B2", dataset=name, setting=setting, method=k, subject=i + 1, acc_unseen=v)
                     for k, vv in acc.items() for i, v in enumerate(vv)]
    # B3
    lines += ["", "## B3 剂量—反应（宿主未见目标准确率，%）", "",
              "| 数据集 | 宿主 | " + " | ".join(f"q={q}" for q in Q_GRID) + " |", "|---|---|" + "---|" * len(Q_GRID)]
    for name in B2_DATASETS:
        dsn = DATA[name]
        for host in ("oacca", "oaeca"):
            means, lab_acc = [], []
            for qi in range(len(Q_GRID)):
                per = []
                for s in range(t10.SUBJECTS[name]):
                    d = np.load(PREDICTIONS / "B3" / f"{name}_S{s + 1}.npz")
                    per.append(100 * np.mean([(d[f"q{qi}_{i}_{host}"] == d["y"][i])[np.isin(d["y"][i], dsn.unseen)].mean() for i in range(10)]))
                    lab_acc.append(float(np.mean([d[f"q{qi}_{i}_label_acc"] for i in range(10)])))
                means.append(np.mean(per))
                rows += [dict(part="B3", dataset=name, setting=f"q={Q_GRID[qi]}", method=host, subject=s + 1, acc_unseen=v) for s, v in enumerate(per)]
            lines.append(f"| {name} | {host} | " + " | ".join(f"{m:.2f}" for m in means) + " |")
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def setup():
    for name in B2_DATASETS:
        DATA[name] = t10.load_dataset(name, 0.5)


def run_b1(pool):
    ds = DATA["Wearable"]
    scores = dict(pool.imap_unordered(b1_source_job, [(s, n) for s in range(t10.SUBJECTS["Wearable"]) for n in NEIG_GRID], chunksize=4))
    for _, train, test in ds.folds:
        best = max(NEIG_GRID, key=lambda n: (np.mean([scores[s, n] for s in train]), -abs(n - 5)))
        for s in test:
            NEIG[s] = best
    for _ in pool.imap_unordered(b1_test_job, [(s, NEIG[s]) for s in range(t10.SUBJECTS["Wearable"])], chunksize=1):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    setup()
    if args.mode == "summarize":
        summarize()
        return
    if args.mode == "pilot":
        for fn, job in ((b1_source_job, (0, 3)), (b2_job, ("Benchmark", 0)), (b3_job, ("Benchmark", 0)), (b2_job, ("Wearable", 0)), (b3_job, ("Wearable", 0))):
            t = perf_counter()
            fn(job)
            print(f"T20-B pilot {fn.__name__} {job} | {perf_counter() - t:.1f}s", flush=True)
        return
    print("T20-B | CPU | 开始", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        run_b1(pool)
        print("T20-B B1 完成", flush=True)
        jobs = [(n, s) for n in B2_DATASETS for s in range(t10.SUBJECTS[n])]
        for fn in (b2_job, b3_job):
            for _ in pool.imap_unordered(fn, jobs, chunksize=1):
                pass
            print(f"T20-B {fn.__name__} 完成", flush=True)
    summarize()


if __name__ == "__main__":
    main()
