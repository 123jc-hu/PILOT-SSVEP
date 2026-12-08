"""T12 阶段 B：本项目协议（同 T10）下的在线 TDCA 家族、教师接入、完美老师上界、伪标签准确率，以及 ott-CCA、CSSFT。

任务说明 docs/tasks/T12_supplementary_baselines.md 第 3、4 节。
- 主窗长 0.5 s：四个数据集，`otdca`、`omstrca`、`omscca`、`otdca_teacher`、`fuse_otdca`，另加描述性的
  只融合对照 `fuse_otdca_plain` = z(on_dual)+z(otdca)（与 T17 的 2×2 口径一致，不增加计算）。
- 0.3、0.7、1.0 s：只跑 `otdca`、`otdca_teacher` 及两种融合，作描述性曲线。
- 完美老师（真实标签作伪标签）只在 0.5 s、Benchmark 和 BETA 上计算，单独存放，不进入方法预测文件。
- ott-CCA、CSSFT：0.5 s、Benchmark 和 BETA（与表 3 中 tt-CCA 的覆盖范围一致）。
每个任务内断言 on_dual 与 T10 保存的预测一致。
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t05_stage_c as c5
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import classical, data, oacca, oaeca
from ssvep1.fbcca import fbcca_scores, sincos_ref
from ssvep1.online_ls import run_stream

RESULTS = ROOT / "results/t12/B"
PREDICTIONS = data.CACHE.parent / "results/t12/B"
DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable")
MAIN = 0.5
CURVE_WINDOWS = (0.3, 0.7, 1.0)
FB = np.arange(1, 6) ** -1.25 + 0.25
CLOSED = ("Benchmark", "BETA")  # 完美老师、ott-CCA、CSSFT


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)


def onehot(labels, n):
    out = np.zeros((len(labels), n))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def fold_of(ds, subject):
    return next(train for _, train, test in ds.folds if subject in test)


def t10_reference(name, window, subject):
    """T10 的参照预测：0.5 s 来自前序任务（t10.saved_predictions），其余窗长来自 T10 自己的文件。"""
    if window == MAIN:
        return t10.saved_predictions(name, subject)
    with np.load(t10.prediction_path(name, window, subject)) as d:
        return {k: d[k] for k in d.files}


def path(kind, name, window, subject):
    return PREDICTIONS / kind / f"{name}_w{window}" / f"S{subject}.npz"


def save(file, **values):
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file.with_suffix(".partial.npz"), **values)
    file.with_suffix(".partial.npz").replace(file)


def run_online(job):
    """在线 TDCA 家族（及 0.5 s 的完美老师）。"""
    name, window, subject = job
    out_file = path("online", name, window, subject + 1)
    if out_file.exists():
        return
    started = perf_counter()
    ds = DATA[name, window]
    w, r, basis = t10.fit_prior(ds, fold_of(ds, subject))
    x, f, p, orders = ds.x[subject], ds.freqs, ds.phases, ds.orders
    saved_dual = t10_reference(name, window, subject + 1)["on_dual"]
    fb = fbcca_scores(x.astype(np.float64), f)
    main = window == MAIN
    methods = ("otdca", "omstrca", "omscca") if main else ("otdca",)
    keys = methods + ("otdca_teacher", "fuse_otdca", "fuse_otdca_plain", "on_dual", "lab_otdca")
    pred = {k: np.empty(orders.shape, dtype=np.int16) for k in keys}
    oracle = {} if not (main and name in CLOSED) else {
        k: np.empty(orders.shape, dtype=np.int16) for k in ("otdca_oracle", "oacca_oracle", "oaeca_oracle")}
    if oracle:
        ca, ea = oacca.prepare_trials(x, f, p), oaeca.prepare_trials(x, f, p, t10.NEIGHBORS[name])
    xt = x.transpose(0, 1, 3, 2)  # (试次, 子带, 采样点, 通道)
    for i, order in enumerate(orders):
        dual = t07.dual_scores(x[order], fb[order], w, r, basis, f, p)
        np.testing.assert_array_equal(dual.argmax(1), saved_dual[i], err_msg=f"{name} S{subject + 1} w{window} on_dual")
        stream = np.ascontiguousarray(xt[order])
        labels = ds.y[order]
        seed = lambda j: np.random.default_rng([DATASETS.index(name), subject, i, int(window * 10), j])
        for j, m in enumerate(methods):
            scores, _, used = run_stream(m, stream, labels, f, p, data.FS, FB, seed(j))
            pred[m][i] = scores.argmax(1)
            if m == "otdca":
                plain, pred["lab_otdca"][i] = scores, used
        taught, _, _ = run_stream("otdca", stream, labels, f, p, data.FS, FB, seed(10), teacher=dual.argmax(1))
        pred["otdca_teacher"][i] = taught.argmax(1)
        pred["fuse_otdca"][i] = (zscore(dual) + zscore(taught)).argmax(1)
        pred["fuse_otdca_plain"][i] = (zscore(dual) + zscore(plain)).argmax(1)
        pred["on_dual"][i] = dual.argmax(1)
        if oracle:  # 真实标签只在这里作为"伪标签"传入，结果单独存放
            sc, _, _ = run_stream("otdca", stream, labels, f, p, data.FS, FB, seed(20), teacher=labels)
            oracle["otdca_oracle"][i] = sc.argmax(1)
            oracle["oacca_oracle"][i] = oacca.score_stream(ca, order, teacher=labels).argmax(1)
            oracle["oaeca_oracle"][i] = oaeca.score_stream(ea, order, baseline=onehot(labels, len(f))).argmax(1)
    save(out_file, orders=orders, y=ds.y[orders], unseen=ds.unseen, **pred)
    if oracle:
        save(path("oracle", name, window, subject + 1), orders=orders, y=ds.y[orders], **oracle)
    print(f"T12-B {name} w{window} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


def ottcca_stream(wide, f, seen, transferred, c0, order):
    """ott-CCA（B07 §2.2.3，thr = 0）：每个试次用 tt-CCA 打分，再把它并入预测类的模板（式 4）。
    朴素扩展：未见类起初没有模板；被预测到时以该试次为初值，从无到有建立。"""
    templates = {c: transferred[i].copy() for i, c in enumerate(seen)}
    counts = dict.fromkeys(seen, c0)
    pred = np.empty(len(order), dtype=np.int16)
    for step, idx in enumerate(order):
        have = np.array(sorted(templates))
        s = classical.ttcca_scores(wide[idx][None], f, have, np.stack([templates[c] for c in have]))[0]
        k = int(s.argmax())
        pred[step] = k
        if k in templates:
            templates[k] = (counts[k] * templates[k] + wide[idx]) / (counts[k] + 1)
            counts[k] += 1
        else:
            templates[k], counts[k] = wide[idx].copy(), 1
    return pred


def cssft_filters(z_mean, f, classes, n_harm=5):
    """迁移被试各子带、各频率的平均信号 → CCA 空间滤波器 (wZ, wY)（E05 式 7）。z_mean: (类别, 子带, C, T)。
    只为迁移被试有数据的类别（已见目标）计算；其余类别不用。"""
    n = z_mean.shape[-1]
    refs = sincos_ref(f, n, n_harm)  # (类别, 2H, T)
    wz = np.zeros(z_mean.shape[:3])
    wy = np.zeros((len(f), z_mean.shape[1], refs.shape[1]))
    for c in classes:
        for k in range(z_mean.shape[1]):
            a = z_mean[c, k].T - z_mean[c, k].T.mean(0)
            b = refs[c].T - refs[c].T.mean(0)
            qa, ra = np.linalg.qr(a)
            qb, rb = np.linalg.qr(b)
            u, _, vh = svd(qa.T @ qb)
            wz[c, k] = np.linalg.solve(ra, u[:, 0])
            wy[c, k] = np.linalg.solve(rb, vh[0])
    return wz, wy, refs


def cssft_scores(x, f, seen, filters, squared=True):
    """E05 式 12–15（FBCCA 版）。式 15 对 Benchmark 用 sign·p² 之和，对 UCSD 直接相加（squared=False，R04）。
    未见类没有迁移滤波器，迁移项记为 0。"""
    wz, wy, refs = filters
    fb = fbcca_scores(x.astype(np.float64), f)          # p'X
    pz = np.zeros_like(fb)
    for c in seen:
        for k in range(x.shape[1]):
            a = np.einsum("nct,c->nt", x[:, k], wz[c, k])
            b = wy[c, k] @ refs[c]
            a = a - a.mean(1, keepdims=True)
            b = b - b.mean()
            pz[:, c] += FB[k] * (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b))
    return np.sign(pz) * pz ** 2 + np.sign(fb) * fb ** 2 if squared else pz + fb


def class_means(xs, y, seen, blocks):
    keep = np.flatnonzero(np.isin(y, seen))
    np.testing.assert_array_equal(y[keep], np.tile(seen, blocks))
    m = np.zeros((40, *xs.shape[1:]))
    m[seen] = xs[keep].reshape(blocks, len(seen), *xs.shape[1:]).mean(0)
    return m


def cssft_transfer_subject(cds, train, squared=True):
    """E05 §2.4(a)：源被试中 FBCCA 已见目标准确率最高的 5 名，各自作迁移被试评估其余源被试，取最优者。只用已见目标。"""
    seen, y, blocks = cds.seen, cds.labels, len(cds.labels) // len(cds.freqs)
    keep = np.isin(y, seen)
    acc = [(fbcca_scores(cds.bands[s][keep].astype(np.float64), cds.freqs).argmax(1) == y[keep]).mean() for s in train]
    candidates = [train[i] for i in np.argsort(acc)[::-1][:5]]
    best, best_acc = None, -1
    for cand in candidates:
        filt = cssft_filters(class_means(cds.bands[cand], y, seen, blocks), cds.freqs, seen)
        a = np.mean([(cssft_scores(cds.bands[s][keep], cds.freqs, seen, filt, squared).argmax(1) == y[keep]).mean()
                     for s in train if s != cand])
        if a > best_acc:
            best, best_acc = cand, a
    return best


def run_closed(job):
    """ott-CCA 与 CSSFT（0.5 s，Benchmark、BETA）。迁移被试随任务传入（进程池在计算迁移被试之前已 fork）。"""
    name, subject, transfer = job
    out_file = path("closed", name, MAIN, subject + 1)
    if out_file.exists():
        return
    started = perf_counter()
    cds = CLOSED_DATA[name]
    fold = cds.fold_by_subject[subject + 1]
    _, train, test = next(e for e in cds.folds if e[0] == fold)
    assert subject in test and subject not in train
    _, _, _, transferred = c5.fit_fold(cds, fold)
    orders = np.stack([c5.order_for(name, s) for s in c5.SEEDS])
    filt = cssft_filters(class_means(cds.bands[transfer], cds.labels, cds.seen, c5.BLOCKS[name]), cds.freqs, cds.seen)
    cssft = cssft_scores(cds.bands[subject], cds.freqs, cds.seen, filt).argmax(1)
    pred = dict(cssft=cssft[orders].astype(np.int16), ottcca=np.empty(orders.shape, dtype=np.int16))
    for i, order in enumerate(orders):
        pred["ottcca"][i] = ottcca_stream(cds.broadband[subject], cds.freqs, cds.seen, transferred, len(train), order)
    save(out_file, orders=orders, y=cds.labels[orders], unseen=cds.unseen, transfer_subject=transfer + 1, **pred)
    print(f"T12-B closed {name} S{subject + 1} | {perf_counter() - started:.1f}s", flush=True)


DATA, CLOSED_DATA, TRANSFER = {}, {}, {}


def setup(windows, closed):
    for name in DATASETS:
        for w in windows:
            DATA[name, w] = t10.load_dataset(name, w)
    if closed:
        for name in CLOSED:
            CLOSED_DATA[name] = c5.load_dataset(name)


def transfer_job(job):
    name, fold = job
    cds = CLOSED_DATA[name]
    train = next(t for f, t, _ in cds.folds if f == fold)
    return (name, fold), cssft_transfer_subject(cds, train)


def compute_transfers(pool):
    """各折的 CSSFT 迁移被试（E05 §2.4(a)），按折并行。"""
    jobs = [(n, f) for n in CLOSED for f, _, _ in CLOSED_DATA[n].folds]
    TRANSFER.update(dict(pool.imap_unordered(transfer_job, jobs)))


def run_all_closed(pool):
    compute_transfers(pool)
    jobs = [(n, s, TRANSFER[n, CLOSED_DATA[n].fold_by_subject[s + 1]]) for n in CLOSED for s in range(t10.SUBJECTS[n])]
    for _ in pool.imap_unordered(run_closed, jobs, chunksize=1):
        pass


def jobs_online(windows):
    return [(n, w, s) for w in windows for n in DATASETS for s in range(t10.SUBJECTS[n])]


def summarize():
    rows, lines = [], ["# T12 阶段 B：本项目协议下的在线 TDCA 家族与教师", "",
                       "未见目标准确率（%），每名被试先在 10 种顺序上平均；配对双侧 Wilcoxon，未做多重比较校正。", ""]
    ref = {}
    for name in DATASETS:
        for w in (MAIN,) + CURVE_WINDOWS:
            acc = {}
            for s in range(1, t10.SUBJECTS[name] + 1):
                f = path("online", name, w, s)
                if not f.exists():
                    break
                d = np.load(f)
                u = np.isin(d["y"], d["unseen"])
                for k in d.files:
                    if k in ("orders", "y", "unseen"):
                        continue
                    acc.setdefault(k, []).append(100 * (d[k] == d["y"])[u].mean())
                t10ref = t10_reference(name, w, s)
                for k in ("fuse_prior", "oaeca_m", "oacca", "oacca_teacher", "oaeca_prior"):
                    acc.setdefault(k, []).append(100 * (t10ref[k] == t10ref["y"])[np.isin(t10ref["y"], d["unseen"])].mean())
                of = path("oracle", name, w, s)
                if of.exists():
                    o = np.load(of)
                    for k in ("otdca_oracle", "oacca_oracle", "oaeca_oracle"):
                        acc.setdefault(k, []).append(100 * (o[k] == o["y"])[u].mean())
                cf = path("closed", name, w, s)
                if cf.exists():
                    c = np.load(cf)
                    for k in ("ottcca", "cssft"):
                        acc.setdefault(k, []).append(100 * (c[k] == c["y"])[u].mean())
            acc = {k: np.array(v) for k, v in acc.items() if len(v) == t10.SUBJECTS[name]}
            if not acc:
                continue
            ref[name, w] = acc
            for k, v in acc.items():
                rows += [dict(dataset=name, window=w, method=k, subject=i + 1, acc_unseen=a) for i, a in enumerate(v)]
    lines += ["| 数据集 | 窗长 | " + " | ".join(("otdca", "otdca_teacher", "fuse_otdca_plain", "fuse_otdca", "fuse_prior",
                                                 "omstrca", "omscca", "ottcca", "cssft")) + " |", "|" + "---|" * 11]
    for (name, w), acc in ref.items():
        cell = lambda k: f"{acc[k].mean():.2f}" if k in acc else "—"
        lines.append(f"| {name} | {w} | " + " | ".join(cell(k) for k in ("otdca", "otdca_teacher", "fuse_otdca_plain", "fuse_otdca",
                                                                        "fuse_prior", "omstrca", "omscca", "ottcca", "cssft")) + " |")
    lines += ["", "## 判据（0.5 s）", ""]
    verdict = {}
    for crit, (a, b) in (("T1", ("otdca_teacher", "otdca")), ("T2", ("fuse_prior", "otdca"))):
        ok = []
        for name in CLOSED:
            st = paired(ref[name, MAIN][a], ref[name, MAIN][b])
            passed = st["mean_diff"] >= 3 and st["p_value"] < 0.05
            ok.append(passed)
            lines.append(f"- {crit} {name}：{a} − {b} = {st['mean_diff']:+.2f}（p = {st['p_value']:.3g}，"
                         f"{st['wins']}/{st['ties']}/{st['losses']}）{'满足' if passed else '不满足'}")
        verdict[crit] = all(ok)
        lines.append(f"**{crit} {'通过' if all(ok) else '不通过'}**")
    t3 = all(max(ref[n, MAIN]["fuse_otdca"].mean(), ref[n, MAIN]["otdca_teacher"].mean()) > ref[n, MAIN]["fuse_prior"].mean()
             for n in CLOSED)
    lines += ["", f"T3（描述）：fuse_otdca 或 otdca_teacher 在两个数据集上都高于 fuse_prior：{'是' if t3 else '否'}", ""]
    lines += ["## 完美老师填补的比例（0.5 s）", ""]
    for name in CLOSED:
        acc = ref[name, MAIN]
        for host, plain, taught, orc in (("OACCA", "oacca", "oacca_teacher", "oacca_oracle"), ("OAECA", "oaeca_m", "oaeca_prior", "oaeca_oracle"),
                                         ("online TDCA", "otdca", "otdca_teacher", "otdca_oracle")):
            if orc not in acc:
                continue
            t = acc[taught].mean() if taught else np.nan
            lines.append(f"- {name} {host}：宿主 {acc[plain].mean():.2f}，完美老师 {acc[orc].mean():.2f}"
                         + (f"，先验老师 {t:.2f}，填补 {(t - acc[plain].mean()) / (acc[orc].mean() - acc[plain].mean()):.0%}" if taught else ""))
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "config.json").write_text(json.dumps(dict(main=MAIN, curve_windows=CURVE_WINDOWS, datasets=DATASETS,
                                                         closed=CLOSED, transfer_subjects={f"{k[0]}_fold{k[1]}": v + 1 for k, v in TRANSFER.items()},
                                                         verdict=verdict), indent=2, ensure_ascii=False))
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "main", "curves", "closed", "summarize"))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize()
        return
    if args.mode == "closed":
        setup((), closed=True)
        with mp.get_context("fork").Pool(args.workers) as pool:
            run_all_closed(pool)
        print("T12-B closed 完成", flush=True)
        return
    if args.mode == "pilot":
        setup((MAIN, 1.0), closed=True)
        for job in (("Benchmark", MAIN, 0), ("Wearable", MAIN, 0), ("Benchmark", 1.0, 0)):
            t = perf_counter()
            run_online(job)
            print(f"T12-B pilot {job} | {perf_counter() - t:.1f}s", flush=True)
        t = perf_counter()
        fold = CLOSED_DATA["Benchmark"].fold_by_subject[1]
        TRANSFER.update([transfer_job(("Benchmark", fold))])
        print(f"T12-B pilot CSSFT transfer subject, one fold | {perf_counter() - t:.1f}s", flush=True)
        t = perf_counter()
        run_closed(("Benchmark", 0, TRANSFER["Benchmark", fold]))
        print(f"T12-B pilot closed Benchmark S1 | {perf_counter() - t:.1f}s", flush=True)
        return
    windows = (MAIN,) if args.mode == "main" else CURVE_WINDOWS
    setup(windows, closed=args.mode == "main")
    jobs = jobs_online(windows)
    print(f"T12-B {args.mode} | CPU | 开始 {len(jobs)} 个在线任务", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_online, jobs, chunksize=1):
            pass
        if args.mode == "main":
            run_all_closed(pool)
    summarize()


if __name__ == "__main__":
    main()
