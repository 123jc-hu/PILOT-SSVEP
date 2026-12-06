"""T06：UCSD 12 类上的确认性检验（U0–U2），留一被试、10 种呈现顺序，只用 CPU。"""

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
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.wp1_summarize import paired
from ssvep1 import classical, data, oacca, oaeca, ucsd
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores

RESULTS = ROOT / "results/t06"
PREDICTIONS = data.CACHE.parent / "results/t06"
WINDOW = 0.5
BLOCKS = ucsd.N_BLOCKS
UNSEEN = np.array([1, 4, 7, 10])
N_NEIG = 5          # 运行前写定：相邻 5 个目标跨 2.0 Hz，与 Benchmark（2.2 Hz）、BETA（1.8 Hz）的邻域跨度相当
SEEDS = tuple(range(10))
EARLY = 45          # 180 个呈现位置的前 1/4
SEGMENTS = ((0, 45), (45, 90), (90, 180))
METHODS = ("fbcca", "cca", "cir", "on_wr", "on_dual", "oacca_original", "oaeca_m")


def load_trials():
    return ucsd.load(WINDOW)


def broadband():
    """CCA 用滤波器组之前的宽带信号，与 T05 阶段 C 的口径相同。"""
    return np.stack([data.preprocess_broadband(ucsd.subject_trials(i)[0], WINDOW, ucsd.LATENCY,
                                               onset=ucsd.ONSET, notch=ucsd.NOTCH)
                     for i in range(1, ucsd.N_SUBJECTS + 1)])


def seen_classes():
    return np.setdiff1d(np.arange(12), UNSEEN)


def subject_folds():
    return [(s, [t for t in range(ucsd.N_SUBJECTS) if t != s]) for s in range(ucsd.N_SUBJECTS)]


def presentation_order(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([b * 12 + rng.permutation(12) for b in range(BLOCKS)])


def unseen_mask(y, orders):
    """按呈现位置（而不是原始试次编号）标记未见目标。"""
    return np.isin(y[orders], UNSEEN)


def fit_prior(x, y, f, p, train):
    """只用训练被试的见过目标试次。"""
    seen = seen_classes()
    keep = np.flatnonzero(np.isin(y, seen))
    filtered, labels = x[np.ix_(train, keep)], y[keep]
    w, r = fit_cir(filtered, labels, np.arange(len(train)), seen, f, p, blocks=BLOCKS)
    design = _design(f[seen], p[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(s, labels, seen, BLOCKS) for s in filtered], w, r, design,
                          ridge_factor(design), 3)
    return w, r, basis


def run_subject(job):
    test, train = job
    started = perf_counter()
    x, y, f, p = load_trials()
    wide = broadband()[test]
    w, r, basis = fit_prior(x, y, f, p, train)
    xs = x[test]
    fb = fbcca_scores(xs.astype(np.float64), f)
    orders = np.stack([presentation_order(seed) for seed in SEEDS])
    static = dict(fbcca=fb, cca=classical.cca_scores(wide, f), cir=cir_scores(xs, w, r, f, p))
    pred = {k: v.argmax(1)[orders] for k, v in static.items()}
    for k in ("on_wr", "on_dual", "oacca_original", "oaeca_m"):
        pred[k] = np.empty(orders.shape, dtype=int)
    original = oacca.prepare_trials(xs, f, p)
    extended = oaeca.prepare_trials(xs, f, p, N_NEIG)
    for i, order in enumerate(orders):
        ours = t02h.online(xs[order], fb[order], w, r, basis, f, p)
        pred["on_wr"][i], pred["on_dual"][i] = ours["on_wr"], ours["on_dual"]
        pred["oacca_original"][i] = oacca.score_stream(original, order).argmax(1)
        pred["oaeca_m"][i] = oaeca.score_stream(extended, order).argmax(1)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(PREDICTIONS / f"S{test + 1}.npz", orders=orders, y=y[orders], **pred)
    print(f"T06 S{test + 1} | {perf_counter() - started:.1f}s", flush=True)
    return test, pred, y[orders]


def itr(acc, n=12, t=WINDOW + 0.5):
    bits = np.log2(n) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / (n - 1))) / np.log(2)
    return np.where(acc < 1 / n, 0, 60 * bits / t)


def main():
    started = perf_counter()
    print("T06 | CPU | 开始", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    load_trials()  # 确保缓存存在
    with mp.Pool(ucsd.N_SUBJECTS) as pool:
        results = sorted(pool.map(run_subject, subject_folds()), key=lambda r: r[0])
    rows, seg_rows = [], []
    for test, pred, labels in results:
        unseen = np.isin(labels, UNSEEN)
        for m in METHODS:
            correct = pred[m] == labels
            acc = dict(acc12_unseen=correct[unseen].mean(), acc12_seen=correct[~unseen].mean(), acc12_all=correct.mean())
            rows.append(dict(subject=test + 1, variant=m, **acc, itr=float(itr(acc["acc12_all"]))))
            for a, b in SEGMENTS:
                seg = np.zeros_like(unseen)
                seg[:, a:b] = True
                seg_rows.append(dict(subject=test + 1, variant=m, segment=f"{a + 1}-{b}",
                                     acc12_unseen=correct[seg & unseen].mean()))
    for name, table in (("per_subject.csv", rows), ("segments.csv", seg_rows)):
        with (RESULTS / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        dataset="UCSD 12 类（Nakanishi 2015），留一被试", window=WINDOW, latency=ucsd.LATENCY,
        unseen=UNSEEN.tolist(), seeds=SEEDS, n_neig=N_NEIG, delta=0.015, update_every=10, early_positions=EARLY,
        folds=[dict(test=t + 1, train=[s + 1 for s in tr]) for t, tr in subject_folds()],
        elapsed_seconds=perf_counter() - started), indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T06 | 完成 | {perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows):
    get = lambda v, key="acc12_unseen": np.array([r[key] for r in sorted(rows, key=lambda r: r["subject"])
                                                  if r["variant"] == v])
    early = lambda v: np.array([r["acc12_unseen"] for r in sorted(seg_rows, key=lambda r: r["subject"])
                                if r["variant"] == v and r["segment"] == f"1-{EARLY}"])
    u0 = get("fbcca", "acc12_all").mean() > 0.15 and get("oacca_original", "acc12_all").mean() > get("fbcca", "acc12_all").mean()
    u1 = paired(get("on_dual"), get("oacca_original"))
    u2 = paired(early("on_dual"), early("oaeca_m"))
    overall = paired(get("on_dual"), get("oaeca_m"))
    ok = lambda s, th: s["mean_diff"] >= th and s["p_value"] < 0.05
    pct = lambda v: f"{100 * v:.2f}"
    fmt = lambda s: f"{100 * s['mean_diff']:+.2f}，p = {s['p_value']:.4g}，{s['wins']}/{s['ties']}/{s['losses']}"
    cir = get("cir")
    lines = ["# T06 UCSD 12 类确认性检验", "",
             "UCSD 10 名被试，留一被试；未见目标 9.75、11.25、12.75、14.25 Hz；0.5 s，延迟 0.135 s；"
             "10 种 block 内随机顺序；12 选 1；配对双侧 Wilcoxon（n = 10），U1、U2 各自按 0.05 判读，未做多重比较校正。", "",
             "| 方法 | acc12_unseen (%) | acc12_seen (%) | acc12_all (%) | ITR (bits/min) | 受损人数 |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        lines.append(f"| {m} | {pct(get(m).mean())} ± {pct(get(m).std(ddof=1))} | {pct(get(m, 'acc12_seen').mean())} | "
                     f"{pct(get(m, 'acc12_all').mean())} | {get(m, 'itr').mean():.2f} | {int((get(m) < cir - 0.05).sum())} |")
    lines += ["", f"- **U0**（FBCCA acc12_all > 15% 且 OACCA > FBCCA）：{'通过' if u0 else '不通过'}"
                  f"（FBCCA {pct(get('fbcca', 'acc12_all').mean())}%，OACCA {pct(get('oacca_original', 'acc12_all').mean())}%）。"]
    if u0:
        lines += [f"- **U1**（`on_dual` − OACCA ≥ 5 点且 p < 0.05）：{'通过' if ok(u1, 0.05) else '不通过'}（{fmt(u1)}）。",
                  f"- **U2**（前 {EARLY} 个位置 `on_dual` − OAECA-M ≥ 5 点且 p < 0.05）：{'通过' if ok(u2, 0.05) else '不通过'}（{fmt(u2)}）。"]
    else:
        lines.append("- U0 不通过，按任务说明不判读 U1、U2。")
    lines += [f"- 描述：整体 `on_dual` − OAECA-M：{fmt(overall)}。", "",
              "## 分段 acc12_unseen（%）", "", "| 方法 | " + " | ".join(f"{a + 1}–{b}" for a, b in SEGMENTS) + " |",
              "|---|" + "---|" * len(SEGMENTS)]
    for m in METHODS:
        vals = [np.mean([r["acc12_unseen"] for r in seg_rows if r["variant"] == m and r["segment"] == f"{a + 1}-{b}"])
                for a, b in SEGMENTS]
        lines.append(f"| {m} | " + " | ".join(pct(v) for v in vals) + " |")
    lines += ["", "## 与任务说明的差异", "",
              "- `models.stimulus_harmonics` 的时间轴按 0.14 s，UCSD 截窗用 0.135 s；训练与测试约定一致，常数偏移由学到的核吸收。",
              "- CCA 用滤波器组之前的宽带信号（同 T05 阶段 C）。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
