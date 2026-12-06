"""T02f：群体先验对无标签适应的价值（F1）与因果在线版本（F2），只用 CPU。"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import data
from ssvep1.cir import _design, cir_scores, fit_cir
from scripts.t02d_latent_cir import lowrank_basis, paired, ridge_factor, seen_means, solve_r, solve_w
from scripts.t02e_unlabeled_spatial import tta

RESULTS = ROOT / "results/t02f"
SCORES = data.CACHE.parent / "results/t02f"
T02B = data.CACHE.parent / "results/t02b/sweep/0"
WINDOW = 0.5
ROUNDS = 5
ALS_ITERS = 10
EVERY = 10
SEGMENTS = ((0, 40), (40, 80), (80, 120), (120, 240))


def presentation_order(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([b * 40 + rng.permutation(40) for b in range(6)])  # 试次 = block*40 + 类别


def class_means(x, pred):
    classes = np.unique(pred)
    return classes, np.stack([x[pred == c].mean(0, dtype=np.float64) for c in classes])


def tta_noprior(x, fbcca, freqs, phases, rounds=ROUNDS):
    """只用测试被试的无标签 EEG 和 FBCCA 得分。返回最后一轮的 (w, r)。"""
    pred = fbcca.argmax(1)
    for _ in range(rounds):
        classes, means = class_means(x, pred)
        design = _design(freqs[classes], phases[classes], x.shape[-1])
        ridge = ridge_factor(design)
        w = np.zeros(means.shape[1:3])
        w[:, 7] = 1  # Oz，与 fit_cir 的初值相同
        for _ in range(ALS_ITERS):
            r = solve_r(means, w, design, ridge)
            w = solve_w(means, r, design)
        pred = cir_scores(x, w, r, freqs, phases).argmax(1)
    return w, r


def online(x, fbcca, w, r, basis, freqs, phases):
    """x、fbcca 已按呈现顺序排列。返回各方法在每个位置上的预测。"""
    n = len(x)
    pred = {k: np.zeros(n, dtype=int) for k in ("on_w", "on_wr", "on_noprior")}
    models = dict(on_w=(w, r), on_wr=(w, r), on_noprior=None)
    for i in range(0, n, EVERY):
        if i:
            buf = x[:i]
            models["on_w"] = tta(buf, w, r, freqs, phases)[-1]
            models["on_wr"] = tta(buf, w, r, freqs, phases, basis=basis)[-1]
            models["on_noprior"] = tta_noprior(buf, fbcca[:i], freqs, phases)
        nxt = slice(i, i + EVERY)  # 两次更新之间模型不变，批量打分
        for k, m in models.items():
            pred[k][nxt] = (fbcca[nxt] if m is None else cir_scores(x[nxt], *m, freqs, phases)).argmax(1)
    return pred


def main():
    started = time.perf_counter()
    print("T02f | CPU | 开始", flush=True)
    x, y, freqs, phases = data.load(WINDOW)
    unseen = data.target_split(freqs, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    ridge = ridge_factor(design)
    order = presentation_order()
    labels = y[order]
    RESULTS.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    rows, seg_rows = [], []
    for fold, train, test in data.folds():
        tick = time.perf_counter()
        w, r = fit_cir(x, y, train, seen, freqs, phases)
        basis = lowrank_basis([seen_means(x[t], y, seen) for t in train], w, r, design, ridge, 3)
        with np.load(T02B / f"fold{fold}.npz") as ref:
            fbcca_all = ref["fbcca"].reshape(len(test), len(y), -1)
        out = {}
        for i, s in enumerate(test):
            xs, fb = x[s][order], fbcca_all[i][order]
            pred = online(xs, fb, w, r, basis, freqs, phases)
            pred["cir"] = cir_scores(xs, w, r, freqs, phases).argmax(1)
            pred["fbcca"] = fb.argmax(1)
            wn, rn = tta_noprior(x[s], fbcca_all[i], freqs, phases)
            pred["tta_noprior"] = cir_scores(xs, wn, rn, freqs, phases).argmax(1)  # 直推式，描述性
            for name, p in pred.items():
                out.setdefault(name, []).append(p)
                correct = p == labels
                u, sn = np.isin(labels, unseen), np.isin(labels, seen)
                rows.append(dict(fold=fold, subject=s + 1, variant=name, acc40_unseen=correct[u].mean(),
                                 acc40_seen=correct[sn].mean()))
                for a, b in SEGMENTS:
                    seg = np.zeros(len(p), bool)
                    seg[a:b] = True
                    seg_rows.append(dict(subject=s + 1, variant=name, segment=f"{a + 1}-{b}",
                                         acc40_unseen=correct[seg & u].mean(), acc40_seen=correct[seg & sn].mean()))
        np.savez(SCORES / f"fold{fold}.npz", order=order, y=np.tile(labels, len(test)),
                 subjects=np.repeat(np.array(test) + 1, len(y)), unseen=unseen,
                 **{k: np.concatenate(v) for k, v in out.items()})
        print(f"T02f fold={fold} | {time.perf_counter() - tick:.1f}s", flush=True)

    for name, table in (("per_subject.csv", rows), ("segments.csv", seg_rows)):
        with (RESULTS / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=WINDOW, split="grid8", rounds=ROUNDS, als_iters=ALS_ITERS, update_every=EVERY, seed=0,
        presentation_order=order.tolist(), score_dir=str(SCORES), elapsed_seconds=time.perf_counter() - started,
        folds=[dict(fold=f, train=[t + 1 for t in tr], test=[t + 1 for t in te]) for f, tr, te in data.folds()]),
        indent=2), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T02f | 完成 | {time.perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows):
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    get = lambda v, key="acc40_unseen": np.array([r[key] for r in sorted(rows, key=lambda r: r["subject"])
                                                  if r["variant"] == v])
    summary = [dict(variant=v, acc40_unseen=get(v).mean(), sd=get(v).std(ddof=1), acc40_seen=get(v, "acc40_seen").mean(),
                    **{f"vs_cir_{k}": val for k, val in paired(get(v), get("cir")).items()},
                    **{f"vs_noprior_{k}": val for k, val in paired(get(v), get("on_noprior")).items()})
               for v in variants]
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    by = {s["variant"]: s for s in summary}
    f1 = by["on_wr"]["vs_noprior_mean_diff"] >= 0.05 and by["on_wr"]["vs_noprior_p_value"] < 0.05
    f2 = by["on_wr"]["vs_cir_mean_diff"] >= 0.05 and by["on_wr"]["vs_cir_p_value"] < 0.05
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T02f 群体先验对无标签适应的价值与因果在线版本", "",
             "Benchmark，grid8，0.5 s，n = 35，未见目标 40 选 1；配对双侧 Wilcoxon。在线方法每 10 个试次更新一次，"
             "第 i 个试次只用前 i − 1 个无标签试次。`tta_noprior` 为直推式，仅作描述。", "",
             "| 变体 | acc40_unseen (%) | 相对 cir (点, p) | 相对 on_noprior (点, p) |", "|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['variant']} | {pct(s['acc40_unseen'])} ± {pct(s['sd'])} | "
                     f"{100 * s['vs_cir_mean_diff']:+.2f}（{s['vs_cir_p_value']:.3g}） | "
                     f"{100 * s['vs_noprior_mean_diff']:+.2f}（{s['vs_noprior_p_value']:.3g}） |")
    lines += ["", f"- **判据 F1**（在线 `on_wr` − `on_noprior` ≥ 5 点且 p < 0.05）：{'通过' if f1 else '不通过'}"
                  f"（{100 * by['on_wr']['vs_noprior_mean_diff']:+.2f}，p = {by['on_wr']['vs_noprior_p_value']:.4g}）。",
              f"- **判据 F2**（在线 `on_wr` − `cir` ≥ 5 点且 p < 0.05）：{'通过' if f2 else '不通过'}"
              f"（{100 * by['on_wr']['vs_cir_mean_diff']:+.2f}，p = {by['on_wr']['vs_cir_p_value']:.4g}）。",
              "", "## 按呈现位置分段的 acc40_unseen（%，被试平均）", "",
              "| 变体 | " + " | ".join(f"{a + 1}–{b}" for a, b in SEGMENTS) + " |",
              "|---|" + "---|" * len(SEGMENTS)]
    for v in variants:
        vals = [np.mean([r["acc40_unseen"] for r in seg_rows if r["variant"] == v and r["segment"] == f"{a + 1}-{b}"])
                for a, b in SEGMENTS]
        lines.append(f"| {v} | " + " | ".join(pct(val) for val in vals) + " |")
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
