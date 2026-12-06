"""T02h：伪标签可靠度筛选（FBCCA 与模型择优、只用高可靠度试次），Benchmark 与 BETA 内部，只用 CPU。"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import beta, data
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from scripts.t02d_latent_cir import lowrank_basis, lowrank_r, paired, ridge_factor, seen_means, solve_w
from scripts.t02f_online_tta import EVERY, class_means
from scripts import t02f_online_tta, t04_cross_dataset

RESULTS = ROOT / "results/t02h"
PREDS = data.CACHE.parent / "results/t02h"
WINDOW = 0.5
ROUNDS = 5
MODES = ("wr", "dual", "top")
SAVED = dict(Benchmark=data.CACHE.parent / "results/t02f", BETA=data.CACHE.parent / "results/t03")


def reliability(scores):
    """B03 式 7：(最大 − 次大) / 总和，得分先减去每个试次的最小值。"""
    r = scores - scores.min(1, keepdims=True)
    top = np.sort(r, 1)[:, -2:]
    total = r.sum(1)
    return np.divide(top[:, 1] - top[:, 0], total, out=np.zeros(len(r)), where=total > 0)


def adapt(x, fb, w, r, basis, freqs, phases, mode, return_choice=False):
    """只用无标签 x 与其 FBCCA 得分 fb。返回最后一轮的 (w, r)。

    return_choice（T20 A3）：另返回最后一轮每个历史试次的伪标签及其是否取自 FBCCA，不改变 (w, r)。"""
    r0 = r
    from_fb = np.zeros(len(x), bool)
    for _ in range(ROUNDS):
        sc = cir_scores(x, w, r, freqs, phases)
        pred, keep = sc.argmax(1), np.ones(len(x), bool)
        if mode == "dual":
            from_fb = reliability(sc) < reliability(fb)
            pred = np.where(from_fb, fb.argmax(1), pred)
        elif mode == "top":
            rel = reliability(sc)
            keep = rel >= np.median(rel)
        classes, means = class_means(x[keep], pred[keep])
        design = _design(freqs[classes], phases[classes], x.shape[-1])
        w = solve_w(means, r, design)
        r = lowrank_r(means, w, r0, basis, design)
    if return_choice:
        return w, r, pred, from_fb
    return w, r


def online(x, fb, w, r, basis, freqs, phases):
    pred = {m: np.zeros(len(x), dtype=int) for m in MODES}
    models = {m: (w, r) for m in MODES}
    for i in range(0, len(x), EVERY):
        if i:
            models = {m: adapt(x[:i], fb[:i], w, r, basis, freqs, phases, m) for m in MODES}
        nxt = slice(i, i + EVERY)
        for m in MODES:
            pred[m][nxt] = cir_scores(x[nxt], *models[m], freqs, phases).argmax(1)
    return {f"on_{m}": p for m, p in pred.items()}


def setup(name):
    if name == "Benchmark":
        x, y, _, _ = data.load(WINDOW)
        return x, y, data.folds(), 6, t02f_online_tta.presentation_order()
    x, y = beta.load_all(WINDOW)
    return x, y, data.folds("BETA"), beta.N_BLOCKS, t04_cross_dataset.presentation_order()


def run_dataset(name, rows, seg_rows):
    freqs, phases = data.stimulus_table()
    unseen = data.target_split(freqs, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    x, y, folds, blocks, order = setup(name)
    labels = y[order]
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    ridge = ridge_factor(design)
    masks = dict(acc40_unseen=np.isin(labels, unseen), acc40_all=np.ones(len(labels), bool))
    n = len(labels)
    segments = ((0, 40), (40, 80), (80, n))
    for fold, train, test in folds:
        tick = time.perf_counter()
        w, r = fit_cir(x, y, train, seen, freqs, phases, blocks=blocks)
        basis = lowrank_basis([seen_means(x[t], y, seen, blocks) for t in train], w, r, design, ridge, 3)
        with np.load(SAVED[name] / f"fold{fold}.npz") as ref:
            assert np.array_equal(ref["order"], order)
            ref_preds = {k: ref[k].reshape(len(test), -1) for k in ("on_wr", "cir", "oacca") if k in ref}
        if name == "Benchmark":  # Benchmark 的 OACCA 在 T02g 中，存的是得分
            with np.load(data.CACHE.parent / "results/t02g" / f"fold{fold}.npz") as ref:
                assert np.array_equal(ref["order"], order)
                ref_preds["oacca"] = ref["oacca"].argmax(1).reshape(len(test), -1)
        saved = {}
        for j, s in enumerate(test):
            xs = x[s][order]
            fb = fbcca_scores(xs.astype(np.float64), freqs)
            pred = online(xs, fb, w, r, basis, freqs, phases)
            assert np.array_equal(pred["on_wr"], ref_preds["on_wr"][j])  # 与 T02f / T03 逐试次一致
            pred["cir"] = cir_scores(xs, w, r, freqs, phases).argmax(1)
            if "oacca" in ref_preds:
                pred["oacca"] = ref_preds["oacca"][j]
            for v, p in pred.items():
                correct = p == labels
                rows.append(dict(dataset=name, fold=fold, subject=s + 1, variant=v,
                                 **{k: correct[m].mean() for k, m in masks.items()}))
                for a, b in segments:
                    seg = np.zeros(n, bool)
                    seg[a:b] = True
                    seg_rows.append(dict(dataset=name, subject=s + 1, variant=v, segment=f"{a + 1}-{b}",
                                         acc40_unseen=correct[seg & masks["acc40_unseen"]].mean()))
                saved.setdefault(v, []).append(p)
        np.savez(PREDS / f"{name}_fold{fold}.npz", order=order, subjects=np.array(test) + 1,
                 **{k: np.stack(v) for k, v in saved.items()})
        print(f"T02h {name} fold={fold} | {time.perf_counter() - tick:.1f}s", flush=True)


def main():
    started = time.perf_counter()
    print("T02h | CPU | 开始", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    rows, seg_rows = [], []
    for name in ("Benchmark", "BETA"):
        run_dataset(name, rows, seg_rows)
    for fname, table in (("per_subject.csv", rows), ("segments.csv", seg_rows)):
        with (RESULTS / fname).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=WINDOW, split="grid8", rounds=ROUNDS, update_every=EVERY, kernel_rank=3, dual_threshold=0,
        reliability="(max−second)/sum，得分先减每试次最小值", top_fraction=0.5,
        elapsed_seconds=time.perf_counter() - started), indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T02h | 完成 | {time.perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows):
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T02h 伪标签可靠度筛选", "",
             "grid8，0.5 s，因果在线，未见目标 40 选 1；配对双侧 Wilcoxon。`on_dual`：模型与 FBCCA 按可靠度择优（δ = 0）。", ""]
    summary, h1 = [], []
    for name in ("Benchmark", "BETA"):
        sub = [r for r in rows if r["dataset"] == name]
        variants = list(dict.fromkeys(r["variant"] for r in sub))
        get = lambda v: np.array([r["acc40_unseen"] for r in sorted(sub, key=lambda r: r["subject"]) if r["variant"] == v])
        cir = get("cir")
        lines += [f"## {name}（n = {len(cir)}）", "",
                  "| 变体 | acc40_unseen (%) | 相对 on_wr（点, p, 胜/平/负） | 受损被试数（比 cir 低 > 5 点） |", "|---|---|---|---|"]
        for v in variants:
            st = paired(get(v), get("on_wr"))
            harmed = int((get(v) < cir - 0.05).sum())
            summary.append(dict(dataset=name, variant=v, acc40_unseen=get(v).mean(), harmed=harmed,
                                **{f"vs_on_wr_{k}": val for k, val in st.items()}))
            lines.append(f"| {v} | {pct(get(v).mean())} ± {pct(get(v).std(ddof=1))} | {100 * st['mean_diff']:+.2f}"
                         f"（{st['p_value']:.3g}，{st['wins']}/{st['ties']}/{st['losses']}） | {harmed} |")
        st = paired(get("on_dual"), get("on_wr"))
        h1.append(st["mean_diff"] >= 0.02 and st["p_value"] < 0.05)
        if "oacca" in variants:
            so = paired(get("on_dual"), get("oacca"))
            lines.append(f"\n`on_dual` − OACCA：{100 * so['mean_diff']:+.2f}（p = {so['p_value']:.3g}）。")
        segs = list(dict.fromkeys(r["segment"] for r in seg_rows if r["dataset"] == name))
        lines += ["", "| 变体 | " + " | ".join(segs) + " |", "|---|" + "---|" * len(segs)]
        for v in variants:
            vals = [np.mean([r["acc40_unseen"] for r in seg_rows
                             if r["dataset"] == name and r["variant"] == v and r["segment"] == sg]) for sg in segs]
            lines.append(f"| {v} | " + " | ".join(pct(x) for x in vals) + " |")
        lines.append("")
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines.append(f"**H1**（两个数据集上 `on_dual` − `on_wr` 都 ≥ 2 点且 p < 0.05）：{'通过' if all(h1) else '不通过'}"
                 f"（Benchmark {'满足' if h1[0] else '不满足'}，BETA {'满足' if h1[1] else '不满足'}）。")
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
