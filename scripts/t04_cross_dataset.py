"""T04：Benchmark 训练、冻结，BETA 70 名被试因果在线测试（只用 CPU）。"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import beta, data
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from ssvep1.oacca import oacca_online
from scripts.t02d_latent_cir import lowrank_basis, paired, ridge_factor, seen_means
from scripts.t02e_unlabeled_spatial import tta

RESULTS = ROOT / "results/t04"
PREDS = data.CACHE.parent / "results/t04"
WINDOW = 0.5
GRID = tuple(range(-60, 61, 4))  # 原定 −60…+20；试跑 S1 的 δ̂ 停在 +20 边界，全量前改为对称，见任务说明第 2 节
SEARCH = (-8, -4, 0, 4, 8)
EVERY = 10
SEGMENTS = ((0, 40), (40, 80), (80, 160))


def latency(d):
    return round(data.LATENCY + d / 1000, 3)


def presentation_order(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([b * 40 + rng.permutation(40) for b in range(beta.N_BLOCKS)])


def fit_prior():
    x, y, freqs, phases = data.load(WINDOW)
    seen = np.setdiff1d(np.arange(40), data.target_split(freqs, "grid8"))
    train = list(range(35))
    w, r = fit_cir(x, y, train, seen, freqs, phases)
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[t], y, seen) for t in train], w, r, design, ridge_factor(design), 3)
    return w, r, basis


def pick_delta(maxima):
    """maxima: (len(GRID),) 缓冲区平均最大类得分。并列时取 |δ| 最小。"""
    grid = np.array(GRID)
    best = maxima == maxima.max()
    return int(grid[best][np.abs(grid[best]).argmin()])


def online(shifted, w, r, basis, freqs, phases):
    """shifted: {δ: x (N, K, C, T)}，已按呈现顺序。返回各方法预测与每次更新的 δ̂。"""
    n = len(shifted[0])
    pred = {k: np.zeros(n, dtype=int) for k in ("on_wr", "on_d", "on_wrd")}
    fixed = {d: cir_scores(shifted[d], w, r, freqs, phases) for d in GRID}   # 冻结模型的得分，只取用过去的
    maxima = np.stack([fixed[d].max(1) for d in GRID])                       # (G, N)
    models = dict(on_wr=(w, r), on_wrd=(w, r))
    delta, history = 0, []
    for i in range(0, n, EVERY):
        if i:
            delta = pick_delta(maxima[:, :i].mean(1))
            models["on_wr"] = tta(shifted[0][:i], w, r, freqs, phases, basis=basis)[-1]
            models["on_wrd"] = tta(shifted[delta][:i], w, r, freqs, phases, basis=basis)[-1]
        history.append(delta)
        nxt = slice(i, i + EVERY)
        pred["on_wr"][nxt] = cir_scores(shifted[0][nxt], *models["on_wr"], freqs, phases).argmax(1)
        pred["on_d"][nxt] = fixed[delta][nxt].argmax(1)
        pred["on_wrd"][nxt] = cir_scores(shifted[delta][nxt], *models["on_wrd"], freqs, phases).argmax(1)
    return pred, history


def oracle_delta(fixed, labels, seen_mask):
    grid = np.array(GRID)
    acc = np.array([(fixed[d][seen_mask].argmax(1) == labels[seen_mask]).mean() for d in GRID])
    best = acc == acc.max()
    return int(grid[best][np.abs(grid[best]).argmin()])


def run_subject(i, w, r, basis, freqs, phases, order):
    shifted, y = beta.load_subject(i, WINDOW, [latency(d) for d in GRID])
    shifted = {d: shifted[latency(d)][order] for d in GRID}
    labels = y[order]
    pred, history = online(shifted, w, r, basis, freqs, phases)
    fixed = {d: cir_scores(shifted[d], w, r, freqs, phases) for d in GRID}
    pred["cir"] = fixed[0].argmax(1)
    pred["cir_search"] = np.maximum.reduce([fixed[d] for d in SEARCH]).argmax(1)
    pred["fbcca"] = fbcca_scores(shifted[0].astype(np.float64), freqs).argmax(1)
    pred["oacca"] = oacca_online(shifted[0], freqs, phases).argmax(1)
    curve = {d: (fixed[d].argmax(1) == labels) for d in GRID}
    return labels, pred, history, curve, fixed


def main():
    started = time.perf_counter()
    print("T04 | CPU | 开始", flush=True)
    freqs, phases = data.stimulus_table()
    unseen = data.target_split(freqs, "grid8")
    w, r, basis = fit_prior()
    order = presentation_order()
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    rows, seg_rows, curve_rows, delta_rows, saved = [], [], [], [], {}
    for i in range(1, beta.N_SUBJECTS + 1):
        tick = time.perf_counter()
        labels, pred, history, curve, fixed = run_subject(i, w, r, basis, freqs, phases, order)
        masks = dict(acc40_unseen=np.isin(labels, unseen), acc40_seen=~np.isin(labels, unseen),
                     acc40_all=np.ones(len(labels), bool))
        for name, p in pred.items():
            correct = p == labels
            rows.append(dict(subject=i, variant=name, **{k: correct[m].mean() for k, m in masks.items()}))
            for a, b in SEGMENTS:
                seg = np.zeros(len(p), bool)
                seg[a:b] = True
                seg_rows.append(dict(subject=i, variant=name, segment=f"{a + 1}-{b}",
                                     **{k: correct[seg & m].mean() for k, m in masks.items()}))
            saved.setdefault(name, []).append(p)
        for d, c in curve.items():
            curve_rows.append(dict(subject=i, delta_ms=d, acc40_unseen=c[masks["acc40_unseen"]].mean(),
                                   acc40_all=c.mean()))
        delta_rows.append(dict(subject=i, final_delta_hat_ms=history[-1],
                               oracle_delta_ms=oracle_delta(fixed, labels, masks["acc40_seen"]),
                               history_ms=" ".join(map(str, history))))
        saved.setdefault("y", []).append(labels)
        print(f"T04 S{i} | δ̂={history[-1]:+d} ms | {time.perf_counter() - tick:.1f}s", flush=True)

    np.savez(PREDS / "predictions.npz", order=order, subjects=np.arange(1, beta.N_SUBJECTS + 1),
             unseen=unseen, **{k: np.stack(v) for k, v in saved.items()})
    for name, table in (("per_subject.csv", rows), ("segments.csv", seg_rows), ("delta_curve.csv", curve_rows),
                        ("deltas.csv", delta_rows)):
        with (RESULTS / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        train="Benchmark 35 名被试，grid8 见过目标", test="BETA 70 名被试，4 block", window=WINDOW,
        template_latency=data.LATENCY, grid_ms=GRID, search_ms=SEARCH, update_every=EVERY, tta_rounds=5,
        kernel_rank=3, presentation_order=order.tolist(), elapsed_seconds=time.perf_counter() - started),
        indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows, curve_rows, delta_rows)
    print(f"T04 | 完成 | {time.perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows, curve_rows, delta_rows):
    variants = ["fbcca", "oacca", "cir", "cir_search", "on_wr", "on_d", "on_wrd"]
    get = lambda v, key="acc40_unseen": np.array([r[key] for r in sorted(rows, key=lambda r: r["subject"])
                                                  if r["variant"] == v])
    summary = []
    for v in variants:
        row = dict(variant=v, acc40_unseen=get(v).mean(), sd=get(v).std(ddof=1), acc40_seen=get(v, "acc40_seen").mean(),
                   acc40_all=get(v, "acc40_all").mean())
        for ref in ("oacca", "on_wr", "fbcca"):
            row.update({f"vs_{ref}_{k}": val for k, val in paired(get(v), get(ref)).items()})
        summary.append(row)
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    by = {s["variant"]: s for s in summary}
    b0 = get("fbcca", "acc40_all").mean() > 0.05 and get("oacca", "acc40_all").mean() > get("fbcca", "acc40_all").mean()
    b1 = by["on_wrd"]["vs_oacca_mean_diff"] >= 0.05 and by["on_wrd"]["vs_oacca_p_value"] < 0.05
    b2 = by["on_wrd"]["vs_on_wr_mean_diff"] >= 0.05 and by["on_wrd"]["vs_on_wr_p_value"] < 0.05
    curve = {d: np.mean([c["acc40_all"] for c in curve_rows if c["delta_ms"] == d]) for d in GRID}
    best = max(curve, key=curve.get)
    rho, p_rho = spearmanr([d["final_delta_hat_ms"] for d in delta_rows], [d["oracle_delta_ms"] for d in delta_rows])
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T04 跨数据集零校准：Benchmark → BETA", "",
             "Benchmark 35 名被试训练并冻结；BETA 70 名被试，0.5 s，因果在线，未见目标 40 选 1；配对双侧 Wilcoxon。", "",
             "| 变体 | acc40_unseen (%) | acc40_all (%) | 相对 OACCA（点, p） | 相对 on_wr（点, p） | 相对 FBCCA（点, p） |",
             "|---|---|---|---|---|---|"]
    for s in summary:
        cells = "".join(f" {100 * s[f'vs_{ref}_mean_diff']:+.2f}（{s[f'vs_{ref}_p_value']:.3g}） |"
                        for ref in ("oacca", "on_wr", "fbcca"))
        lines.append(f"| {s['variant']} | {pct(s['acc40_unseen'])} ± {pct(s['sd'])} | {pct(s['acc40_all'])} |{cells}")
    lines += ["", f"- **B0**（FBCCA acc40_all > 5% 且 OACCA > FBCCA）：{'通过' if b0 else '不通过'}"
                  f"（FBCCA {pct(get('fbcca', 'acc40_all').mean())}%，OACCA {pct(get('oacca', 'acc40_all').mean())}%）。"]
    if b0:
        lines += [f"- **B1**（`on_wrd` − `oacca` ≥ 5 点且 p < 0.05）：{'通过' if b1 else '不通过'}"
                  f"（{100 * by['on_wrd']['vs_oacca_mean_diff']:+.2f}，p = {by['on_wrd']['vs_oacca_p_value']:.4g}）。",
                  f"- **B2**（`on_wrd` − `on_wr` ≥ 5 点且 p < 0.05）：{'通过' if b2 else '不通过'}"
                  f"（{100 * by['on_wrd']['vs_on_wr_mean_diff']:+.2f}，p = {by['on_wrd']['vs_on_wr_p_value']:.4g}）。"]
    else:
        lines.append("- B0 不通过，按任务说明不判读 B1、B2。")
    lines += [f"- 预测（描述）：数据集层面最佳 δ = {best:+d} ms（冻结 `cir` 的 acc40_all {pct(curve[best])}%，"
              f"δ = 0 时 {pct(curve[0])}%）；冻结 `cir` 在 δ = 0 时{'不高于' if by['cir']['acc40_all'] <= by['fbcca']['acc40_all'] else '高于'} FBCCA。",
              f"- `on_wrd` 最终 δ̂ 与神谕 δ*（标签，见过目标）的 Spearman ρ = {rho:.3f}（p = {p_rho:.3g}）。",
              "", "## 冻结 `cir` 的 acc40_all 随 δ 变化（%，诊断，用到标签）", "",
              "| δ (ms) | " + " | ".join(str(d) for d in GRID) + " |", "|---|" + "---|" * len(GRID),
              "| acc | " + " | ".join(f"{100 * curve[d]:.1f}" for d in GRID) + " |",
              "", "## 按呈现位置分段的 acc40_unseen（%）", "",
              "| 变体 | " + " | ".join(f"{a + 1}–{b}" for a, b in SEGMENTS) + " |", "|---|" + "---|" * len(SEGMENTS)]
    for v in variants:
        vals = [np.mean([r["acc40_unseen"] for r in seg_rows if r["variant"] == v and r["segment"] == f"{a + 1}-{b}"])
                for a, b in SEGMENTS]
        lines.append(f"| {v} | " + " | ".join(pct(x) for x in vals) + " |")
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
