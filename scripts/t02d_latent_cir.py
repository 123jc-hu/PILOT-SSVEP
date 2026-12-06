"""T02d：被试偏差的诊断上界（A）与训练时按被试对齐（B），只用 CPU。"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import data
from ssvep1.cir import _design, cir_scores, fit_cir

RESULTS = ROOT / "results/t02d"
SCORES = data.CACHE.parent / "results/t02d"
T02B = data.CACHE.parent / "results/t02b/sweep"
WINDOW = 0.5
ALIGN_GRID = tuple(range(-20, 21, 4))
LOAD_GRID = tuple(range(-40, 41, 4))  # 居中后 δ_t 可能超出 ±20 ms
SEARCH = (-4, 0, 4)
RANKS = (0, 1, 2, 3)
MAX_ROUNDS = 3


def seen_means(xs, y, seen, blocks=6):
    """xs: (试次, K, C, T) 单个被试。返回见过目标的逐 block 平均 (32, K, C, T)。"""
    keep = np.flatnonzero(np.isin(y, seen))
    assert np.array_equal(y[keep], np.tile(seen, blocks))
    return xs[keep].reshape(blocks, len(seen), *xs.shape[1:]).mean(0, dtype=np.float64)


def ridge_factor(design):
    gram = design.T @ design
    return cho_factor(gram + 1e-3 * gram.diagonal().mean() * np.eye(len(gram)))  # 与 fit_cir 相同


def solve_r(means, w, design, ridge):
    target = np.einsum("fkct,kc->kft", means, w).reshape(len(w), -1)
    return cho_solve(ridge, design.T @ target.T).T


def solve_w(means, r, design):
    k, c, n = means.shape[1:]
    templates = (design @ r.T).reshape(len(means), n, k)
    cross = np.einsum("fkct,ftk->kc", means, templates)
    cov = np.einsum("fkct,fkdt->kcd", means, means)
    cov += (1e-6 * cov.diagonal(axis1=-2, axis2=-1).mean(-1))[:, None, None] * np.eye(c)
    w = np.linalg.solve(cov, cross[..., None])[..., 0]
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def lowrank_basis(train_means, w, r, design, ridge, rank):
    """每个子带：训练被试在 W 下各自求核，减去 R 后取前 rank 个右奇异向量。"""
    dev = np.stack([solve_r(m, w, design, ridge) - r for m in train_means])  # (S, K, L)
    return [np.linalg.svd(dev[:, k], full_matrices=False)[2][:rank] for k in range(len(r))]


def lowrank_r(means, w, r, basis, design):
    target = np.einsum("fkct,kc->kft", means, w).reshape(len(w), -1)
    out = r.copy()
    for k, u in enumerate(basis):
        if len(u):
            a = np.linalg.lstsq(design @ u.T, target[k] - design @ r[k], rcond=None)[0]
            out[k] = r[k] + a @ u
    return out


def margins(scores, labels):
    true = scores[np.arange(len(labels)), labels]
    return true - (scores.sum(1) - true) / (scores.shape[1] - 1)


def align_fold(shifted, y, train, seen, freqs, phases, rounds=MAX_ROUNDS):
    """返回对齐后的 (w, r) 与每轮的 δ_t。只用训练被试。"""
    keep = np.flatnonzero(np.isin(y, seen))
    deltas = np.zeros(len(train), dtype=int)
    w, r = fit_cir(shifted[0], y, train, seen, freqs, phases)
    history = []
    for _ in range(rounds):
        m = np.stack([[margins(cir_scores(shifted[d][t][keep], w, r, freqs, phases), y[keep]).mean()
                       for d in ALIGN_GRID] for t in train])
        new = np.array(ALIGN_GRID)[m.argmax(1)]
        new = new - 4 * int(np.round(np.median(new) / 4))
        if np.array_equal(new, deltas):
            break
        deltas = new
        history.append(deltas.tolist())
        aligned = np.stack([shifted[d][t] for d, t in zip(deltas, train)])
        w, r = fit_cir(aligned, y, np.arange(len(train)), seen, freqs, phases)
    return w, r, deltas, history


def accuracy(scores, labels, mask):
    return float((scores[mask].argmax(1) == labels[mask]).mean())


def paired(a, b):
    diff = a - b
    p = wilcoxon(diff, alternative="two-sided").pvalue if np.any(diff) else 1.0
    return dict(mean_diff=diff.mean(), p_value=p, wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                losses=int((diff < 0).sum()))


def main():
    started = time.perf_counter()
    print("T02d | CPU | 开始", flush=True)
    folds = data.folds()
    shifted = {}
    for d in LOAD_GRID:
        x, y, freqs, phases = data.load(WINDOW, round(data.LATENCY + d / 1000, 3))
        shifted[d] = x
    unseen = data.target_split(freqs, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    design = _design(freqs[seen], phases[seen], shifted[0].shape[-1])
    ridge = ridge_factor(design)
    RESULTS.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)

    rows, shift_rows, config_folds = [], [], []
    for fold, train, test in folds:
        tick = time.perf_counter()
        x0 = shifted[0]
        w, r = fit_cir(x0, y, train, seen, freqs, phases)
        train_means = [seen_means(x0[t], y, seen) for t in train]
        bases = lowrank_basis(train_means, w, r, design, ridge, max(RANKS))
        wa, ra, deltas, history = align_fold(shifted, y, train, seen, freqs, phases)
        for t, d in zip(train, deltas):
            shift_rows.append(dict(fold=fold, subject=t + 1, delta_ms=int(d)))
        config_folds.append(dict(fold=fold, train=[t + 1 for t in train], test=[t + 1 for t in test],
                                 align_history_ms=history))
        out = {}
        for s in test:
            ms = seen_means(x0[s], y, seen)
            ws, rs = fit_cir(x0, y, [s], seen, freqs, phases)
            params = dict(cir=(w, r), orc_full=(ws, rs), orc_r=(w, solve_r(ms, w, design, ridge)),
                          orc_w=(solve_w(ms, r, design), r), cir_aligned=(wa, ra))
            for k in RANKS:
                params[f"orc_lr{k}"] = (w, lowrank_r(ms, w, r, [u[:k] for u in bases], design))
            scores = {name: cir_scores(x0[s], *p, freqs, phases) for name, p in params.items()}
            scores["cir_aligned_search"] = np.maximum.reduce(
                [cir_scores(shifted[d][s], wa, ra, freqs, phases) for d in SEARCH])
            for name, sc in scores.items():
                out.setdefault(name, []).append(sc)
                rows.append(dict(fold=fold, subject=s + 1, variant=name,
                                 acc40_unseen=accuracy(sc, y, np.isin(y, unseen)),
                                 acc40_seen=accuracy(sc, y, np.isin(y, seen))))
        out = {k: np.concatenate(v) for k, v in out.items()}
        with np.load(T02B / "0" / f"fold{fold}.npz") as ref:  # 基线必须与 T02b δ=0 逐试次一致
            np.testing.assert_allclose(out["cir"], ref["cir"], rtol=0, atol=1e-6)
            np.testing.assert_array_equal(out["cir"].argmax(1), ref["cir"].argmax(1))
        np.savez(SCORES / f"fold{fold}.npz", y=np.tile(y, len(test)),
                 subjects=np.repeat(np.array(test) + 1, len(y)), unseen=unseen, **out)
        print(f"T02d fold={fold} | 对齐 {len(history)} 轮 | {time.perf_counter() - tick:.1f}s", flush=True)

    with (RESULTS / "per_subject.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (RESULTS / "shifts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(shift_rows[0]))
        writer.writeheader()
        writer.writerows(shift_rows)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=WINDOW, split="grid8", align_grid_ms=ALIGN_GRID, search_ms=SEARCH, ranks=RANKS,
        max_rounds=MAX_ROUNDS, template_latency=data.LATENCY, score_dir=str(SCORES),
        elapsed_seconds=time.perf_counter() - started, folds=config_folds), indent=2), encoding="utf-8")
    summarize(rows, shift_rows)
    print(f"T02d | 完成 | {time.perf_counter() - started:.1f}s", flush=True)


def summarize(rows, shift_rows):
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    table = {v: np.array([r["acc40_unseen"] for r in sorted(rows, key=lambda r: r["subject"]) if r["variant"] == v])
             for v in variants}
    seen_acc = {v: np.mean([r["acc40_seen"] for r in rows if r["variant"] == v]) for v in variants}
    summary = []
    for v in variants:
        summary.append(dict(variant=v, acc40_unseen=table[v].mean(), sd=table[v].std(ddof=1),
                            acc40_seen=seen_acc[v], **paired(table[v], table["cir"])))
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    by = {s["variant"]: s for s in summary}
    a, b = by["orc_lr3"], by["cir_aligned"]
    gate_a = a["mean_diff"] >= 0.05 and a["p_value"] < 0.05
    gate_b = b["mean_diff"] >= 0.02 and b["p_value"] < 0.05
    modal = {}
    for subject in sorted({r["subject"] for r in shift_rows}):
        vals, counts = np.unique([r["delta_ms"] for r in shift_rows if r["subject"] == subject], return_counts=True)
        modal[subject] = vals[counts.argmax()]
    oracle = {int(r["subject"][1:]): float(r["cir_delta_star_ms"])
              for r in csv.DictReader((ROOT / "results/t02b/oracle.csv").open())}
    subjects = sorted(modal)
    rho, p_rho = spearmanr([modal[s] for s in subjects], [oracle[s] for s in subjects])
    nonzero = sum(r["delta_ms"] != 0 for r in shift_rows)

    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T02d 隐变量 cir 的两个前置诊断", "",
             "Benchmark，grid8，0.5 s，n = 35，未见目标 40 选 1，配对双侧 Wilcoxon（相对 `cir`）。", "",
             "| 变体 | acc40_unseen (%) | 相对 cir (点) | p | 胜/平/负 |", "|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['variant']} | {pct(s['acc40_unseen'])} ± {pct(s['sd'])} | {100 * s['mean_diff']:+.2f} | "
                     f"{s['p_value']:.4g} | {s['wins']}/{s['ties']}/{s['losses']} |")
    lines += ["", "`orc_*` 用到测试被试见过目标的标签，只作诊断上界；它们的 acc40_seen 是样本内结果，不报告。", "",
              f"- **判据 A**（`orc_lr3` − `cir` ≥ 5 点且 p < 0.05）：{'通过' if gate_a else '不通过'}"
              f"（{100 * a['mean_diff']:+.2f}，p = {a['p_value']:.4g}）。",
              f"- **判据 B**（`cir_aligned` − `cir` ≥ 2 点且 p < 0.05）：{'通过' if gate_b else '不通过'}"
              f"（{100 * b['mean_diff']:+.2f}，p = {b['p_value']:.4g}）。",
              f"- 对齐：{len(shift_rows)} 个（折 × 训练被试）中 {nonzero} 个 δ_t ≠ 0；"
              f"众数 δ_t 与 T02b 神谕 δ* 的 Spearman ρ = {rho:.3f}（p = {p_rho:.3g}）。",
              f"- `cir_aligned_search`（测试端 Δ = ±4 ms）：{pct(by['cir_aligned_search']['acc40_unseen'])}%，"
              "对照 T02b 中 `cir` 加同一搜索为 34.82%。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
