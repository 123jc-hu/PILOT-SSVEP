"""T02e：单试次子空间相关（E1，严格零校准）与多试次伪标签空间滤波器（E2，测试时适应）。"""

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
from scripts.t02d_latent_cir import (accuracy, lowrank_basis, lowrank_r, paired, ridge_factor, seen_means,
                                     solve_w)

RESULTS = ROOT / "results/t02e"
SCORES = data.CACHE.parent / "results/t02e"
T02B = data.CACHE.parent / "results/t02b/sweep/0"
WINDOW = 0.5
DIMS = (2, 3, 5, 9)
ROUNDS = 5


def templates(r, freqs, phases, n):
    z = (_design(freqs, phases, n) @ r.T).reshape(len(freqs), n, len(r)).transpose(0, 2, 1)
    z = z - z.mean(-1, keepdims=True)
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def band_weights(k):
    return np.arange(1, k + 1) ** -1.25 + 0.25  # 与 cir_scores 相同


def subspace_scores(x, bases, z, return_bands=False):
    """x: (N, K, C, T)；bases: (K, C, d)；z: (F, K, T) 已中心化、单位化。返回复相关加权和 (N, F)。"""
    y = np.einsum("nkct,kcd->nktd", x, bases)
    y = y - y.mean(2, keepdims=True)
    q = np.linalg.qr(y)[0]                                    # (N, K, T, d) 正交基
    bands = np.linalg.norm(np.einsum("nktd,fkt->nkfd", q, z), axis=-1)
    total = np.einsum("nkf,k->nf", bands, band_weights(x.shape[1]))
    return (total, bands) if return_bands else total


def spatial_bases(train_means, w, r, design, dim):
    if dim == w.shape[1]:
        return np.broadcast_to(np.eye(dim), (len(w), dim, dim)).copy()
    dev = np.stack([solve_w(m, r, design) - w for m in train_means])  # (S, K, C)
    out = []
    for k in range(len(w)):
        u = np.linalg.svd(dev[:, k], full_matrices=False)[2][:dim - 1]
        out.append(np.concatenate([w[k][None], u]).T)
    return np.stack(out)


def tta(x, w, r, freqs, phases, rounds=ROUNDS, basis=None):
    """只用无标签试次 x (N, K, C, T)。返回每轮的 (w, r)。"""
    history = []
    r0 = r
    for _ in range(rounds):
        pred = cir_scores(x, w, r, freqs, phases).argmax(1)
        classes = np.unique(pred)
        means = np.stack([x[pred == c].mean(0, dtype=np.float64) for c in classes])
        design = _design(freqs[classes], phases[classes], x.shape[-1])
        w = solve_w(means, r, design)
        if basis is not None:
            r = lowrank_r(means, w, r0, basis, design)
        history.append((w, r))
    return history


def main():
    started = time.perf_counter()
    print("T02e | CPU | 开始", flush=True)
    x, y, freqs, phases = data.load(WINDOW)
    unseen = data.target_split(freqs, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    n = x.shape[-1]
    design = _design(freqs[seen], phases[seen], n)
    ridge = ridge_factor(design)
    is_unseen, is_seen = np.isin(y, unseen), np.isin(y, seen)
    RESULTS.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    rows, iter_rows = [], []
    for fold, train, test in data.folds():
        tick = time.perf_counter()
        w, r = fit_cir(x, y, train, seen, freqs, phases)
        train_means = [seen_means(x[t], y, seen) for t in train]
        bases = {d: spatial_bases(train_means, w, r, design, d) for d in DIMS}
        kernel_basis = lowrank_basis(train_means, w, r, design, ridge, 3)
        z = templates(r, freqs, phases, n)
        out = {}
        with np.load(T02B / f"fold{fold}.npz") as ref:
            fbcca = ref["fbcca"].reshape(len(test), len(y), -1)
        for i, s in enumerate(test):
            xs = x[s]
            scores = dict(cir=cir_scores(xs, w, r, freqs, phases), fbcca=fbcca[i])
            for d in DIMS:
                scores[f"st_d{d}"] = subspace_scores(xs, bases[d], z)
            for name, basis in (("tta_w", None), ("tta_wr", kernel_basis)):
                hist = tta(xs, w, r, freqs, phases, basis=basis)
                for it, (wi, ri) in enumerate(hist, 1):
                    sc = cir_scores(xs, wi, ri, freqs, phases)
                    iter_rows.append(dict(variant=name, subject=s + 1, round=it,
                                          acc40_unseen=accuracy(sc, y, is_unseen)))
                scores[name] = sc
            for name, sc in scores.items():
                out.setdefault(name, []).append(sc)
                rows.append(dict(fold=fold, subject=s + 1, variant=name, acc40_unseen=accuracy(sc, y, is_unseen),
                                 acc40_seen=accuracy(sc, y, is_seen)))
        out = {k: np.concatenate(v) for k, v in out.items()}
        with np.load(T02B / f"fold{fold}.npz") as ref:  # 基线与 T02b δ=0 逐试次一致
            np.testing.assert_array_equal(out["cir"].argmax(1), ref["cir"].argmax(1))
        np.savez(SCORES / f"fold{fold}.npz", y=np.tile(y, len(test)),
                 subjects=np.repeat(np.array(test) + 1, len(y)), unseen=unseen, **out)
        print(f"T02e fold={fold} | {time.perf_counter() - tick:.1f}s", flush=True)

    for name, table in (("per_subject.csv", rows), ("tta_iterations.csv", iter_rows)):
        with (RESULTS / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        window=WINDOW, split="grid8", dims=DIMS, main_dim=3, tta_rounds=ROUNDS, kernel_rank_tta_wr=3,
        score_dir=str(SCORES), elapsed_seconds=time.perf_counter() - started,
        folds=[dict(fold=f, train=[t + 1 for t in tr], test=[t + 1 for t in te]) for f, tr, te in data.folds()]),
        indent=2), encoding="utf-8")
    summarize(rows, iter_rows)
    print(f"T02e | 完成 | {time.perf_counter() - started:.1f}s", flush=True)


def summarize(rows, iter_rows):
    order = lambda v: np.array([r["acc40_unseen"] for r in sorted(rows, key=lambda r: r["subject"])
                                if r["variant"] == v])
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    t02d = {r["variant"]: float(r["acc40_unseen"]) for r in csv.DictReader((ROOT / "results/t02d/summary.csv").open())}
    ceiling = t02d["orc_w"] - t02d["cir"]
    summary = []
    for v in variants:
        a = order(v)
        stats = paired(a, order("cir"))
        summary.append(dict(variant=v, acc40_unseen=a.mean(), sd=a.std(ddof=1),
                            acc40_seen=np.mean([r["acc40_seen"] for r in rows if r["variant"] == v]),
                            recovery_of_orc_w=stats["mean_diff"] / ceiling, **stats))
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    by = {s["variant"]: s for s in summary}
    e1 = by["st_d3"]["mean_diff"] >= 0.03 and by["st_d3"]["p_value"] < 0.05
    e2 = by["tta_w"]["mean_diff"] >= 0.05 and by["tta_w"]["p_value"] < 0.05
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T02e 不用标签找回空间滤波器的个体差异", "",
             "Benchmark，grid8，0.5 s，n = 35，未见目标 40 选 1；配对双侧 Wilcoxon 相对 `cir`。"
             f"找回比例以 T02d `orc_w` − `cir` = {100 * ceiling:.2f} 点为分母。", "",
             "| 变体 | 口径 | acc40_unseen (%) | 相对 cir (点) | p | 胜/平/负 | 找回比例 |", "|---|---|---|---|---|---|---|"]
    kind = lambda v: "测试时适应" if v.startswith("tta") else ("免训练" if v == "fbcca" else "零校准")
    for s in summary:
        lines.append(f"| {s['variant']} | {kind(s['variant'])} | {pct(s['acc40_unseen'])} ± {pct(s['sd'])} | "
                     f"{100 * s['mean_diff']:+.2f} | {s['p_value']:.4g} | {s['wins']}/{s['ties']}/{s['losses']} | "
                     f"{100 * s['recovery_of_orc_w']:.0f}% |")
    curve = {(r["variant"], r["round"]): [] for r in iter_rows}
    for r in iter_rows:
        curve[r["variant"], r["round"]].append(r["acc40_unseen"])
    lines += ["", f"- **判据 E1**（`st_d3` − `cir` ≥ 3 点且 p < 0.05）：{'通过' if e1 else '不通过'}"
                  f"（{100 * by['st_d3']['mean_diff']:+.2f}，p = {by['st_d3']['p_value']:.4g}）。",
              f"- **判据 E2**（`tta_w` − `cir` ≥ 5 点且 p < 0.05）：{'通过' if e2 else '不通过'}"
              f"（{100 * by['tta_w']['mean_diff']:+.2f}，p = {by['tta_w']['p_value']:.4g}）。",
              "- 测试时适应逐轮 acc40_unseen（%）：" + "；".join(
                  f"{v} " + " → ".join(pct(np.mean(curve[v, i])) for i in range(1, ROUNDS + 1))
                  for v in ("tta_w", "tta_wr")),
              "- `tta_*` 在同一批无标签试次上估计和评估（直推式）。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
