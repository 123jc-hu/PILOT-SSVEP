"""T13 阶段一：在 Benchmark 上比较 4 个零校准先验 × 是否单试次延迟搜索，按预设规则选一个冻结。只用 CPU。"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wp1_summarize import paired
from ssvep1 import data
from ssvep1.cir import _design, cir_scores, fit_cir

RESULTS = ROOT / "results/t13"
WINDOWS = (0.3, 0.5, 0.7)
SEARCH = (-4, 0, 4)
K_COMP = 3                 # P1 的成分数（运行前固定）
TDCA_NK, TDCA_L = 8, 5     # TDCA 原文 Benchmark 的设置（Liu 等 2021，第 III 节）
TDCA_NH = 5
PRIORS = ("P0_cir", "P1_cir_k3", "P2_gen_etrca", "P3_gen_tdca")
WEIGHTS = np.arange(1, 6) ** -1.25 + 0.25  # 与 cir_scores 相同的子带权重


def _corr(a, b):
    """按最后一维做 Pearson 相关，a、b 广播。"""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def seen_trials(x, y, train, seen):
    keep = np.flatnonzero(np.isin(y, seen))
    assert np.array_equal(y[keep], np.tile(seen, 6))
    return x[np.ix_(train, keep)].reshape(len(train), 6, len(seen), *x.shape[2:])  # (S, 6, 32, K, C, T)


# ---------- P1：逐成分收缩的多成分 cir ----------
def _deflate(x, ws):
    """x: (..., K, C, T)；依次去掉每个已拟合成分的空间方向。"""
    for w in ws:
        u = w / np.linalg.norm(w, axis=-1, keepdims=True)                 # (K, C)
        x = x - np.einsum("kc,...kt->...kct", u, np.einsum("kc,...kct->...kt", u, x))
    return x


def fit_cir_k(x, y, train, seen, f, p, k):
    comps, ws = [], []
    for _ in range(k):
        xd = _deflate(x, ws).astype(np.float32)
        w, r = fit_cir(xd, y, train, seen, f, p)
        comps.append((w, r))
        ws.append(w)
    return comps


def score_cir_k(x, comps, f, p):
    total, ws = 0, []
    for w, r in comps:
        total = total + cir_scores(_deflate(x, ws), w, r, f, p)
        ws.append(w)
    return total


# ---------- 多通道生成器 ----------
def fit_generator(tr, f, p, seen):
    """每个子带、每个通道各拟合一个跨被试共享的冲激响应（岭参数同 fit_cir），为全部类别生成多通道模板。"""
    means = tr.mean((0, 1), dtype=np.float64)                              # (32, K, C, T)
    n = means.shape[-1]
    design = _design(f[seen], p[seen], n)
    gram = design.T @ design
    ridge = cho_factor(gram + 1e-3 * gram.diagonal().mean() * np.eye(len(gram)))
    target = means.transpose(0, 3, 1, 2).reshape(len(seen) * n, -1)       # (32*T, K*C)
    r = cho_solve(ridge, design.T @ target)                                # (900, K*C)
    full = _design(f, p, n) @ r                                            # (40*T, K*C)
    k, c = means.shape[1:3]
    return full.reshape(len(f), n, k, c).transpose(0, 2, 3, 1)             # (40, K, C, T)


# ---------- P2：集成 TRCA + 生成模板 ----------
def fit_etrca(tr):
    """每个见过类别、每个子带一个 TRCA 滤波器（训练被试 × block 的真实试次），拼成集成矩阵。"""
    s, b, nc, k, c, t = tr.shape
    trials = tr.reshape(s * b, nc, k, c, t).astype(np.float64)
    trials = trials - trials.mean(-1, keepdims=True)
    total = trials.sum(0)                                                  # (32, K, C, T)
    S = np.einsum("fkct,fkdt->fkcd", total, total) - np.einsum("nfkct,nfkdt->fkcd", trials, trials)
    Q = np.einsum("nfkct,nfkdt->fkcd", trials, trials)
    W = np.empty((k, c, nc))
    for kk in range(k):
        for ff in range(nc):
            W[kk, :, ff] = eigh(S[ff, kk], Q[ff, kk])[1][:, -1]
    return W                                                               # (K, C, 32)


def score_etrca(x, W, templates):
    xp = np.einsum("kcm,nkct->nkmt", W, x).reshape(len(x), len(W), -1)    # (N, K, 32*T)
    tp = np.einsum("kcm,fkct->fkmt", W, templates).reshape(len(templates), len(W), -1)
    return np.einsum("nfk,k->nf", _corr(xp[:, None], tp[None]), WEIGHTS)


# ---------- P3：TDCA + 生成模板 ----------
def _delay(x, l):
    """(…, C, T) → (…, C(l+1), T)，延迟副本末尾补零（TDCA 原文式 7）。"""
    out = [x]
    for d in range(1, l + 1):
        out.append(np.concatenate([x[..., d:], np.zeros(x.shape[:-1] + (d,))], -1))
    return np.concatenate(out, -2)


def _projections(f, n):
    t = np.arange(1, n + 1) / data.FS
    ref = np.stack([np.stack([g(2 * np.pi * h * fi * t) for h in range(1, TDCA_NH + 1) for g in (np.sin, np.cos)], 1)
                    for fi in f])                                          # (F, T, 2H)
    q = np.linalg.qr(ref)[0]
    return q @ q.transpose(0, 2, 1)                                        # (F, T, T)


def _augment(xd, P):
    return np.concatenate([xd, xd @ P], -1)                                # (…, C(l+1), 2T)


def fit_tdca(tr, seen, f, templates):
    s, b, nc, k, c, t = tr.shape
    P = _projections(f, t)
    trials = _delay(tr.reshape(s * b, nc, k, c, t).astype(np.float64), TDCA_L)    # (N, 32, K, D, T)
    W = []
    for kk in range(k):
        aug = np.stack([_augment(trials[:, i, kk], P[seen[i]]) for i in range(nc)], 1)  # (N, 32, D, 2T)
        centers = aug.mean(0)
        hb = (centers - centers.mean(0)).transpose(1, 0, 2).reshape(centers.shape[1], -1)
        hw = (aug - centers).transpose(2, 0, 1, 3).reshape(aug.shape[2], -1)
        sb, sw = hb @ hb.T / nc, hw @ hw.T / len(aug)
        sw += 1e-6 * np.trace(sw) / len(sw) * np.eye(len(sw))
        W.append(eigh(sb, sw)[1][:, ::-1][:, :TDCA_NK])
    W = np.stack(W)                                                        # (K, D, Nk)
    tmpl = _delay(templates, TDCA_L)                                       # (40, K, D, T)
    proj_t = np.stack([np.einsum("kdm,kde->kme", W, _augment(tmpl[i], P[i])) for i in range(len(f))])  # (40, K, Nk, 2T)
    return W, P, proj_t


def score_tdca(x, model):
    W, P, proj_t = model
    xd = _delay(x.astype(np.float64), TDCA_L)                              # (N, K, D, T)
    out = np.empty((len(x), len(P)))
    for i in range(len(P)):
        px = np.einsum("kdm,nkde->nkme", W, _augment(xd, P[i])).reshape(len(x), len(W), -1)
        out[:, i] = _corr(px, proj_t[i].reshape(len(W), -1)[None]) @ WEIGHTS
    return out


# ---------- 运行 ----------
def fit_all(x, y, train, seen, f, p):
    tr = seen_trials(x, y, train, seen)
    templates = fit_generator(tr, f, p, seen)
    return dict(P0_cir=fit_cir(x, y, train, seen, f, p), P1_cir_k3=fit_cir_k(x, y, train, seen, f, p, K_COMP),
                P2_gen_etrca=(fit_etrca(tr), templates), P3_gen_tdca=fit_tdca(tr, seen, f, templates),
                templates=templates, train_means=tr.mean((0, 1)))


def score(name, model, x, f, p):
    if name == "P0_cir":
        return cir_scores(x, *model, f, p)
    if name == "P1_cir_k3":
        return score_cir_k(x, model, f, p)
    if name == "P2_gen_etrca":
        return score_etrca(x, *model)
    return score_tdca(x, model)


def run_fold(args):
    tw, (fold, train, test) = args
    started = perf_counter()
    shifted = {d: data.load(tw, round(data.LATENCY + d / 1000, 3)) for d in SEARCH}
    x, y, f, p = shifted[0]
    unseen = data.target_split(f, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    models = fit_all(x, y, train, seen, f, p)
    rows = []
    for s in test:
        sc = {name: {d: score(name, models[name], shifted[d][0][s], f, p) for d in SEARCH} for name in PRIORS}
        for name in PRIORS:
            for search in (False, True):
                v = np.maximum.reduce([sc[name][d] for d in SEARCH]) if search else sc[name][0]
                pred = v.argmax(1)
                rows.append(dict(window=tw, fold=fold, subject=s + 1, prior=name, search=search,
                                 acc40_unseen=(pred == y)[np.isin(y, unseen)].mean(),
                                 acc40_seen=(pred == y)[np.isin(y, seen)].mean()))
    gen = models["templates"][:, 0]                                        # 子带 1：(40, C, T)
    real = x[train].reshape(len(train), 6, 40, *x.shape[2:]).mean((0, 1))[:, 0]  # 诊断用，含未见类别的真实平均
    gcorr = _corr(gen, real).mean(1)                                       # (40,)
    print(f"T13 tw={tw} fold={fold} | {perf_counter() - started:.1f}s", flush=True)
    return rows, dict(window=tw, fold=fold, gen_corr_seen=gcorr[seen].mean(), gen_corr_unseen=gcorr[unseen].mean())


def main():
    started = perf_counter()
    print("T13 | CPU | 开始", flush=True)
    for tw in WINDOWS:
        for d in SEARCH:
            data.load(tw, round(data.LATENCY + d / 1000, 3))   # 先在主进程生成缺少的缓存
    jobs = [(tw, fold) for tw in WINDOWS for fold in data.folds()]
    with mp.get_context("fork").Pool(6) as pool:
        out = pool.map(run_fold, jobs, chunksize=1)
    rows = [r for rs, _ in out for r in rs]
    gens = [g for _, g in out]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "per_subject.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        dataset="Benchmark（开发集）", windows=WINDOWS, search_ms=SEARCH, k_comp=K_COMP, tdca_nk=TDCA_NK, tdca_l=TDCA_L,
        tdca_nh=TDCA_NH, generator="每子带每通道一个跨被试共享冲激响应（岭回归，同 fit_cir）", band_weights="k^-1.25+0.25，相关系数线性加权",
        elapsed_seconds=perf_counter() - started), indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(rows, gens)
    print(f"T13 | 完成 | {perf_counter() - started:.1f}s", flush=True)


def summarize(rows, gens):
    order = [(n, s) for n in PRIORS for s in (False, True)]
    get = lambda tw, n, s, key="acc40_unseen": np.array([r[key] for r in sorted(rows, key=lambda r: r["subject"])
                                                         if r["window"] == tw and r["prior"] == n and r["search"] == s])
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T13 阶段一：零校准先验比较（Benchmark 开发集）", "",
             "10 折，n = 35，grid8，未见目标 40 选 1；配对双侧 Wilcoxon 相对 P0（不搜索）。", ""]
    for tw in WINDOWS:
        base = get(tw, "P0_cir", False)
        lines += [f"## {tw} s", "", "| 配置 | 未见 (%) | 见过 (%) | 相对 P0（点, p, 胜/平/负） |", "|---|---|---|---|"]
        for n, s in order:
            st = paired(get(tw, n, s), base)
            lines.append(f"| {n}{' + 搜索' if s else ''} | {pct(get(tw, n, s).mean())} | {pct(get(tw, n, s, 'acc40_seen').mean())} | "
                         f"{100 * st['mean_diff']:+.2f}（{st['p_value']:.3g}，{st['wins']}/{st['ties']}/{st['losses']}） |")
        lines.append("")
    means = {(n, s): get(0.5, n, s).mean() for n, s in order}
    best = max(means.values())
    chosen = next(cfg for cfg in order if means[cfg] == best)           # 并列时取顺序靠前（更简单）的
    adopt = chosen != ("P0_cir", False) and means[chosen] - means[("P0_cir", False)] >= 0.03
    final = chosen if adopt else ("P0_cir", False)
    g = {tw: (np.mean([x["gen_corr_seen"] for x in gens if x["window"] == tw]),
              np.mean([x["gen_corr_unseen"] for x in gens if x["window"] == tw])) for tw in WINDOWS}
    lines += ["## 选择规则执行", "",
              f"- 0.5 s 主指标最高：`{chosen[0]}{' + 搜索' if chosen[1] else ''}`（{pct(best)}%），P0 为 {pct(means[('P0_cir', False)])}%，"
              f"差 {100 * (best - means[('P0_cir', False)]):+.2f} 点。",
              f"- {'满足' if adopt else '不满足'}\"比 P0 高 ≥ 3 点\"，**冻结配置：`{final[0]}{' + 搜索' if final[1] else ''}`**。", "",
              "## 生成器检查（诊断，子带 1、训练被试总平均，按通道平均的相关）", "",
              "| 窗长 | 见过类别 | 未见类别 |", "|---|---|---|"] + [f"| {tw} s | {g[tw][0]:.3f} | {g[tw][1]:.3f} |" for tw in WINDOWS]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
