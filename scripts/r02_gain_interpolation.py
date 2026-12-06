"""R02：pCIR 与谐波复增益插值的对照（0.5 s，零校准冻结模板，只用 CPU）。任务说明 docs/tasks/R02_gain_interpolation.md。"""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e01_eldbeta as e01, t10_window_curve as t10
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data, eldbeta
from ssvep1.cir import N_HARM, cir_scores, fit_cir
from ssvep1.models import stimulus_harmonics

RESULTS = ROOT / "results/r02"
PREDICTIONS = data.CACHE.parent / "results/r02"
WINDOW = 0.5
DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA")
DELAYS = np.arange(361) / 1000   # 0–0.36 s，与 pCIR 的核长相同
H = np.arange(1, N_HARM + 1)


def harmonics(f, p, n):
    """(候选, n, 2H)：sin、cos 交替；时间轴与 pCIR 的回归量相同。"""
    return stimulus_harmonics(f, p, n, 1, N_HARM).numpy().astype(np.float64).transpose(0, 2, 1)


def projected_means(x, y, train, seen, w, blocks):
    """源被试已见目标的平均响应经 pCIR 的 w 投影：(已见目标, 子带, 采样点)。"""
    keep = np.flatnonzero(np.isin(y, seen))
    np.testing.assert_array_equal(y[keep], np.tile(seen, blocks))
    mean = x[np.ix_(train, keep)].reshape(len(train) * blocks, len(seen), *x.shape[2:]).mean(0, dtype=np.float64)
    return np.einsum("fkct,kc->fkt", mean, w)


def interpolated_templates(means, seen, f, p, loo):
    """means 为 projected_means 的输出；返回全部目标的模板 (目标, 子带, 采样点)。

    loo：已见目标也只用两侧邻居插值，频带两端除外。
    """
    n = means.shape[-1]
    design = harmonics(f, p, n)
    coef = np.stack([np.linalg.lstsq(design[c], m.T, rcond=None)[0] for c, m in zip(seen, means)])   # (已见, 2H, 子带)
    gain = coef[:, 1::2] - 1j * coef[:, 0::2]   # a sin + b cos = Re[(b − ia) e^{i·}]，(已见, H, 子带)
    order = np.argsort(f[seen])
    fs, gain = f[seen][order], gain[order]
    # 去掉公共延迟后相邻频率的增益最一致
    cross = gain[:-1] * gain[1:].conj()
    phase = np.exp(2j * np.pi * H[:, None, None] * (fs[:-1] - fs[1:])[None, :, None] * DELAYS)   # (H, 相邻对, 延迟)
    tau = DELAYS[np.einsum("phk,hpd->hkd", cross, phase).real.argmax(-1)]   # (H, 子带)
    turn = lambda freq: np.exp(2j * np.pi * H[:, None] * freq * tau)
    flat = np.stack([g * turn(freq) for g, freq in zip(gain, fs)])
    out = np.empty((len(f), *means.shape[1:]))
    for c, freq in enumerate(f):
        own = np.flatnonzero(np.isclose(fs, freq))
        nodes = np.delete(np.arange(len(fs)), own) if loo else np.arange(len(fs))
        below, above = nodes[fs[nodes] <= freq + 1e-9], nodes[fs[nodes] >= freq - 1e-9]
        if len(own) and not (loo and len(below) and len(above)):
            g = flat[own[0]]
        else:
            a, b = below[-1], above[0]
            u = (freq - fs[a]) / (fs[b] - fs[a])
            g = (1 - u) * flat[a] + u * flat[b]
        g = g * turn(freq).conj()
        out[c] = (design[c][:, 1::2] @ g.real - design[c][:, 0::2] @ g.imag).T
    return out


def template_scores(x, w, templates):
    """与 cir_scores 相同的打分，只换模板。"""
    eeg, templates = np.einsum("nkct,kc->nkt", x, w), templates.copy()
    for a in (eeg, templates):
        a -= a.mean(-1, keepdims=True)
        a /= np.linalg.norm(a, axis=-1, keepdims=True) + 1e-6
    return np.einsum("nkt,fkt,k->nf", eeg, templates, np.arange(1, len(w) + 1) ** -1.25 + 0.25)


def load(name):
    """返回 x、y、f、p、未见目标、各折 (训练, 测试)、已保存的 pCIR 预测（按呈现顺序）。"""
    if name == "eldBETA":
        x, y, f, p = eldbeta.load(WINDOW)
        saved = [np.load(e01.PREDICTIONS / f"w{WINDOW}/S{s}.npz") for s in range(1, eldbeta.N_SUBJECTS + 1)]
        return x, y, f, p, e01.UNSEEN, eldbeta.folds(), [(d["orders"], d["cir"]) for d in saved]
    ds = t10.load_dataset(name, WINDOW)
    saved = [t10.saved_predictions(name, s) for s in range(1, t10.SUBJECTS[name] + 1)]
    return ds.x, ds.y, ds.freqs, ds.phases, ds.unseen, ds.folds, [(d["orders"], d["cir"]) for d in saved]


def main():
    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    rows, config = [], dict(window=WINDOW, harmonics=N_HARM, delay_grid_s=[0, 0.36, 0.001], folds={}, unseen={})
    for name in DATASETS:
        x, y, f, p, unseen, folds, saved = load(name)
        seen = np.setdiff1d(np.arange(len(f)), unseen)
        blocks = len(y) // len(f)
        pred = {m: np.empty((len(x), len(y)), dtype=np.int16) for m in ("pcir", "interp_node", "interp_loo")}
        for _, train, test in folds:
            w, r = fit_cir(x, y, train, seen, f, p, blocks=blocks)
            means = projected_means(x, y, train, seen, w, blocks)
            templates = {f"interp_{k}": interpolated_templates(means, seen, f, p, k == "loo") for k in ("node", "loo")}
            for s in test:
                pred["pcir"][s] = cir_scores(x[s], w, r, f, p).argmax(1)
                for m, t in templates.items():
                    pred[m][s] = template_scores(x[s], w, t).argmax(1)
        for s, (orders, cir) in enumerate(saved):   # pCIR 与论文表 3 的逐试次预测一致
            np.testing.assert_array_equal(pred["pcir"][s][orders], cir)
        mask = np.isin(y, unseen)
        for m, v in pred.items():
            for s, c in enumerate(v == y):
                rows.append(dict(dataset=name, subject=s + 1, method=m, acc_unseen=100 * c[mask].mean(),
                                 acc_seen=100 * c[~mask].mean(), acc_all=100 * c.mean()))
        np.savez(PREDICTIONS / f"{name}.npz", y=y, unseen=unseen, **pred)
        config["unseen"][name] = f[unseen].tolist()
        config["folds"][name] = [dict(train=[int(s) + 1 for s in a], test=[int(s) + 1 for s in b]) for _, a, b in folds]
        print(f"R02 {name} | {perf_counter() - started:.1f}s", flush=True)
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    (RESULTS / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    report(rows)


def report(rows):
    acc = {}
    for r in rows:
        for k in ("unseen", "seen", "all"):
            acc.setdefault((r["dataset"], r["method"], k), []).append(r[f"acc_{k}"])
    acc = {k: np.array(v) for k, v in acc.items()}
    lines = ["# R02 pCIR 与谐波复增益插值", "", "0.5 s，冻结模板，准确率 %；差值为 pCIR − 未见目标更准确的插值变体，配对双侧 Wilcoxon。", "",
             "| 数据集 | pCIR 未见 | interp_node 未见 | interp_loo 未见 | 对照 | 差值 | p | W/T/L | 已见 pCIR / node / loo |",
             "|---|---|---|---|---|---|---|---|---|"]
    higher = lower = 0
    for d in DATASETS:
        best = max(("interp_node", "interp_loo"), key=lambda m: acc[d, m, "unseen"].mean())
        st = paired(acc[d, "pcir", "unseen"], acc[d, best, "unseen"])
        sig = st["p_value"] < 0.05
        higher += sig and st["mean_diff"] >= 3
        lower += sig and st["mean_diff"] <= -3
        mean = lambda m, k: acc[d, m, k].mean()
        lines.append(f"| {d} | {mean('pcir', 'unseen'):.1f} | {mean('interp_node', 'unseen'):.1f} | {mean('interp_loo', 'unseen'):.1f} | "
                     f"{best} | {st['mean_diff']:+.2f} | {st['p_value']:.2g} | {st['wins']}/{st['ties']}/{st['losses']} | "
                     + " / ".join(f"{mean(m, 'seen'):.1f}" for m in ("pcir", "interp_node", "interp_loo")) + " |")
    outcome = "A" if higher >= 3 and not lower else "C" if lower >= 3 else "B"
    lines += ["", f"pCIR 高出 {higher} 个数据集，低出 {lower} 个；按任务说明 §4 为结果 **{outcome}**。"]
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
