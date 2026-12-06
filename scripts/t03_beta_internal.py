"""T03：BETA 内部（被试间 10 折）复现零校准 cir、无标签在线适应与 OACCA 对比，只用 CPU。"""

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
from ssvep1.oacca import oacca_online
from scripts.t02d_latent_cir import lowrank_basis, paired, ridge_factor, seen_means
from scripts.t02e_unlabeled_spatial import tta
from scripts.t02f_online_tta import EVERY, tta_noprior
from scripts.t04_cross_dataset import presentation_order

RESULTS = ROOT / "results/t03"
PREDS = data.CACHE.parent / "results/t03"
WINDOW = 0.5
BLOCKS = beta.N_BLOCKS
SEGMENTS = ((0, 40), (40, 80), (80, 160))
VARIANTS = ("fbcca", "cir", "on_w", "on_wr", "on_noprior", "oacca")


def online(x, fbcca, w, r, basis, freqs, phases):
    """x 已按呈现顺序排列；只用此前的无标签试次。"""
    n = len(x)
    pred = {k: np.zeros(n, dtype=int) for k in ("on_w", "on_wr", "on_noprior")}
    models = dict(on_w=(w, r), on_wr=(w, r), on_noprior=None)
    for i in range(0, n, EVERY):
        if i:
            models["on_w"] = tta(x[:i], w, r, freqs, phases)[-1]
            models["on_wr"] = tta(x[:i], w, r, freqs, phases, basis=basis)[-1]
            models["on_noprior"] = tta_noprior(x[:i], fbcca[:i], freqs, phases)
        nxt = slice(i, i + EVERY)
        for k, m in models.items():
            pred[k][nxt] = (fbcca[nxt] if m is None else cir_scores(x[nxt], *m, freqs, phases)).argmax(1)
    return pred


def main():
    started = time.perf_counter()
    print("T03 | CPU | 开始", flush=True)
    freqs, phases = data.stimulus_table()
    x, y = beta.load_all(WINDOW)
    unseen = data.target_split(freqs, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    ridge = ridge_factor(design)
    order = presentation_order()
    labels = y[order]
    masks = dict(acc40_unseen=np.isin(labels, unseen), acc40_seen=np.isin(labels, seen),
                 acc40_all=np.ones(len(labels), bool))
    folds = data.folds("BETA")
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    rows, seg_rows = [], []
    for fold, train, test in folds:
        tick = time.perf_counter()
        w, r = fit_cir(x, y, train, seen, freqs, phases, blocks=BLOCKS)
        basis = lowrank_basis([seen_means(x[t], y, seen, BLOCKS) for t in train], w, r, design, ridge, 3)
        saved = {}
        for s in test:
            xs = x[s][order]
            fb = fbcca_scores(xs.astype(np.float64), freqs)
            pred = online(xs, fb, w, r, basis, freqs, phases)
            pred.update(fbcca=fb.argmax(1), cir=cir_scores(xs, w, r, freqs, phases).argmax(1),
                        oacca=oacca_online(xs, freqs, phases).argmax(1))
            for name in VARIANTS:
                correct = pred[name] == labels
                rows.append(dict(fold=fold, subject=s + 1, variant=name,
                                 **{k: correct[m].mean() for k, m in masks.items()}))
                for a, b in SEGMENTS:
                    seg = np.zeros(len(labels), bool)
                    seg[a:b] = True
                    seg_rows.append(dict(subject=s + 1, variant=name, segment=f"{a + 1}-{b}",
                                         **{k: correct[seg & m].mean() for k, m in masks.items()}))
                saved.setdefault(name, []).append(pred[name])
        np.savez(PREDS / f"fold{fold}.npz", order=order, y=np.tile(labels, len(test)),
                 subjects=np.repeat(np.array(test) + 1, len(labels)), unseen=unseen,
                 **{k: np.concatenate(v) for k, v in saved.items()})
        print(f"T03 fold={fold} | {time.perf_counter() - tick:.1f}s", flush=True)

    for name, table in (("per_subject.csv", rows), ("segments.csv", seg_rows)):
        with (RESULTS / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (RESULTS / "config.json").write_text(json.dumps(dict(
        dataset="BETA 内部，10 折被试划分", window=WINDOW, latency=data.LATENCY, split="grid8",
        blocks=BLOCKS, update_every=EVERY, tta_rounds=5, kernel_rank=3, presentation_order=order.tolist(),
        elapsed_seconds=time.perf_counter() - started,
        folds=[dict(fold=f, train=[t + 1 for t in tr], test=[t + 1 for t in te]) for f, tr, te in folds]),
        indent=2, ensure_ascii=False), encoding="utf-8")
    summarize(rows, seg_rows)
    print(f"T03 | 完成 | {time.perf_counter() - started:.1f}s", flush=True)


def summarize(rows, seg_rows):
    get = lambda v, key="acc40_unseen": np.array([r[key] for r in sorted(rows, key=lambda r: r["subject"])
                                                  if r["variant"] == v])
    summary = []
    for v in VARIANTS:
        row = dict(variant=v, acc40_unseen=get(v).mean(), sd=get(v).std(ddof=1), acc40_seen=get(v, "acc40_seen").mean(),
                   acc40_all=get(v, "acc40_all").mean())
        for ref in ("fbcca", "on_noprior", "oacca"):
            row.update({f"vs_{ref}_{k}": val for k, val in paired(get(v), get(ref)).items()})
        summary.append(row)
    with (RESULTS / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    by = {s["variant"]: s for s in summary}
    bench = {r["variant"]: float(r["acc40_unseen"]) for r in csv.DictReader((ROOT / "results/t02g/summary.csv").open())}
    bench["on_w"] = float(next(r["acc40_unseen"] for r in csv.DictReader((ROOT / "results/t02f/summary.csv").open())
                               if r["variant"] == "on_w"))
    c0 = get("fbcca", "acc40_all").mean() > 0.05 and get("oacca", "acc40_all").mean() > get("fbcca", "acc40_all").mean()
    gate = lambda v, ref: by[v][f"vs_{ref}_mean_diff"] >= 0.05 and by[v][f"vs_{ref}_p_value"] < 0.05
    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# T03 BETA 内部复现：群体先验与在线适应", "",
             "BETA 70 名被试，10 折被试划分，grid8，0.5 s，因果在线，未见目标 40 选 1；配对双侧 Wilcoxon。", "",
             "| 变体 | BETA acc40_unseen (%) | acc40_all (%) | 相对 FBCCA（点, p） | 相对 on_noprior（点, p） | 相对 OACCA（点, p） | Benchmark acc40_unseen (%) |",
             "|---|---|---|---|---|---|---|"]
    for s in summary:
        cells = "".join(f" {100 * s[f'vs_{ref}_mean_diff']:+.2f}（{s[f'vs_{ref}_p_value']:.3g}） |"
                        for ref in ("fbcca", "on_noprior", "oacca"))
        lines.append(f"| {s['variant']} | {pct(s['acc40_unseen'])} ± {pct(s['sd'])} | {pct(s['acc40_all'])} |{cells}"
                     f" {pct(bench[s['variant']])} |")
    lines += ["", f"- **C0**（FBCCA acc40_all > 5% 且 OACCA > FBCCA）：{'通过' if c0 else '不通过'}"
                  f"（FBCCA {pct(get('fbcca', 'acc40_all').mean())}%，OACCA {pct(get('oacca', 'acc40_all').mean())}%）。"]
    if c0:
        for name, v, ref in (("C1", "cir", "fbcca"), ("C2", "on_wr", "on_noprior"), ("C3", "on_wr", "oacca")):
            lines.append(f"- **{name}**（`{v}` − `{ref}` ≥ 5 点且 p < 0.05）：{'通过' if gate(v, ref) else '不通过'}"
                         f"（{100 * by[v][f'vs_{ref}_mean_diff']:+.2f}，p = {by[v][f'vs_{ref}_p_value']:.4g}，"
                         f"{by[v][f'vs_{ref}_wins']}/{by[v][f'vs_{ref}_ties']}/{by[v][f'vs_{ref}_losses']}）。")
    else:
        lines.append("- C0 不通过，按任务说明不判读 C1–C3。")
    lines += ["", "## 按呈现位置分段的 acc40_unseen（%）", "",
              "| 变体 | " + " | ".join(f"{a + 1}–{b}" for a, b in SEGMENTS) + " |", "|---|" + "---|" * len(SEGMENTS)]
    for v in VARIANTS:
        vals = [np.mean([r["acc40_unseen"] for r in seg_rows if r["variant"] == v and r["segment"] == f"{a + 1}-{b}"])
                for a, b in SEGMENTS]
        lines.append(f"| {v} | " + " | ".join(pct(x) for x in vals) + " |")
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
