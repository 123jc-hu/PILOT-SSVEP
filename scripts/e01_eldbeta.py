"""E01：eldBETA 上论文 1 的第二个独立验证（只用 CPU）。任务说明 docs/tasks/E01_eldbeta_external.md。

方法与 T09、T10、T12-B、T17、T21 的实现完全相同，只换数据集；真实标签只用于事后统计。
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t07_prior_oaeca as t07
from scripts.paper_table3_significance import holm, stars
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.t09_wearable import itr
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import classical, data, eldbeta, oacca, oaeca
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from ssvep1.online_ls import run_stream

RESULTS = ROOT / "results/e01"
PREDICTIONS = data.CACHE.parent / "results/e01"
WINDOWS = (0.3, 0.5, 0.7, 1.0)
MAIN = 0.5
UNSEEN = np.array([3, 4, 5])   # 标签不按频率排序；按频率排序后每第三个为 8.5、10.0、11.5 Hz
SEEN = np.setdiff1d(np.arange(eldbeta.N_TARGETS), UNSEEN)
N_NEIG = 5                     # 同 UCSD、Wearable
FB = np.arange(1, 6) ** -1.25 + 0.25   # 在线 TDCA 家族的子带权重，同 T12-B
STATIC = ("cca", "msi", "mec", "ttcca")
STREAM = ("on_dual", "oacca", "oacca_teacher", "fuse_oacca", "fuse_teacher", "oaeca_m", "oaeca_prior", "fuse",
          "fuse_prior", "otdca", "otdca_teacher", "fuse_otdca")
LABELS = ("lab_oacca", "lab_oacca_teacher", "lab_oaeca_m", "lab_oaeca_prior")
EXISTING = ("cca", "msi", "mec", "fbcca", "ttcca", "oacca", "oaeca_m", "omscca", "omstrca", "otdca")
PAIRS = [("OACCA+T", "oacca_teacher", "oacca"), ("PILOT-OACCA", "fuse_teacher", "oacca"),
         ("OAECA+T", "oaeca_prior", "oaeca_m"), ("PILOT-OAECA", "fuse_prior", "oaeca_m"),
         ("OTDCA+T", "otdca_teacher", "otdca"), ("PILOT-OTDCA", "fuse_otdca", "otdca")]
DATA, PRIORS, WIDE = {}, {}, {}


def fit_prior(x, y, f, p, train):
    """同 T09：只用训练被试已见目标的试次拟合 CIR 与 3 维核偏差基。"""
    w, r = fit_cir(x, y, train, SEEN, f, p, blocks=eldbeta.BLOCKS)
    design = _design(f[SEEN], p[SEEN], x.shape[-1])
    basis = lowrank_basis([seen_means(x[t], y, SEEN, eldbeta.BLOCKS) for t in train], w, r, design,
                          ridge_factor(design), 3)
    return w, r, basis


def transferred(wide, y, train):
    """tt-CCA 的迁移模板：训练被试已见目标试次的均值，同 T21。"""
    keep = np.flatnonzero(np.isin(y, SEEN))
    np.testing.assert_array_equal(y[keep], np.tile(SEEN, eldbeta.BLOCKS))
    tr = wide[np.ix_(train, keep)]
    return tr.reshape(len(train), eldbeta.BLOCKS, len(SEEN), *tr.shape[-2:]).mean((0, 1))


def setup(windows):
    for tw in windows:
        DATA[tw] = x, y, f, p = eldbeta.load(tw)
        assert np.allclose(np.sort(f[UNSEEN]), [8.5, 10.0, 11.5])
        for k, train, _ in eldbeta.folds():
            PRIORS[tw, k] = fit_prior(x, y, f, p, train)
    if MAIN in windows:
        y = DATA[MAIN][1]
        WIDE["x"] = np.stack([data.preprocess_broadband(eldbeta.subject_raw(s)[0][:, data.CH], MAIN)
                              for s in range(1, eldbeta.N_SUBJECTS + 1)])
        for k, train, _ in eldbeta.folds():
            WIDE[k] = transferred(WIDE["x"], y, train)


def run_job(job):
    tw, s = job
    path = PREDICTIONS / f"w{tw}" / f"S{s + 1}.npz"
    if path.exists():
        return
    started = perf_counter()
    x, y, f, p = DATA[tw]
    xs = x[s]
    w, r, basis = PRIORS[tw, s % 10]
    orders = np.stack([eldbeta.presentation_order(seed) for seed in eldbeta.SEEDS])
    main = tw == MAIN
    fb = fbcca_scores(xs.astype(np.float64), f)
    out = {"fbcca": fb.argmax(1)[orders], "cir": cir_scores(xs, w, r, f, p).argmax(1)[orders]}
    if main:
        wide = WIDE["x"][s]
        static = dict(cca=classical.cca_scores(wide, f), msi=classical.msi_scores(wide, f),
                      mec=classical.mec_scores(wide, f), ttcca=classical.ttcca_scores(wide, f, SEEN, WIDE[s % 10]))
        out.update({m: sc.argmax(1)[orders] for m, sc in static.items()})
    online = ("otdca", "omstrca", "omscca") if main else ("otdca",)
    for k in STREAM + online[1:] + LABELS:
        out[k] = np.empty(orders.shape, dtype=np.int16)
    ca, ea = oacca.prepare_trials(xs, f, p), oaeca.prepare_trials(xs, f, p, N_NEIG)
    xt = xs.transpose(0, 1, 3, 2)   # (试次, 子带, 采样点, 通道)
    z = t07.zscore
    for i, order in enumerate(orders):
        dual = t07.dual_scores(xs[order], fb[order], w, r, basis, f, p)
        teach = dual.argmax(1)
        c_plain, out["lab_oacca"][i], _ = oacca.score_stream(ca, order, return_labels=True)
        c_taught, out["lab_oacca_teacher"][i], _ = oacca.score_stream(ca, order, teacher=teach, return_labels=True)
        e_plain, out["lab_oaeca_m"][i] = oaeca.score_stream(ea, order, return_labels=True)
        e_prior, out["lab_oaeca_prior"][i] = oaeca.score_stream(ea, order, baseline=dual, return_labels=True)
        out["on_dual"][i] = teach
        out["oacca"][i], out["oacca_teacher"][i] = c_plain.argmax(1), c_taught.argmax(1)
        out["fuse_oacca"][i], out["fuse_teacher"][i] = (z(dual) + z(c_plain)).argmax(1), (z(dual) + z(c_taught)).argmax(1)
        out["oaeca_m"][i], out["oaeca_prior"][i] = e_plain.argmax(1), e_prior.argmax(1)
        out["fuse"][i], out["fuse_prior"][i] = (z(dual) + z(e_plain)).argmax(1), (z(dual) + z(e_prior)).argmax(1)
        stream = np.ascontiguousarray(xt[order])
        seed = lambda j: np.random.default_rng([4, s, i, int(round(tw * 10)), j])
        for j, m in enumerate(online):
            out[m][i] = run_stream(m, stream, y[order], f, p, data.FS, FB, seed(j))[0].argmax(1)
        taught = run_stream("otdca", stream, y[order], f, p, data.FS, FB, seed(10), teacher=teach)[0]
        out["otdca_teacher"][i], out["fuse_otdca"][i] = taught.argmax(1), (z(dual) + z(taught)).argmax(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".partial.npz"), orders=orders, y=y[orders], unseen=UNSEEN, **out)
    path.with_suffix(".partial.npz").replace(path)
    print(f"E01 w{tw} S{s + 1} | {perf_counter() - started:.1f}s", flush=True)


def per_subject():
    rows = []
    for tw in WINDOWS:
        for s in range(1, eldbeta.N_SUBJECTS + 1):
            d = np.load(PREDICTIONS / f"w{tw}" / f"S{s}.npz")
            y, unseen = d["y"], np.isin(d["y"], d["unseen"])
            for m in d.files:
                if m in ("orders", "y", "unseen"):
                    continue
                c = d[m] == y
                rows.append(dict(window=tw, method=m, subject=s, acc_unseen=100 * c[unseen].mean(),
                                 acc_seen=100 * c[~unseen].mean(), acc_all=100 * c.mean(),
                                 itr=float(itr(c.mean(), eldbeta.N_TARGETS, tw + 0.5))))
    return rows


def summarize():
    rows = per_subject()
    acc = {}
    for r in rows:
        acc.setdefault((r["window"], r["method"]), np.empty(eldbeta.N_SUBJECTS))[r["subject"] - 1] = r["acc_unseen"]
    fmt = lambda st: f"{st['mean_diff']:+.2f}（p = {st['p_value']:.2g}，{st['wins']}/{st['ties']}/{st['losses']}）"
    test = lambda a, b, tw: paired(acc[tw, a], acc[tw, b])
    e1, e2 = test("fuse_prior", "oaeca_m", 0.3), test("fuse_prior", "oaeca_m", MAIN)
    best = max(EXISTING, key=lambda m: acc[MAIN, m].mean())
    e3 = test("fuse_otdca", best, MAIN)
    ok = lambda v: "通过" if v else "不通过"
    lines = ["# E01 eldBETA 外部验证", "",
             "未见目标 8.5、10.0、11.5 Hz（标签 3、4、5），9 选 1；每名被试先在 10 种顺序上平均；n = 100；"
             "配对双侧 Wilcoxon，各判据分别判读，未做多重比较校正。", "",
             f"- **E1**（主要，0.3 s，PILOT-OAECA − OAECA-M ≥ 3 点且 p < 0.05）："
             f"{ok(e1['mean_diff'] >= 3 and e1['p_value'] < 0.05)}，{fmt(e1)}。",
             f"- **E2**（次要，0.5 s，PILOT-OAECA − OAECA-M ≥ −2 点）：{ok(e2['mean_diff'] >= -2)}，{fmt(e2)}。",
             f"- **E3**（次要，0.5 s，PILOT-OTDCA 高于最准确的现有方法 `{best}`，且 p < 0.05）："
             f"{ok(e3['mean_diff'] > 0 and e3['p_value'] < 0.05)}，{fmt(e3)}。", "",
             "## 表 3 的 eldBETA 列（0.5 s，未见目标准确率，%，均值 ± SD；星号为同一宿主不带教师的配对检验，6 项 Holm 校正）", "",
             "| 方法 | 未见 | 已见 | 全类 | ITR | 星号 |", "|---|---|---|---|---|---|"]
    sig = {name: test(m, host, MAIN) for name, m, host in PAIRS}
    adj = dict(zip(sig, holm(np.array([st["p_value"] for st in sig.values()]))))
    keys = {m: name for name, m, _ in PAIRS}
    mean = lambda tw, m, k: np.mean([r[k] for r in rows if r["window"] == tw and r["method"] == m])
    for m in ("cca", "msi", "mec", "fbcca", "ttcca", "cir", "oacca", "oaeca_m", "omscca", "omstrca", "otdca",
              "on_dual", "oacca_teacher", "fuse_teacher", "oaeca_prior", "fuse_prior", "otdca_teacher", "fuse_otdca"):
        star = f"{stars(adj[keys[m]])}（Holm p = {adj[keys[m]]:.2g}）" if m in keys else ""
        lines.append(f"| {m} | {acc[MAIN, m].mean():.1f} ± {acc[MAIN, m].std(ddof=1):.1f} | {mean(MAIN, m, 'acc_seen'):.1f} | "
                     f"{mean(MAIN, m, 'acc_all'):.1f} | {mean(MAIN, m, 'itr'):.1f} | {star} |")
    lines += ["", "## 各窗长：带教师的方法 − 同一宿主（未见目标，点）", "",
              "| 窗长 | OAECA-M | FBCCA | pCIR − FBCCA | PILOT-OAECA | OACCA+T | PILOT-OACCA | PILOT-OTDCA |", "|---|---|---|---|---|---|---|---|"]
    for tw in WINDOWS:
        lines.append(f"| {tw} | {acc[tw, 'oaeca_m'].mean():.1f} | {acc[tw, 'fbcca'].mean():.1f} | "
                     f"{(acc[tw, 'cir'] - acc[tw, 'fbcca']).mean():+.1f} | {fmt(test('fuse_prior', 'oaeca_m', tw))} | "
                     f"{fmt(test('oacca_teacher', 'oacca', tw))} | {fmt(test('fuse_teacher', 'oacca', tw))} | "
                     f"{fmt(test('fuse_otdca', 'otdca', tw))} |")
    lines += ["", "## 两条途径的 2×2 消融（0.5 s，未见目标，%；同 T17）", "",
              "| 宿主 | 宿主 | 只替换 | 只融合 | 完整 | 只替换−宿主 | 只融合−宿主 |", "|---|---|---|---|---|---|---|"]
    for host, (h, rep, fus, full) in (("OACCA", ("oacca", "oacca_teacher", "fuse_oacca", "fuse_teacher")),
                                      ("OAECA", ("oaeca_m", "oaeca_prior", "fuse", "fuse_prior"))):
        lines.append(f"| {host} | {acc[MAIN, h].mean():.1f} | {acc[MAIN, rep].mean():.1f} | {acc[MAIN, fus].mean():.1f} | "
                     f"{acc[MAIN, full].mean():.1f} | {fmt(test(rep, h, MAIN))} | {fmt(test(fus, h, MAIN))} |")
    lines += ["", "伪标签准确率（0.5 s，全类试次，%）："]
    for k in LABELS:
        lines.append(f"- {k}：{mean(MAIN, k, 'acc_all'):.1f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    summary = [dict(window=tw, method=m, n=eldbeta.N_SUBJECTS, acc_unseen=acc[tw, m].mean(), sd=acc[tw, m].std(ddof=1),
                    acc_all=mean(tw, m, "acc_all"), itr=mean(tw, m, "itr")) for (tw, m) in sorted(acc)]
    write_csv(RESULTS / "summary.csv", list(summary[0]), summary)
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "config.json").write_text(json.dumps(dict(
        dataset="eldBETA（Liu 等 2022），100 人，9 目标", windows=WINDOWS, main=MAIN, unseen_labels=UNSEEN.tolist(),
        unseen_hz=[8.5, 10.0, 11.5], seeds=eldbeta.SEEDS, n_neig=N_NEIG, delta=oaeca.DELTA, itr_n=eldbeta.N_TARGETS,
        folds=[dict(fold=k, test=[s + 1 for s in te]) for k, _, te in eldbeta.folds()]), indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("\n".join(lines[:9]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize()
        return
    started = perf_counter()
    windows = (MAIN, 1.0) if args.mode == "pilot" else WINDOWS
    setup(windows)
    print(f"E01 | CPU | setup {perf_counter() - started:.1f}s", flush=True)
    if args.mode == "pilot":   # 只看耗时；预测文件保留，全量运行时跳过
        for tw in windows:
            run_job((tw, 0))
        return
    jobs = [(tw, s) for tw in WINDOWS[::-1] for s in range(eldbeta.N_SUBJECTS)]
    print(f"E01 | 开始 {len(jobs)} 个作业", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs, chunksize=1):
            pass
    summarize()
    print(f"E01 | 完成 | {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
