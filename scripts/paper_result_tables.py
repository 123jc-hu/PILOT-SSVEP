"""第 5 节的配对比较：PILOT 相对宿主和 pCIR-OA（§5.1，补充材料 S8）、消融（表 4）、两条途径（表 5）、超参数（表 7）、
各时窗和最高 ITR（§5.5，补充材料 S9）、学习曲线（§5.4）、干电极（§5.7）、逐目标收益（§5.8），以及 eldBETA 上标签改善与收益的相关（§5.3）。全部为 0.5 s 未见目标准确率，各时窗的表除外。

配对双侧 Wilcoxon，未校正；区间为按被试重采样的 bootstrap，与 R03 相同。
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.e01_eldbeta import PREDICTIONS as E01
from scripts.paper_figures import DATASETS as FIG_DATASETS, HOSTS as PAIRS, UNSEEN, predictions, window_rows
from scripts.paper_table3_significance import load
from scripts.r03_first_presentation import bootstrap
from scripts.t17_two_routes import PREDICTIONS as T17
from scripts.wp1_summarize import paired, write_csv

DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA")
WINDOWS = ("0.3", "0.5", "0.7", "1.0")
# 宿主：(来源, 宿主, 只替换, 只融合, 二者并用)
HOSTS = {"OACCA": ("t17", "oacca", "oacca_teacher", "fuse_oacca", "fuse_teacher"),
         "OAECA": ("t17", "oaeca_m", "oaeca_prior", "fuse", "fuse_prior"),
         "OTDCA": ("t12", "otdca", "otdca_teacher", "fuse_otdca_plain", "fuse_otdca")}


def rows_of(path):
    return csv.DictReader(open(ROOT / "results" / path))


def accuracies():
    acc = load()   # T17 与 T12；百分数
    for r in rows_of("e01/per_subject.csv"):
        if r["window"] == "0.5":
            for src in ("t17", "t12"):
                acc.setdefault((src, "eldBETA", r["method"]), {})[int(r["subject"])] = float(r["acc_unseen"])
    for r in rows_of("r05/per_subject.csv"):
        src = "t12" if r["dataset"] == "eldBETA" else "D0"
        acc.setdefault((src, r["dataset"], r["method"]), {})[int(r["subject"])] = float(r["acc_unseen"])
    for r in rows_of("r06/per_subject.csv"):
        acc.setdefault(("r06", r["dataset"], r["method"]), {})[int(r["subject"])] = float(r["acc_unseen"])
    for r in rows_of("t16/per_subject.csv"):
        if r["tag"] == "D0":
            acc.setdefault(("D0", "Benchmark", r["method"]), {})[int(r["subject"])] = 100 * float(r["acc_unseen"])
    for r in rows_of("r03/per_subject.csv"):
        if r["presentation"] == "all":
            acc.setdefault(("r03", r["dataset"], r["method"]), {})[int(r["subject"])] = float(r["acc_unseen"])
    for r in rows_of("t09/per_subject.csv"):
        if r["electrode"] == "dry":
            acc.setdefault(("dry", "Wearable", r["variant"]), {})[int(r["subject"])] = 100 * float(r["acc_unseen"])
    return acc


def compare(a, b, **keys):
    assert a.keys() == b.keys()   # 配对必须是同一组被试
    x, y = (np.array([d[s] for s in sorted(a)]) for d in (a, b))
    lo, hi = bootstrap(x - y)
    return dict(keys, n=len(x), mean=x.mean(), reference_mean=y.mean(), ci_low=lo, ci_high=hi, **paired(x, y))


def save(name, rows):
    write_csv(ROOT / f"results/paper/{name}.csv", list(rows[0]), rows)
    print(f"== {name}")
    for r in rows:
        keys = [str(v) for k, v in r.items() if k in ("comparison", "host", "method", "dataset", "window", "measure", "reference")]
        print(f"{' '.join(keys):48s} {r['mean']:6.1f} - {r['reference_mean']:6.1f} = {r['mean_diff']:+6.2f} p={r['p_value']:.2g} {r['wins']}/{r['n']}")


def main():
    acc = accuracies()
    save("gain_table", [compare(acc[src, ds, both], acc[s, ds, ref], method=f"PILOT-{h}", dataset=ds, reference=ref)
                        for h, (src, host, _, _, both) in HOSTS.items() for ds in DATASETS for s, ref in ((src, host), ("t12", "on_dual"))])
    save("routes", [compare(acc[src, ds, a], acc[src, ds, b], host=h, dataset=ds, comparison=name)
                    for h, (src, host, lab, fus, both) in HOSTS.items() for ds in DATASETS
                    for name, a, b in (("labels", lab, host), ("fusion", fus, host), ("both", both, host),
                                       ("both-labels", both, lab), ("both-fusion", both, fus))])
    # 表 4：从教师中每次去掉一项（R06，十种顺序；去掉核偏移为 T16 和 R05），单独解码和接入 OAECA 各一列
    ablation = [compare(acc[src, ds, full], acc[key], comparison=f"{full} - without {what}", dataset=ds)
                for src, full, pre in (("t12", "on_dual", ""), ("t17", "fuse_prior", "pilot_")) for ds in DATASETS[:2]
                for what, key in (("prior", ("r06", ds, pre + "noprior")), ("adaptation", ("r06", ds, pre + "cir")),
                                  ("label choice", ("r06", ds, pre + "wr")), ("kernel offset", ("D0", ds, full)))]
    ablation += [compare(acc["r06", ds, f"pilot_{v}"], acc["t17", ds, "oaeca_m"], comparison=f"pilot_{v} - OAECA-M", dataset=ds)
                 for v in ("noprior", "cir", "wr") for ds in DATASETS[:2]]
    ablation += [compare(acc["D0", ds, "fuse_prior"], acc["t17", ds, "oaeca_m"], comparison="D=0: PILOT-OAECA - OAECA-M", dataset=ds)
                 for ds in DATASETS[:2]]
    ablation += [compare(acc["r03", ds, "on_dual"], acc["r03", ds, "cir"], comparison="pCIR-OA - pCIR", dataset=ds) for ds in DATASETS]
    ablation += [compare(acc["dry", "Wearable", a], acc["dry", "Wearable", b], comparison=f"dry: {a} - {b}", dataset="Wearable")
                 for a, b in (("cir", "fbcca"), ("fuse_prior", "oaeca_m"), ("oacca_teacher", "oacca"), ("oaeca_prior", "oaeca_m"))]
    save("ablation", ablation)

    # 表 7 和图 7：T16 的设置，在线 TDCA 取自 R09；源被试数量先在三次抽取上对每名被试取平均
    sens = {}
    for path, methods in (("t16", None), ("r09", PAIRS["OTDCA"])):
        for r in rows_of(f"{path}/per_subject.csv"):
            if methods is None or r["method"] in methods:
                key = r["dataset"], r["part"], r["unseen"], r["every"], r["rank"], r["kernel"], r["n_source"], r["method"]
                sens.setdefault(key, {}).setdefault(int(r["subject"]), []).append(100 * float(r["acc_unseen"]))
    sens = {k: {s: np.mean(v) for s, v in d.items()} for k, d in sens.items()}
    setting = lambda ds, m, part="ref", unseen="grid8", every="10", rank="3", kernel="90", n="all": sens[ds, part, unseen, every, rank, kernel, n, m]
    hyper = {"default": {}, **{f"E{v}": dict(part="B", every=v) for v in ("5", "20")}, **{f"D{v}": dict(part="B", rank=v) for v in ("1", "5")},
             **{f"L{v}": dict(part="B", kernel=v) for v in ("60", "120")}}
    save("hyperparameters", [compare(setting("Benchmark", a, **kw), setting("Benchmark", b, **(kw if a != b else {})), comparison=f"{tag}: {a} - {b}", dataset="Benchmark")
                             for tag, kw in hyper.items()
                             for a, b in (("on_dual", "on_dual"), *((q, q) for _, q in PAIRS.values()), *((q, h) for h, q in PAIRS.values()))])
    levels = {"unseen 8": {}, "unseen 20": dict(part="A", unseen="grid20"), "unseen 32": dict(part="A", unseen="grid32"),
              **{f"sources {k}": dict(part="C", n=k) for k in ("5", "10", "20")}}
    labels = {"OACCA": "oacca_teacher", "OAECA": "oaeca_prior"}
    save("sensitivity", [compare(setting(ds, a, **kw), setting(ds, b, **kw), comparison=f"{tag}: {a} - {b}", dataset=ds)
                         for tag, kw in levels.items() for ds in DATASETS[:2]
                         for a, b in (*((q, h) for h, q in PAIRS.values()), ("cir", "fbcca"), *((PAIRS[h][1], t) for h, t in labels.items()))])

    windows = {}
    for r in window_rows():
        windows.setdefault((r["dataset"], r["window"], r["method"], "acc_unseen"), {})[int(r["subject"])] = 100 * float(r["acc_unseen"])
        windows.setdefault((r["dataset"], r["window"], r["method"], "itr"), {})[int(r["subject"])] = float(r["itr"])
    save("windows", [compare(windows[ds, w, pilot, k], windows[ds, w, host, k], host=h, dataset=ds, window=w, measure=k)
                     for h, (host, pilot) in PAIRS.items() for ds in DATASETS for w in WINDOWS for k in ("acc_unseen", "itr")])
    best = lambda ds, m: windows[ds, max(WINDOWS, key=lambda w: np.mean(list(windows[ds, w, m, "itr"].values()))), m, "itr"]
    save("peak_itr", [compare(best(ds, pilot), best(ds, host), host=h, dataset=ds) for h, (host, pilot) in PAIRS.items() for ds in DATASETS])

    spans, curve = {}, {}   # 图 4：首个 40 试次、81 号以后、首次和末次呈现、首次之后
    for name, n in FIG_DATASETS.items():
        ds = name.split(" ")[0]
        for s in range(1, n + 1):
            y, pred = predictions(name, s)
            u, size, n_f = np.isin(y, UNSEEN[name]), y.shape[1], {"UCSD": 12, "Wearable": 12, "eldBETA": 9}.get(ds, 40)
            spans[ds] = {"1-40": (0, 40), "81-": (80, size), "first": (0, n_f), "later": (n_f, size), "last": (size - n_f, size)}
            for part, (i, j) in spans[ds].items():
                if i < j:
                    for m, v in pred.items():
                        curve.setdefault((ds, m, part), {})[s] = 100 * (v == y)[:, i:j][u[:, i:j]].mean()
    save("curves", [compare(curve[ds, pilot, part], curve[ds, host, part], host=h, dataset=ds, comparison=f"PILOT - host, {part}")
                    for h, (host, pilot) in PAIRS.items() for ds in DATASETS for part in spans[ds] if (ds, host, part) in curve]
         + [compare(curve[ds, pilot, "last"], curve[ds, pilot, "first"], host=h, dataset=ds, comparison="PILOT: last - first")
            for h, (_, pilot) in PAIRS.items() for ds in DATASETS])

    for ds, n in (("Benchmark", 35), ("BETA", 70)):   # 图 7 的逐目标收益，被试和顺序汇总
        runs = [np.load(T17 / f"{ds}_S{s}.npz") for s in range(1, n + 1)]
        y = np.concatenate([d["y"].ravel() for d in runs])
        hit = [np.concatenate([d[m].ravel() for d in runs]) == y for m in ("fuse_prior", "oaeca_m")]
        gain = np.array([hit[0][y == t].mean() - hit[1][y == t].mean() for t in range(40)])
        print(f"{ds}：提高的目标 {(gain > 0).sum()}/40，其中未见 {(gain[runs[0]['unseen']] > 0).sum()}/8")
    runs = [np.load(E01 / f"w0.5/S{s}.npz") for s in range(1, 101)]
    for lab, host, taught in (("oacca", "oacca", "oacca_teacher"), ("oaeca_m", "oaeca_m", "oaeca_prior")):
        label_gain = [(d[f"lab_{taught}"] == d["y"]).mean() - (d[f"lab_{lab}"] == d["y"]).mean() for d in runs]
        gain = [acc["t17", "eldBETA", taught][s] - acc["t17", "eldBETA", host][s] for s in range(1, 101)]
        print(f"eldBETA {host}：标签改善与收益 Spearman", spearmanr(label_gain, gain))


if __name__ == "__main__":
    main()
