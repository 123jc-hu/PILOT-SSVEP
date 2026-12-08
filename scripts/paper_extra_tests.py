"""正文中尚无检验的比较：学习曲线首末段、伪标签准确率、已见与未见目标的收益、PILOT-OTDCA 与最强现有方法、
各窗长与最高 ITR、在线 TDCA 的标签、教师的延迟搜索、首次与末次呈现、跨被试基线与 FBCCA、pCIR 与 FBCCA。
全部为配对双侧 Wilcoxon，未校正；配对按被试编号对齐。
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.t17_two_routes import DATASETS, PREDICTIONS
from scripts.wp1_summarize import paired, write_csv


def by_subject(path, key, value, keep):
    out = {}
    for r in csv.DictReader(open(path)):
        if keep(r):
            out.setdefault(tuple(r[k] for k in key), {})[int(r["subject"])] = 100 * float(r[value])
    return out


def test(rows, claim, ds, a, b, name_a, name_b):
    assert a.keys() == b.keys()  # 配对必须是同一组被试
    s = sorted(a)
    x, y = np.array([a[i] for i in s]), np.array([b[i] for i in s])
    rows.append(dict(claim=claim, dataset=ds, a=name_a, b=name_b, n=len(s), mean_a=x.mean(), mean_b=y.mean(),
                     **paired(x, y)))


def main():
    rows = []
    # 学习曲线（图 4）：首 40 个试次与 81 号以后，取 T07/T08 的分段结果
    seg = {**by_subject(ROOT / "results/t07/segments.csv", ("dataset", "variant", "segment"), "acc_unseen", lambda r: True),
           **by_subject(ROOT / "results/t08/segments.csv", ("dataset", "variant", "segment"), "acc_unseen", lambda r: True)}
    for ds, late in (("Benchmark", "81-240"), ("BETA", "81-160")):
        for part in ("1-40", late):
            test(rows, f"curve {part}", ds, seg[ds, "fuse_prior", part], seg[ds, "oaeca_m", part], "PILOT-OAECA", "OAECA-M")
            test(rows, f"curve {part}", ds, seg[ds, "oacca_teacher", part], seg[ds, "oacca", part], "OACCA+T", "OACCA")
    # eldBETA 的学习曲线（图 4e）：一次会话只有 63 个试次，只比首 40 个试次；定义同 T07 的分段，取 E01 的逐试次预测
    first = {}
    for s in range(1, 101):
        d = np.load(PREDICTIONS.parent / f"e01/w0.5/S{s}.npz")
        u = np.isin(d["y"], d["unseen"])[:, :40]
        for k in ("fuse_prior", "oaeca_m", "oacca_teacher", "oacca"):
            first.setdefault(k, {})[s] = 100 * (d[k] == d["y"])[:, :40][u].mean()
    test(rows, "curve 1-40", "eldBETA", first["fuse_prior"], first["oaeca_m"], "PILOT-OAECA", "OAECA-M")
    test(rows, "curve 1-40", "eldBETA", first["oacca_teacher"], first["oacca"], "OACCA+T", "OACCA")
    # 伪标签准确率（图 3）与已见/未见目标的收益（图 6f–k），取 T17 的逐试次预测，在线 TDCA 取 T12-B
    for ds, n in DATASETS.items():
        lab, gain = {}, {}
        for s in range(1, n + 1):
            d = np.load(PREDICTIONS / f"{ds}_S{s}.npz")
            y, unseen = d["y"], np.isin(d["y"], d["unseen"])
            for k in ("lab_oacca", "lab_oacca_teacher", "lab_oaeca_m", "lab_oaeca_prior"):
                lab.setdefault(k, {})[s] = 100 * (d[k] == y).mean()
            tdca = np.load(PREDICTIONS.parent / f"t12/B/online/{ds}_w0.5/S{s}.npz")
            assert np.array_equal(tdca["y"], y)
            for host, pilot, src in (("oacca", "fuse_teacher", d), ("oaeca_m", "fuse_prior", d), ("otdca", "fuse_otdca", tdca)):
                for part, mask in (("unseen", unseen), ("seen", ~unseen)):
                    gain.setdefault((pilot, part), {})[s] = 100 * ((src[pilot] == y)[mask].mean() - (src[host] == y)[mask].mean())
        test(rows, "pseudo-label accuracy", ds, lab["lab_oacca_teacher"], lab["lab_oacca"], "OACCA+T labels", "OACCA labels")
        test(rows, "pseudo-label accuracy", ds, lab["lab_oaeca_prior"], lab["lab_oaeca_m"], "OAECA+T labels", "OAECA-M labels")
        for pilot in ("fuse_teacher", "fuse_prior", "fuse_otdca"):
            test(rows, "gain unseen vs seen", ds, gain[pilot, "unseen"], gain[pilot, "seen"], f"{pilot} gain on unseen", "gain on seen")
    gain = {}
    for s in range(1, 101):   # eldBETA 同上，取 E01
        d = np.load(PREDICTIONS.parent / f"e01/w0.5/S{s}.npz")
        y, unseen = d["y"], np.isin(d["y"], d["unseen"])
        for host, pilot in (("oacca", "fuse_teacher"), ("oaeca_m", "fuse_prior"), ("otdca", "fuse_otdca")):
            for part, mask in (("unseen", unseen), ("seen", ~unseen)):
                gain.setdefault((pilot, part), {})[s] = 100 * ((d[pilot] == y)[mask].mean() - (d[host] == y)[mask].mean())
    for pilot in ("fuse_teacher", "fuse_prior", "fuse_otdca"):
        test(rows, "gain unseen vs seen", "eldBETA", gain[pilot, "unseen"], gain[pilot, "seen"], f"{pilot} gain on unseen", "gain on seen")
    # PILOT-OTDCA 与每个数据集上最准确的现有方法（表 3）
    t12 = by_subject(ROOT / "results/t12/B/per_subject.csv", ("dataset", "method"), "acc_unseen",
                     lambda r: r["window"] == "0.5")
    t17 = by_subject(ROOT / "results/t17/per_subject.csv", ("dataset", "method"), "acc_unseen", lambda r: True)
    for ds, best in (("Benchmark", "oaeca_m"), ("BETA", "oaeca_m"), ("UCSD", "oacca"), ("Wearable", "oacca")):
        a = {s: v / 100 for s, v in t12[ds, "fuse_otdca"].items()}  # T12 已是百分数
        b = {s: v / 100 for s, v in t17[ds, best].items()}
        test(rows, "PILOT-OTDCA vs best existing", ds, a, b, "PILOT-OTDCA", best)
    # 各窗长的收益（§5.5）；最高 ITR 所在窗长两种方法相同；by_subject 乘了 100，ITR 除回去
    t10 = ROOT / "results/t10/per_subject.csv"
    acc = by_subject(t10, ("dataset", "window", "method"), "acc_unseen", lambda r: True)
    itr = {k: {s: v / 100 for s, v in d.items()}
           for k, d in by_subject(t10, ("dataset", "window", "method"), "itr", lambda r: True).items()}
    e01 = by_subject(ROOT / "results/e01/per_subject.csv", ("window", "method"), "itr", lambda r: True)
    itr |= {("eldBETA", *k): {s: v / 100 for s, v in d.items()} for k, d in e01.items()}
    for ds in ("UCSD", "Wearable"):
        for w in ("0.3", "0.5", "0.7", "1.0"):
            test(rows, f"window {w}", ds, acc[ds, w, "fuse_prior"], acc[ds, w, "oaeca_m"], "PILOT-OAECA", "OAECA-M")
    for ds in ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA"):
        peak = {m: max(("0.3", "0.5", "0.7", "1.0"), key=lambda w: np.mean(list(itr[ds, w, m].values())))
                for m in ("fuse_prior", "oaeca_m")}
        assert peak["fuse_prior"] == peak["oaeca_m"]
        w = peak["oaeca_m"]
        test(rows, f"peak ITR at {w}", ds, itr[ds, w, "fuse_prior"], itr[ds, w, "oaeca_m"], "PILOT-OAECA", "OAECA-M")
    # 在线 TDCA：三个外部数据集上的收益（§5.1），以及它自己的标签与教师标签的准确率（§5.3、§6.1）
    e01 = by_subject(ROOT / "results/e01/per_subject.csv", ("window", "method"), "acc_unseen", lambda r: True)
    e01 = {k: {s: v / 100 for s, v in d.items()} for k, d in e01.items()}  # E01 已是百分数
    test(rows, "PILOT-OTDCA vs host", "eldBETA", e01["0.5", "fuse_otdca"], e01["0.5", "otdca"], "PILOT-OTDCA", "online TDCA")
    for ds in ("UCSD", "Wearable"):
        a, b = ({s: v / 100 for s, v in t12[ds, m].items()} for m in ("fuse_otdca", "otdca"))
        test(rows, "PILOT-OTDCA vs host", ds, a, b, "PILOT-OTDCA", "online TDCA")
    for ds in ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA"):
        own, taught, gain = {}, {}, []
        for s in range(1, DATASETS.get(ds, 100) + 1):
            d = np.load(PREDICTIONS.parent / (f"e01/w0.5/S{s}.npz" if ds == "eldBETA" else f"t12/B/online/{ds}_w0.5/S{s}.npz"))
            y, u = d["y"], np.isin(d["y"], d["unseen"])   # 在线 TDCA 用自己的预测更新，OTDCA+T 用教师的预测
            own[s], taught[s] = 100 * (d["otdca"] == y).mean(), 100 * (d["on_dual"] == y).mean()
            gain.append((d["otdca_teacher"] == y)[u].mean() - (d["otdca"] == y)[u].mean())
        test(rows, "pseudo-label accuracy", ds, taught, own, "teacher labels", "OTDCA labels")
        print(f"{ds} 在线 TDCA：标签改善与替换伪标签的收益", spearmanr([taught[s] - own[s] for s in own], gain))
    # 教师单独加逐试次延迟搜索（补充材料 S4）
    t14 = by_subject(ROOT / "results/t14/per_subject.csv", ("dataset", "window", "method"), "acc_unseen", lambda r: True)
    for ds in ("BETA", "Wearable"):
        for w in ("0.3", "0.5", "0.7", "1.0"):
            test(rows, f"latency search {w}", ds, t14[ds, w, "on_dual_s"], t14[ds, w, "on_dual"], "pCIR-OA search", "pCIR-OA")
    # 首次与末次呈现每个目标时的准确率（§5.4）；FBCCA 不学习，用来看会话本身是否变容易
    static = {"Benchmark": "t05/C/Benchmark/S{}", "BETA": "t05/C/BETA/S{}", "UCSD": "t06/S{}", "Wearable": "t09/wet_S{}"}
    for ds, n_f in (("Benchmark", 40), ("BETA", 40), ("UCSD", 12), ("Wearable", 12), ("eldBETA", 9)):
        acc = {}
        for s in range(1, DATASETS.get(ds, 100) + 1):
            d = np.load(PREDICTIONS / f"{ds}_S{s}.npz" if ds in static else PREDICTIONS.parent / f"e01/w0.5/S{s}.npz")
            fb = np.load(PREDICTIONS.parent / f"{static[ds].format(s)}.npz") if ds in static else d
            assert np.array_equal(fb["y"], d["y"])  # 两份预测的试次顺序必须相同
            u = np.isin(d["y"], d["unseen"])
            for m, pred in (("PILOT-OAECA", d["fuse_prior"]), ("OAECA-M", d["oaeca_m"]), ("FBCCA", fb["fbcca"])):
                for part, w in (("first", slice(0, n_f)), ("last", slice(-n_f, None))):
                    acc.setdefault((m, part), {})[s] = 100 * (pred == d["y"])[:, w][u[:, w]].mean()
        for m in ("PILOT-OAECA", "OAECA-M", "FBCCA"):
            test(rows, f"presentation {m}", ds, acc[m, "last"], acc[m, "first"], "last", "first")
    # 跨被试基线与 FBCCA（§5.1）：40 目标数据集取 T05、T12，其余取 R04；tt-CCA 同理
    base = by_subject(ROOT / "results/t05/C/per_subject.csv", ("dataset", "method"), "acc40_unseen",
                      lambda r: r["method"] in ("fbcca", "ttcca"))
    closed = {**t12, **by_subject(ROOT / "results/r04/per_subject.csv", ("dataset", "method"), "acc_unseen", lambda r: True)}
    base |= {k: {s: v / 100 for s, v in d.items()} for k, d in closed.items() if k not in base}  # T12、R04 已是百分数
    for ds in ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA"):
        for m, name in (("ttcca", "tt-CCA"), ("ottcca", "ott-CCA"), ("cssft", "CSSFT")):
            test(rows, "cross-subject vs FBCCA", ds, base[ds, m], base[ds, "fbcca"], name, "FBCCA")
    prior = by_subject(ROOT / "results/r03/per_subject.csv", ("dataset", "method"), "acc_unseen", lambda r: r["presentation"] == "all")
    prior = {k: {s: v / 100 for s, v in d.items()} for k, d in prior.items()}  # R03 已是百分数
    for ds in ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA"):
        test(rows, "pCIR vs FBCCA", ds, prior[ds, "cir"], prior[ds, "fbcca"], "pCIR", "FBCCA")
    write_csv(ROOT / "results/paper/extra_tests.csv", list(rows[0]), rows)
    for r in rows:
        print(f"{r['claim']:28s} {r['dataset']:10s} {r['a']:15s} {r['mean_a']:6.1f} vs {r['b']:15s} {r['mean_b']:6.1f} "
              f"d={r['mean_diff']:+6.2f} p={r['p_value']:.2g} {r['wins']}/{r['ties']}/{r['losses']}")


if __name__ == "__main__":
    main()
