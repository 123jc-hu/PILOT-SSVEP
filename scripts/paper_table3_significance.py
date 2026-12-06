"""表 3 的显著性星号：每种带教师的方法与同一宿主不带教师相比，配对双侧 Wilcoxon（0.5 s，未见目标准确率）。

OACCA、OAECA 两族取 T17，在线 TDCA 一族取 T12 阶段 B；配对按被试编号对齐。
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wp1_summarize import paired, write_csv

DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable")
# (表 3 显示名, 方法键, 宿主键, 来源)
PAIRS = [
    ("OACCA+T", "oacca_teacher", "oacca", "t17"), ("PILOT-OACCA", "fuse_teacher", "oacca", "t17"),
    ("OAECA+T", "oaeca_prior", "oaeca_m", "t17"), ("PILOT-OAECA", "fuse_prior", "oaeca_m", "t17"),
    ("OTDCA+T", "otdca_teacher", "otdca", "t12"), ("PILOT-OTDCA", "fuse_otdca", "otdca", "t12"),
]


def load():
    acc = {}  # (来源, 数据集, 方法) -> {被试: 准确率 %}
    for r in csv.DictReader(open(ROOT / "results/t17/per_subject.csv")):
        acc.setdefault(("t17", r["dataset"], r["method"]), {})[int(r["subject"])] = float(r["acc_unseen"])
    for r in csv.DictReader(open(ROOT / "results/t12/B/per_subject.csv")):
        if r["window"] == "0.5":
            acc.setdefault(("t12", r["dataset"], r["method"]), {})[int(r["subject"])] = float(r["acc_unseen"])
    return acc


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    acc = load()
    rows = []
    for ds in DATASETS:
        block = []
        for name, method, host, src in PAIRS:
            a, b = acc[src, ds, method], acc[src, ds, host]
            assert a.keys() == b.keys()  # 配对必须是同一组被试
            subjects = sorted(a)
            r = paired(np.array([a[s] for s in subjects]), np.array([b[s] for s in subjects]))
            block.append(dict(dataset=ds, method=name, host=host, n=len(subjects),
                              mean=np.mean([a[s] for s in subjects]), host_mean=np.mean([b[s] for s in subjects]),
                              **r))
        for row, p_holm in zip(block, holm(np.array([row["p_value"] for row in block]))):
            row.update(p_holm=p_holm, stars=stars(row["p_value"]), stars_holm=stars(p_holm))
        rows += block
    out = ROOT / "results/paper/table3_significance.csv"
    write_csv(out, list(rows[0]), rows)
    for r in rows:
        print(f"{r['dataset']:10s} {r['method']:12s} {r['mean']:5.1f} vs {r['host_mean']:5.1f} "
              f"d={r['mean_diff']:+6.2f} p={r['p_value']:.2g} {r['stars']:3s} holm={r['p_holm']:.2g} "
              f"{r['stars_holm']:3s} {r['wins']}/{r['ties']}/{r['losses']}")


if __name__ == "__main__":
    main()
