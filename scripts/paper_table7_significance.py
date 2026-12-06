"""表 7（因果动态停止）的显著性星号：带教师的方法与同一宿主不带教师相比，停止时刻、全类准确率和 ITR 各做配对双侧 Wilcoxon，
每个数据集内对全部比较做 Holm 校正。Benchmark、BETA 取 T11 中所选 θ 的行，UCSD、Wearable 取 T15。
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_table3_significance import holm, stars
from scripts.wp1_summarize import paired, write_csv

PAIRS = {  # 数据集 -> [(表 7 显示名, 方法键, 宿主键)]
    "Benchmark": [("PILOT-OAECA", "fuse_prior", "oaeca_m")],
    "BETA": [("PILOT-OAECA", "fuse_prior", "oaeca_m")],
    "UCSD": [("OACCA+T", "oacca_teacher", "oacca"), ("PILOT-OAECA", "fuse_prior", "oaeca_m")],
    "Wearable": [("OACCA+T", "oacca_teacher", "oacca"), ("PILOT-OAECA", "fuse_prior", "oaeca_m")],
}
METRICS = ("stop", "acc_all", "itr")


def load():
    out = {}  # (数据集, 方法) -> {被试: {指标: 值}}
    for r in csv.DictReader(open(ROOT / "results/t11/per_subject.csv")):
        if r["selected"] == "True":
            out.setdefault((r["dataset"], r["method"]), {})[int(r["subject"])] = dict(
                stop=float(r["mean_stop"]), acc_all=100 * float(r["acc_all"]), itr=float(r["itr"]))
    for r in csv.DictReader(open(ROOT / "results/t15/per_subject.csv")):
        out.setdefault((r["dataset"], r["method"]), {})[int(r["subject"])] = dict(
            stop=float(r["stop"]), acc_all=100 * float(r["acc_all"]), itr=float(r["itr"]))
    return out


def main():
    data = load()
    rows = []
    for ds, pairs in PAIRS.items():
        block = []
        for name, method, host in pairs:
            a, b = data[ds, method], data[ds, host]
            assert a.keys() == b.keys()  # 配对必须是同一组被试
            subjects = sorted(a)
            for m in METRICS:
                x = np.array([a[s][m] for s in subjects])
                y = np.array([b[s][m] for s in subjects])
                block.append(dict(dataset=ds, method=name, metric=m, n=len(subjects), mean=x.mean(),
                                  host_mean=y.mean(), **paired(x, y)))
        for row, p_holm in zip(block, holm(np.array([row["p_value"] for row in block]))):
            row.update(p_holm=p_holm, stars=stars(row["p_value"]), stars_holm=stars(p_holm))
        rows += block
    write_csv(ROOT / "results/paper/table7_significance.csv", list(rows[0]), rows)
    for r in rows:
        print(f"{r['dataset']:10s} {r['method']:12s} {r['metric']:8s} {r['mean']:7.2f} vs {r['host_mean']:7.2f} "
              f"p={r['p_value']:.2g} {r['stars']:3s} holm={r['p_holm']:.2g} {r['stars_holm']:3s} "
              f"{r['wins']}/{r['ties']}/{r['losses']}")


if __name__ == "__main__":
    main()
