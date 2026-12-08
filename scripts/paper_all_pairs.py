"""§5.1：三种 PILOT 变体与表 3 的 12 种现有方法在五个数据集上逐一比较（0.5 s，未见目标准确率）。

配对双侧 Wilcoxon，每种变体在每个数据集的 12 项内做 Holm 校正；配对按被试编号对齐。
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_table3_significance import holm
from scripts.wp1_summarize import paired, write_csv

DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA")
EXISTING = ("cca", "msi", "mec", "fbcca", "ttcca", "ottcca", "cssft", "oacca", "oaeca_m", "omscca", "omstrca", "otdca")
PILOT = {"PILOT-OACCA": "fuse_teacher", "PILOT-OAECA": "fuse_prior", "PILOT-OTDCA": "fuse_otdca"}


def load():
    acc = {}   # (数据集, 方法) -> {被试: 准确率 %}；后读的文件覆盖先读的

    def read(path, column, scale, dataset=None, keep=lambda r: True):
        for r in csv.DictReader(open(ROOT / "results" / path)):
            if keep(r):
                acc.setdefault((dataset or r["dataset"], r["method"]), {})[int(r["subject"])] = scale * float(r[column])

    half = lambda r: r["window"] == "0.5"
    read("t05/C/per_subject.csv", "acc40_unseen", 100)
    read("t12/B/per_subject.csv", "acc_unseen", 1, keep=half)
    read("t17/per_subject.csv", "acc_unseen", 1)
    read("e01/per_subject.csv", "acc_unseen", 1, "eldBETA", half)
    read("r04/per_subject.csv", "acc_unseen", 1)
    filled = json.load(open(ROOT / "results/t21/per_subject.json"))
    for ds, key in (("UCSD", "UCSD"), ("Wearable", "Wearable-wet")):
        for m in ("cca", "msi", "mec"):
            acc[ds, m] = {s: 100 * v for s, v in enumerate(filled[key][m], 1)}
    return acc


def main():
    acc, rows = load(), []
    for name, pilot in PILOT.items():
        for ds in DATASETS:
            group = []
            for m in EXISTING:
                a, b = acc[ds, pilot], acc[ds, m]
                assert a.keys() == b.keys()   # 配对必须是同一组被试
                x, y = (np.array([d[s] for s in sorted(a)]) for d in (a, b))
                group.append(dict(pilot=name, dataset=ds, existing=m, n=len(x), mean=x.mean(), existing_mean=y.mean(), **paired(x, y)))
            for r, p in zip(group, holm([r["p_value"] for r in group])):
                rows.append(dict(r, p_holm=p))
    write_csv(ROOT / "results/paper/all_pairs.csv", list(rows[0]), rows)
    for name in (*PILOT, "PILOT"):
        g = [r for r in rows if r["pilot"].startswith(name)]
        up = [r for r in g if r["p_holm"] < 0.05 and r["mean_diff"] > 0]
        down = [r for r in g if r["p_holm"] < 0.05 and r["mean_diff"] < 0]
        print(f"{name}: {len(g)} 项，Holm 校正后显著更高 {len(up)}（{min(r['mean_diff'] for r in up):.1f} 至 {max(r['mean_diff'] for r in up):.1f}，"
              f"最大校正 p {max(r['p_holm'] for r in up):.2g}），显著更低 {[(r['pilot'], r['dataset'], r['existing'], round(r['mean_diff'], 1)) for r in down]}")


if __name__ == "__main__":
    main()
