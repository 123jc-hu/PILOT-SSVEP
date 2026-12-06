"""论文主结果表：从 T05 阶段 C、T06、T07、T08、T09 的逐被试结果汇总（未见目标准确率，均值 ± 标准差，被试为单位）。"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper"
DATASETS = ("Benchmark", "BETA", "UCSD", "Wearable-wet")
ROWS = [  # (方法键, 显示名, 类别)
    ("cca", "CCA", "免训练"), ("fbcca", "FBCCA", "免训练"),
    ("ttcca", "tt-CCA（朴素扩展）", "跨被试零校准"), ("cir", "群体先验 cir", "跨被试零校准"),
    ("oacca", "OACCA", "无标签在线适应"), ("oaeca_m", "OAECA-M", "无标签在线适应"),
    ("on_dual", "先验在线适应 on_dual", "本文"), ("oacca_teacher", "OACCA + 先验老师", "本文"),
    ("fuse_teacher", "OACCA + 先验老师 + 融合", "本文"), ("oaeca_prior", "OAECA + 先验老师", "本文"),
    ("fuse_prior", "OAECA + 先验老师 + 融合", "本文"),
]


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect():
    values = {}  # (数据集, 方法) -> {被试: 未见准确率}

    def put(ds, method, subject, acc):
        values.setdefault((ds, method), {})[int(subject)] = float(acc)

    for r in read(ROOT / "results/t05/C/per_subject.csv"):
        method = "oacca" if r["method"] == "oacca_original" else r["method"]
        put(r["dataset"], method, r["subject"], r["acc40_unseen"])
    for r in read(ROOT / "results/t06/per_subject.csv"):
        put("UCSD", "oacca" if r["variant"] == "oacca_original" else r["variant"], r["subject"], r["acc12_unseen"])
    for name in ("t07", "t08"):
        for r in read(ROOT / f"results/{name}/per_subject.csv"):
            put(r["dataset"], r["variant"], r["subject"], r["acc_unseen"])
    for r in read(ROOT / "results/t09/per_subject.csv"):
        if r["electrode"] == "wet":
            put("Wearable-wet", r["variant"], r["subject"], r["acc_unseen"])
    return values


def main():
    values = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["| 类别 | 方法 | " + " | ".join(DATASETS) + " |", "|---|---|" + "---|" * len(DATASETS)]
    rows = []
    for key, name, kind in ROWS:
        cells = []
        for ds in DATASETS:
            v = values.get((ds, key))
            if v is None:
                cells.append("—")
                continue
            a = np.array(list(v.values()))
            cells.append(f"{100 * a.mean():.1f} ± {100 * a.std(ddof=1):.1f}")
            rows.append(dict(dataset=ds, method=key, n=len(a), mean=a.mean(), sd=a.std(ddof=1)))
        lines.append(f"| {kind} | {name} | " + " | ".join(cells) + " |")
    (OUT / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "main_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
