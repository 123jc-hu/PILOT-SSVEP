"""R03：未见目标首次呈现（第 1 个 block）与之后的准确率，以及 PILOT-OAECA − OAECA-M 的被试 bootstrap 区间。0.5 s，只读已存预测。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e01_eldbeta as e01, t10_window_curve as t10
from scripts.wp1_summarize import paired, write_csv

RESULTS = ROOT / "results/r03"
DATASETS = {"Benchmark": 40, "BETA": 40, "UCSD": 12, "Wearable": 12, "eldBETA": 9}   # 目标数
METHODS = dict(fbcca="FBCCA", cir="pCIR", oacca="OACCA", oaeca_m="OAECA-M", on_dual="pCIR-OA", oacca_teacher="OACCA+T",
               fuse_prior="PILOT-OAECA")
PAIRS = (("fuse_prior", "oaeca_m"), ("oacca_teacher", "oacca"))


def predictions(name):
    """逐被试返回 (预测, 未见目标编号)。"""
    if name == "eldBETA":
        for s in range(1, 101):
            yield np.load(e01.PREDICTIONS / f"w0.5/S{s}.npz"), e01.UNSEEN
        return
    unseen = t10.load_dataset(name, 0.5).unseen
    for s in range(1, t10.SUBJECTS[name] + 1):
        yield t10.saved_predictions(name, s), unseen


def bootstrap(diff):
    draws = np.random.default_rng(0).integers(len(diff), size=(10000, len(diff)))
    return np.percentile(diff[draws].mean(1), [2.5, 97.5])


def main():
    rows, summary = [], []
    lines = ["# R03 未见目标的首次呈现与之后的呈现", "",
             "0.5 s，未见目标准确率（%），每名被试先在 10 种顺序上平均。首次呈现为第 1 个 block，每名被试的未见目标试次数为 "
             "8、8、4、4、3。配对双侧 Wilcoxon，未校正。", "",
             "| 数据集 | 时段 | " + " | ".join(METHODS.values()) + " | PILOT-OAECA − OAECA-M | OACCA+T − OACCA |",
             "|---|---|" + "---|" * (len(METHODS) + 2)]
    intervals = ["", "## PILOT-OAECA − OAECA-M 的 95% 区间（被试 bootstrap，10,000 次，百分位法）", ""]
    for name, n in DATASETS.items():
        acc = {(part, m): [] for part in ("first", "later", "all") for m in METHODS}
        for s, (d, unseen) in enumerate(predictions(name), 1):
            y, orders = d["y"], d["orders"]
            first = orders < n   # 试次按 block 存放，编号小于目标数即第 1 个 block
            assert first[:, :n].all() and not first[:, n:].any()
            mask = np.isin(y, unseen)
            for part, sel in (("first", first & mask), ("later", ~first & mask), ("all", mask)):
                for m in METHODS:
                    acc[part, m].append(100 * (d[m] == y)[sel].mean())
                    rows.append(dict(dataset=name, subject=s, presentation=part, method=m, acc_unseen=acc[part, m][-1]))
        acc = {k: np.array(v) for k, v in acc.items()}
        for part in ("first", "later"):
            tests = [paired(acc[part, a], acc[part, b]) for a, b in PAIRS]
            summary += [dict(dataset=name, presentation=part, a=a, b=b, mean_a=acc[part, a].mean(), mean_b=acc[part, b].mean(), **t)
                        for (a, b), t in zip(PAIRS, tests)]
            lines.append(f"| {name} | {part} | " + " | ".join(f"{acc[part, m].mean():.1f}" for m in METHODS) + " | "
                         + " | ".join(f"{t['mean_diff']:+.1f}（p = {t['p_value']:.2g}）" for t in tests) + " |")
        diff = acc["all", "fuse_prior"] - acc["all", "oaeca_m"]
        lo, hi = bootstrap(diff)
        intervals.append(f"- {name}：{diff.mean():+.2f}，{lo:.2f} 到 {hi:.2f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "per_subject.csv", list(rows[0]), rows)
    write_csv(RESULTS / "summary.csv", list(summary[0]), summary)
    (RESULTS / "report.md").write_text("\n".join(lines + intervals) + "\n", encoding="utf-8")
    print("\n".join(lines + intervals))


if __name__ == "__main__":
    main()
