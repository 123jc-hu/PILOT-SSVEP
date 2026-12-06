"""补齐表 3 的空白格（第二轮次要意见 5）：UCSD 与 Wearable 上免训练 CCA/MSI/MEC 与 tt-CCA 的未见目标准确率。

静态方法的逐试次预测与呈现顺序无关，因此直接对全部试次打分。tt-CCA 的迁移模板取训练被试见过类试次的均值，
与 T05 阶段 C 相同；UCSD 留一被试，Wearable 用 T09 的 10 折。
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t06_ucsd, t09_wearable
from ssvep1 import classical, data, ucsd, wearable

OUT = ROOT / "results/t21"
UNSEEN = np.array([1, 4, 7, 10])
SEEN = np.setdiff1d(np.arange(12), UNSEEN)


def accuracies(wide, y, freqs, folds, blocks):
    """folds: [(训练被试, 测试被试)]，返回 {方法: 逐被试未见准确率}。"""
    keep = np.flatnonzero(np.isin(y, SEEN))
    np.testing.assert_array_equal(y[keep], np.tile(SEEN, blocks))
    out = {m: np.empty(len(wide)) for m in ("cca", "msi", "mec", "ttcca")}
    unseen = np.isin(y, UNSEEN)
    for train, test in folds:
        assert not set(train) & set(test)
        tr = wide[np.ix_(train, keep)]
        transferred = tr.reshape(len(train), blocks, len(SEEN), *tr.shape[-2:]).mean((0, 1))
        for s in test:
            scores = dict(cca=classical.cca_scores(wide[s], freqs), msi=classical.msi_scores(wide[s], freqs),
                          mec=classical.mec_scores(wide[s], freqs),
                          ttcca=classical.ttcca_scores(wide[s], freqs, SEEN, transferred))
            for m, sc in scores.items():
                out[m][s] = (sc.argmax(1) == y)[unseen].mean()
    return out


def main():
    freqs, _ = ucsd.stimulus_table()
    y = np.tile(np.arange(12), ucsd.N_BLOCKS)
    res = {"UCSD": accuracies(t06_ucsd.broadband(), y, freqs,
                              [(tr, [s]) for s, tr in t06_ucsd.subject_folds()], ucsd.N_BLOCKS)}
    y = np.tile(np.arange(12), wearable.N_BLOCKS)
    for el in ("wet", "dry"):
        wide = np.stack([data.preprocess_broadband(wearable.subject_trials(i, el)[0], 0.5)
                         for i in range(1, wearable.N_SUBJECTS + 1)])
        res[f"Wearable-{el}"] = accuracies(wide, y, freqs, [(tr, te) for _, tr, te in t09_wearable.folds()],
                                           wearable.N_BLOCKS)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({d: {m: v.tolist() for m, v in r.items()} for d, r in res.items()}, open(OUT / "per_subject.json", "w"))
    lines = ["# T21 表 3 补齐（未见目标准确率，%，均值 ± 标准差）", "", "| 数据集 | CCA | MSI | MEC | tt-CCA |", "|---|---|---|---|---|"]
    for d, r in res.items():
        lines.append(f"| {d} | " + " | ".join(f"{100 * r[m].mean():.1f} ± {100 * r[m].std(ddof=1):.1f}"
                                               for m in ("cca", "msi", "mec", "ttcca")) + " |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
