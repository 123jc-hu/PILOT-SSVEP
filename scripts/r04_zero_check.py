"""R04 补充：tt-CCA 在 Benchmark、BETA 上未见目标为 0% 的原因（补充材料 S6）。

1. 正对照：源模板覆盖全部目标时，同一实现对这些未见目标的准确率，与相同谐波数的 CCA 比较。
2. 候选目标个数：从 40 个目标中随机抽取子集作候选，看已见目标个数减少时未见目标是否会被选中。
得分只与该目标自己的模板有关，因此候选子集直接从全部目标的得分中取列。ott-CCA 在首次选中未见目标之前与此相同。
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r04_closed_set as r04
from scripts import t05_stage_c as c5
from scripts.wp1_summarize import write_csv
from ssvep1 import classical

DRAWS = 50
SUBSETS = dict(Benchmark=((32, 8), (16, 8), (8, 8), (4, 8), (8, 4), (6, 3)), UCSD=((8, 4), (4, 4)), eldBETA=((6, 3), (3, 3)))
SUBSETS |= dict(BETA=SUBSETS["Benchmark"], Wearable=SUBSETS["UCSD"])


def load(name):
    if name in c5.DATASETS:
        ds = c5.load_dataset(name)
        return ds, ds.broadband
    return r04.load(name)


def main():
    rows = []
    for name in ("Benchmark", "BETA", "UCSD", "Wearable", "eldBETA"):
        ds, wide = load(name)
        y, f, seen, unseen = ds.labels, ds.freqs, ds.seen, ds.unseen
        everything = ds._replace(seen=np.arange(len(f)), unseen=np.array([], int))
        trials = np.flatnonzero(np.isin(y, unseen))
        scores, closed, cca, margin = {}, {}, {}, []
        for _, train, test in ds.folds:
            templates, full = r04.transferred(wide, ds, train), r04.transferred(wide, everything, train)
            for s in test:
                scores[s] = classical.ttcca_scores(wide[s][trials], f, seen, templates)
                closed[s] = 100 * (classical.ttcca_scores(wide[s][trials], f, everything.seen, full).argmax(1) == y[trials]).mean()
                cca[s] = 100 * (classical.cca_scores(wide[s][trials], f, classical.TTCCA_HARMONICS).argmax(1) == y[trials]).mean()
                margin.append(scores[s][:, seen].max(1) - scores[s][:, unseen].max(1))
        margin = np.concatenate(margin)
        rng = np.random.default_rng(0)
        for n_seen, n_unseen in SUBSETS[name]:
            acc, chosen = [], []
            for _ in range(DRAWS if (n_seen, n_unseen) != (len(seen), len(unseen)) else 1):
                u = np.sort(rng.choice(unseen, n_unseen, replace=False))
                cand = np.concatenate([np.sort(rng.choice(seen, n_seen, replace=False)), u])
                keep = np.isin(y[trials], u)
                pred = [cand[scores[s][keep][:, cand].argmax(1)] for s in sorted(scores)]
                acc.append(100 * np.mean([(p == y[trials][keep]).mean() for p in pred]))
                chosen.append(100 * np.mean([np.isin(p, u).mean() for p in pred]))
            rows.append(dict(dataset=name, n_seen=n_seen, n_unseen=n_unseen, ttcca_unseen=np.mean(acc), unseen_selected=np.mean(chosen),
                             ttcca_all_templates=np.mean(list(closed.values())), cca=np.mean(list(cca.values())),
                             margin_min=margin.min(), margin_median=np.median(margin)))
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    write_csv(ROOT / "results/r04/zero_check.csv", list(rows[0]), rows)


if __name__ == "__main__":
    main()
