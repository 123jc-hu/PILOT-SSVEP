"""汇总 T01 的逐被试得分，并执行预设门槛。"""

import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import data


OUTPUT = ROOT / "results/wp1"
SCORES = data.CACHE.parent / "results/wp1"
WINDOWS = (0.3, 0.5, 0.7, 1.0)
SPLITS = ("grid8", "grid32", "extrap")
METHODS = ("fbcca", "cir", "sc")
METRICS = ("acc40_unseen", "acc40_seen", "accU_unseen", "seen_capture", "acc40_all", "itr_all")
EXTERNAL = {"flex": "FlexFusionNet", "cscln": "CSCLN-DDTE", "dg": "DG-Conformer", "ensemble": "Ensemble-DNN"}


def subject_metrics(scores, y, unseen, tw):
    predicted = scores.argmax(axis=1)
    correct = predicted == y
    acc = correct.mean()
    bits = np.log2(40) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / 39)) / np.log(2)
    result = {"acc40_all": acc, "itr_all": 60 * bits / (tw + 0.5)}
    if len(unseen):
        mask = np.isin(y, unseen)
        restricted = scores[np.ix_(mask, unseen)]
        result.update(
            acc40_unseen=correct[mask].mean(),
            acc40_seen=correct[~mask].mean(),
            accU_unseen=(unseen[restricted.argmax(axis=1)] == y[mask]).mean(),
            seen_capture=(~np.isin(predicted[mask], unseen)).mean(),
        )
    return result


def read_fold(split, tw, fold, test, unseen):
    path = SCORES / split / f"tw{tw}" / f"fold{fold}.npz"
    with np.load(path) as file:
        assert np.array_equal(file["subjects"], np.repeat(np.array(test) + 1, 240)), path
        assert np.array_equal(file["y"], np.tile(np.arange(40), 6 * len(test))), path
        assert np.array_equal(file["unseen"], unseen), path
        methods = ("sc_all",) if split == "closed" else METHODS
        scores = {method: file[method].reshape(len(test), 240, 40) for method in methods}
        assert all(np.isfinite(value).all() for value in scores.values()), path
    return scores


def collect():
    folds = data.folds()
    fold_by_subject = {s + 1: fold for fold, _, test in folds for s in test}
    freqs, _ = data.stimulus_table()
    empty = np.array([], dtype=int)
    y = np.tile(np.arange(40), 6)
    results = {}
    for tw in WINDOWS:
        closed = {fold: read_fold("closed", tw, fold, test, empty)["sc_all"] for fold, _, test in folds}
        grid8_fbcca = {}
        for split in ("closed", *SPLITS):
            unseen = empty if split == "closed" else data.target_split(freqs, split)
            for fold, _, test in folds:
                scores = {"sc_all": closed[fold]}
                if split != "closed":
                    scores.update(read_fold(split, tw, fold, test, unseen))
                    if split == "grid8":
                        grid8_fbcca[fold] = scores["fbcca"]
                    else:
                        assert np.array_equal(scores["fbcca"], grid8_fbcca[fold]), (split, tw, fold)
                for method, matrix in scores.items():
                    subjects = results.setdefault((split, tw, method), {})
                    for s, trials in zip(test, matrix):
                        subjects[s + 1] = subject_metrics(trials, y, unseen, tw)

        for file_name, method in EXTERNAL.items():
            path = data.EMERSION / "results_matlab_full" / file_name / f"{file_name}_benchmark_tw{tw}_subjects.csv"
            subjects = {}
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    s = int(row["subject"][1:])
                    assert s not in subjects and int(row["fold"]) == fold_by_subject[s], path
                    subjects[s] = {"acc40_all": float(row["acc"])}
            results["closed", tw, method] = subjects

    assert all(set(subjects) == set(range(1, 36)) for subjects in results.values())
    return results, fold_by_subject


def values(results, split, tw, method, metric):
    subjects = results[split, tw, method]
    return np.array([subjects[s][metric] for s in sorted(subjects)])


def paired(a, b):
    # 相同的离散准确率差值应有相同的秩。
    diff = np.round(a - b, 12)
    return dict(
        mean_diff=float(np.round(diff.mean(), 12)), sd_diff=diff.std(ddof=1),
        p_value=wilcoxon(diff, alternative="two-sided").pvalue if np.any(diff) else 1.0,
        wins=int((diff > 0).sum()), ties=int((diff == 0).sum()), losses=int((diff < 0).sum()),
    )


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(results, fold_by_subject):
    rows = []
    for (split, tw, method), subjects in results.items():
        for s, metrics in sorted(subjects.items()):
            rows.append(dict(split=split, tw=tw, method=method, subject=f"S{s}", fold=fold_by_subject[s], **metrics))
    write_csv(OUTPUT / "per_subject.csv", ("split", "tw", "method", "subject", "fold", *METRICS), rows)

    means = {}
    comparisons = {}
    for (split, tw, method), subjects in results.items():
        for metric in subjects[1]:
            array = values(results, split, tw, method, metric)
            means[split, tw, method, metric] = dict(
                split=split, tw=tw, method=method, metric=metric, n=len(array),
                mean=array.mean(), sd=array.std(ddof=1),
            )

    def compare(split, tw, a, b, metric):
        base = means[split, tw, a, metric]
        va = values(results, split, tw, a, metric)
        vb = values(results, split, tw, b, metric)
        comparisons[split, tw, a, b, metric] = dict(
            **base, reference=b, reference_mean=vb.mean(), reference_sd=vb.std(ddof=1), **paired(va, vb),
        )

    for tw in WINDOWS:
        for split in SPLITS:
            for a, b in combinations(reversed(METHODS), 2):
                for metric in METRICS:
                    compare(split, tw, a, b, metric)
            compare(split, tw, "sc_all", "sc", "acc40_unseen")
        compare("grid8", tw, "sc_all", "fbcca", "acc40_all")
        for name in EXTERNAL.values():
            compare("closed", tw, "sc_all", name, "acc40_all")

    fields = ("split", "tw", "metric", "method", "reference", "n", "mean", "sd", "reference_mean", "reference_sd",
              "mean_diff", "sd_diff", "p_value", "wins", "ties", "losses")
    write_csv(OUTPUT / "summary.csv", fields, [*means.values(), *comparisons.values()])
    return means, comparisons


def fmt_mean(row):
    return f"{row['mean']:.2%} ± {row['sd']:.2%}"


def fmt_pair(row):
    ref = {"mean": row["reference_mean"], "sd": row["reference_sd"]}
    return (f"{fmt_mean(row)} 对 {fmt_mean(ref)}，"
            f"差 {row['mean_diff'] * 100:+.2f} ± {row['sd_diff'] * 100:.2f} 个百分点，"
            f"p={row['p_value']:.4g}，胜/平/负 {row['wins']}/{row['ties']}/{row['losses']}")


def write_gate(results, means, comparisons):
    unseen_metric = "acc40_unseen"
    g0_result = means["grid8", 1.0, "fbcca", "acc40_all"]
    g0 = 0.70 <= g0_result["mean"] <= 0.92
    g1_result = comparisons["grid8", 0.5, "sc", "fbcca", unseen_metric]
    g1_short = comparisons["grid8", 0.3, "sc", "fbcca", unseen_metric]
    g2_result = comparisons["grid8", 0.5, "sc_all", "sc", unseen_metric]
    best = max(EXTERNAL.values(), key=lambda name: means["closed", 0.5, name, "acc40_all"]["mean"])
    g3_result = comparisons["closed", 0.5, "sc_all", best, "acc40_all"]
    g4_result = comparisons["grid8", 0.5, "sc", "cir", unseen_metric]
    g1 = g1_result["mean_diff"] >= 0.05 and g1_result["p_value"] < 0.01 and g1_short["mean_diff"] > 0
    g2 = g2_result["mean_diff"] <= 0.10
    g3 = g3_result["mean_diff"] >= -0.05
    g4 = g4_result["mean_diff"] >= 0.03 and g4_result["p_value"] < 0.05
    gates = [
        ("G0", g0, "FBCCA 1.0 s 的 acc40_all 在 [70%, 92%]", fmt_mean(g0_result)),
        ("G1", g1, "sc − FBCCA ≥ 5 个百分点，p < 0.01，且 0.3 s 差值为正",
         fmt_pair(g1_result) + f"。0.3 s 差 {100 * g1_short['mean_diff']:+.2f} 个百分点"),
        ("G2", g2, "sc_all − sc ≤ 10 个百分点", fmt_pair(g2_result)),
        ("G3", g3, "sc_all 的 acc40_all ≥ 最佳参照 − 5 个百分点（仅作参考）",
         fmt_pair(g3_result) + f"（参照为 {best}）"),
        ("G4", g4, "sc − CIR ≥ 3 个百分点，p < 0.05", fmt_pair(g4_result)),
    ]

    lines = [
        "# T01 v2 判读", "",
        "Benchmark 共 35 名被试，10 折各被试恰好测试一次。主分析为 grid8、0.5 s、40 选 1 的未见目标试次。",
        "表中为被试均值 ± 样本标准差，差值与胜/平/负按比较顺序逐被试配对。p 值来自双侧 Wilcoxon 符号秩检验，保留原始 p 值。", "",
        "## 预设门槛", "", "| 门槛 | 预设标准 | 实测 | 判定 |", "|---|---|---|---|",
    ]
    for key, passed, standard, observed in gates:
        status = "通过" if passed else "不通过"
        if key != "G0" and not g0:
            status, observed = "暂停判读", "待排查 G0"
        lines.append(f"| {key} | {standard} | {observed} | {status} |")

    cir_fbcca = comparisons["grid8", 0.5, "cir", "fbcca", unseen_metric]
    lines += ["", "G2 比较同一批未见目标试次，其中也包含增加训练样本量和训练候选数的影响。"
              "SCNet 的子带权重可训练，CIR 使用固定子带权重，二者差值包含这一差异。",
              "", "## 项目规划决策", ""]
    if not g0:
        lines.append("按 T01 先排查 G0，暂停其余门槛及项目决策。以下数据用于核查。"
                     " [G0 排查记录](../../docs/DEVELOPMENT_LOG.md)")
    elif g1 and g4 and g2:
        lines.append("对应项目规划第 4 节首行，进入 T02 归因，再做 T03 复现。")
    elif (g1 or cir_fbcca["mean_diff"] > 0) and not g4:
        lines.append("对应项目规划第 4 节第二行，转向检验群体先验何时足够、何时失效。")
    elif not g1 and cir_fbcca["mean_diff"] <= 0 and g1_result["mean_diff"] <= 0:
        lines.append("两种群体方法在未见目标上的平均准确率均未高于 FBCCA。按项目规划第 4 节记录负结果并定位原因。")
    else:
        lines.append("该门槛组合需要按项目规划第 4 节复核，G1、G2 和 G4 的判定见上表。")

    lines += ["", "## 封闭集参照", "",
              "四种方法沿用相同的被试划分，预处理与 T01 不完全相同。以下是 acc40_all。", "",
              "| 窗长 | sc_all | " + " | ".join(EXTERNAL.values()) + " |", "|---|---|---|---|---|---|"]
    for tw in WINDOWS:
        row = [fmt_mean(means["closed", tw, name, "acc40_all"]) for name in ("sc_all", *EXTERNAL.values())]
        lines.append(f"| {tw:.1f} s | " + " | ".join(row) + " |")

    lines += ["", "## 内插、稀少源频率与外推", "",
              f"主分析中 CIR 对 FBCCA 的描述性比较为 {fmt_pair(cir_fbcca)}。",
              "下表的每格为 acc40_unseen / accU_unseen 的被试均值。R2、R3 的目标集合与主分析不同。", "",
              "| 划分 | 窗长 | FBCCA | CIR | SCNet |", "|---|---|---|---|---|"]
    for split in SPLITS:
        for tw in WINDOWS:
            row = [f"{means[split, tw, method, unseen_metric]['mean']:.2%} / "
                   f"{means[split, tw, method, 'accU_unseen']['mean']:.2%}" for method in METHODS]
            lines.append(f"| {split} | {tw:.1f} s | " + " | ".join(row) + " |")

    lines += ["", "## 未见目标被判成见过目标的比例", "",
              "分母为全部未见目标试次。FBCCA 的见过与未见分组只用于统计，"
              "其 seen_capture 表示错误自然落在见过类别的基线。", "",
              "| 划分 | 窗长 | FBCCA | CIR | SCNet |", "|---|---|---|---|---|"]
    for split in SPLITS:
        for tw in WINDOWS:
            row = [fmt_mean(means[split, tw, method, "seen_capture"]) for method in METHODS]
            lines.append(f"| {split} | {tw:.1f} s | " + " | ".join(row) + " |")

    fbcca, cir, sc = [values(results, "grid8", 0.5, method, unseen_metric) for method in METHODS]
    correlation = np.corrcoef(sc, cir)[0, 1]
    lines += ["", "## 0.5 s grid8 的逐被试未见目标准确率", "",
              f"35 名被试的 SCNet 与 CIR 准确率 Pearson 相关为 r={correlation:.4f}。"
              f"CIR 低于 FBCCA 的被试有 {int((cir < fbcca).sum())}/35 名。", "",
              "| 被试 | FBCCA | CIR | SCNet |", "|---|---:|---:|---:|"]
    for s, (a, b, c) in enumerate(zip(fbcca, cir, sc), 1):
        lines.append(f"| S{s} | {a:.2%} | {b:.2%} | {c:.2%} |")
    lines += ["", "[任务说明](../../docs/tasks/T01_wp1_feasibility.md) · [项目规划](../../docs/项目规划.md) · "
              "[逐被试指标](per_subject.csv) · [汇总与配对比较](summary.csv)", ""]
    (OUTPUT / "gate.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    results, fold_by_subject = collect()
    means, comparisons = summarize(results, fold_by_subject)
    write_gate(results, means, comparisons)


if __name__ == "__main__":
    main()
