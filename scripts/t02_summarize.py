"""从已完成的折级得分生成 T02 的判读及诊断。"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.t02_mechanism import RESULTS, RUNS, SCORES, SHIFTS_MS
from scripts.wp1_summarize import EXTERNAL, OUTPUT as WP1_RESULTS, SCORES as WP1_SCORES
from scripts.wp1_summarize import fmt_mean, fmt_pair, paired, write_csv
from ssvep1 import data
from ssvep1.latency import estimate_latency


METHODS = ("fbcca", "cir", "sc")
ENCODERS = ("sc_deep", "sc_wide")
PAIR_FIELDS = ("condition", "split", "tw", "metric", "method", "reference", "n", "mean", "sd",
               "reference_mean", "reference_sd", "mean_diff", "sd_diff", "p_value", "wins", "ties", "losses")


def predictions(directory, folds, labels, unseen, methods):
    result = {method: np.empty((35, len(labels)), dtype=int) for method in methods}
    covered = []
    for fold, _, test in folds:
        path = directory / f"fold{fold}.npz"
        with np.load(path) as file:
            assert np.array_equal(file["subjects"], np.repeat(np.array(test) + 1, len(labels))), path
            assert np.array_equal(file["y"], np.tile(labels, len(test))), path
            assert np.array_equal(file["unseen"], unseen), path
            for method in methods:
                scores = file[method]
                assert scores.shape == (len(test) * len(labels), 40) and np.isfinite(scores).all(), path
                result[method][test] = scores.argmax(axis=1).reshape(len(test), len(labels))
        covered.extend(test)
    assert sorted(covered) == list(range(35)), directory
    return result


def accuracy(predicted, labels, classes):
    mask = np.isin(labels, classes)
    return (predicted[:, mask] == labels[mask]).mean(axis=1)


def comparison(condition, split, tw, metric, method, reference, a, b):
    return dict(condition=condition, split=split, tw=tw, metric=metric, method=method, reference=reference,
                n=len(a), mean=a.mean(), sd=a.std(ddof=1), reference_mean=b.mean(), reference_sd=b.std(ddof=1),
                **paired(a, b))


def closed_references(folds):
    by_subject = {s + 1: fold for fold, _, test in folds for s in test}
    names = ("sc_all", *EXTERNAL.values())
    references = {name: {} for name in names}
    with (WP1_RESULTS / "per_subject.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["split"] == "closed" and float(row["tw"]) == 0.5 and row["method"] in references:
                subject = int(row["subject"][1:])
                values = references[row["method"]]
                assert subject not in values and int(row["fold"]) == by_subject[subject]
                values[subject] = float(row["acc40_all"])
    assert all(set(values) == set(by_subject) for values in references.values())
    return {name: np.array([values[s] for s in range(1, 36)]) for name, values in references.items()}


def model_comparisons(t01, t02, folds, labels, held_out):
    unseen_metric = "acc40_unseen"
    rows, attribution = [], []

    def base(split, tw, method):
        return accuracy(t01[split, tw][method], labels, held_out[split])

    def new(condition, variant, tw, split="grid8"):
        return accuracy(t02[condition, variant, tw], labels, held_out[split])

    def add(condition, split, tw, variant, reference, a, b, metric=unseen_metric):
        row = comparison(condition, split, tw, metric, variant, reference, a, b)
        rows.append(row)
        return row

    sc_ref = new("S0", "sc_ref", 0.5)
    rows_s0 = add("S0", "grid8", 0.5, "sc_ref", "sc_t01", sc_ref, base("grid8", 0.5, "sc"))
    s0_gap = sc_ref.mean() - 0.3643
    s0_passed = abs(s0_gap) <= 0.01
    k1 = {}
    for variant in ENCODERS:
        for tw in (0.3, 0.5, 0.7, 1.0):
            a = new("H1", variant, tw)
            cir_row = add("H1", "grid8", tw, variant, "cir", a, base("grid8", tw, "cir"))
            if tw == 0.5:
                k1[variant] = cir_row
                add("H1", "grid8", tw, variant, "sc_ref", a, sc_ref)
            elif s0_passed:
                add("H1", "grid8", tw, variant, "sc_t01", a, base("grid8", tw, "sc"))

    external = closed_references(folds)
    for variant in ENCODERS:
        a = new("H1c", variant, 0.5, "closed")
        for name, expected in external.items():
            if s0_passed or name != "sc_all":
                add("H1c", "closed", 0.5, variant, name, a, expected, metric="acc40_all")

    for tw in (0.5, 1.0):
        fixed = new("H2", "sc_d1_fixw", tw)
        d1 = new("H2", "sc_d1", tw)
        attribution.append(add("H2", "grid8", tw, "sc_d1_fixw", "cir", fixed, base("grid8", tw, "cir")))
        attribution.append(add("H2", "grid8", tw, "sc_d1", "sc_d1_fixw", d1, fixed))
        if s0_passed:
            attribution.append(add("H2", "grid8", tw, "sc_t01", "sc_d1", base("grid8", tw, "sc"), d1))
        elif tw == 0.5:
            attribution.append(add("H2", "grid8", tw, "sc_ref", "sc_d1", sc_ref, d1))

    for split in ("grid8", "extrap"):
        condition = f"H3_{split}"
        for tw in (0.5, 1.0):
            a = new(condition, "sc_stimnl", tw, split)
            for method in ("fbcca", "cir"):
                add(condition, split, tw, "sc_stimnl", method, a, base(split, tw, method))
            if split == "grid8" and tw == 0.5:
                k3 = add(condition, split, tw, "sc_stimnl", "sc_ref", a, sc_ref)
            elif s0_passed:
                add(condition, split, tw, "sc_stimnl", "sc_t01", a, base(split, tw, "sc"))

    return rows, attribution, rows_s0, s0_gap, s0_passed, k1, k3


def shift_metrics(folds, labels, unseen, baseline):
    methods = ("fbcca", "cir", "sc_ref")
    base = predictions(SCORES / "shift/0", folds, labels, unseen, methods)
    for method in methods:
        assert np.array_equal(base[method], baseline[method]), method
    groups = {"unseen": unseen, "seen": np.setdiff1d(np.arange(40), unseen)}
    rows = []
    for delta in SHIFTS_MS:
        score_dir = SCORES / "shift" / str(delta)
        current = base if delta == 0 else predictions(score_dir, folds, labels, unseen, methods)
        for method in methods:
            row = dict(delta_ms=delta, method=method, n=35)
            for name, classes in groups.items():
                metric = f"acc40_{name}"
                a = accuracy(current[method], labels, classes)
                baseline_acc = accuracy(base[method], labels, classes)
                row.update({metric: a.mean(), f"{metric}_sd": a.std(ddof=1),
                            f"{metric}_diff_from_zero": (a - baseline_acc).mean()})
            rows.append(row)
    return rows


def error_metrics(t01, labels, freqs, phases, held_out):
    # Benchmark 的邻频与同相位集合互斥，随机参照排除真实标签。
    adjacent = np.isclose(np.abs(freqs[:, None] - freqs), 0.2)
    same_phase = np.isclose(np.exp(1j * phases[:, None]), np.exp(1j * phases)) & ~np.eye(40, dtype=bool)
    assert not (adjacent & same_phase).any()
    categories = {"adjacent_0.2Hz": adjacent, "same_phase": same_phase,
                  "other": ~(adjacent | same_phase | np.eye(40, dtype=bool))}
    rows = []
    for split in ("grid8", "grid32"):
        pred_by_method = t01[split, 0.5]
        for method, pred in pred_by_method.items():
            errors = np.isin(labels, held_out[split]) & (pred != labels)
            true = np.broadcast_to(labels, pred.shape)[errors]
            actual = pred[errors]
            for group, mask in categories.items():
                hits = int(mask[true, actual].sum())
                rows.append(dict(analysis="error_type", split=split, method=method, group=group,
                                 trial_count=len(true), count=hits, proportion=hits / len(true),
                                 random_expected=mask[true].sum(axis=1).mean() / 39))

    unseen = held_out["grid32"]
    seen_f = freqs[np.setdiff1d(np.arange(40), unseen)]
    out = (freqs[unseen] < seen_f.min()) | (freqs[unseen] > seen_f.max())
    distance = np.round(np.abs(freqs[unseen, None] - seen_f).min(axis=1), 1)
    groups = {f"{d:.1f}Hz": unseen[(distance == d) & ~out] for d in np.unique(distance[~out])}
    groups["outside_range"] = unseen[out]
    for method, pred in t01["grid32", 0.5].items():
        for group, classes in groups.items():
            a = accuracy(pred, labels, classes)
            rows.append(dict(analysis="distance", split="grid32", method=method, group=group,
                             targets=len(classes), trial_count=35 * np.isin(labels, classes).sum(),
                             acc40_unseen=a.mean(), acc40_unseen_sd=a.std(ddof=1)))
    return rows


def subject_diagnostics(t01, labels, freqs, phases, unseen):
    delays = []
    start = round(data.ONSET * data.FS)
    stop = start + 5 * data.FS
    for subject in range(1, 36):
        raw = loadmat(data.RAW / "benchmark/mat" / f"S{subject}.mat")["data"]
        oz = raw[data.CH[7], start:stop, :8, :].transpose(1, 0, 2)
        delays.append(1000 * estimate_latency(oz, freqs[:8], phases[:8]))
        del raw, oz

    delays = np.asarray(delays)
    assert np.isfinite(delays).all()
    median = float(np.median(delays))
    deviation = np.abs(delays - median)
    a = {method: accuracy(pred, labels, unseen) for method, pred in t01["grid8", 0.5].items()}
    quality = accuracy(t01["grid8", 1.0]["fbcca"], labels, np.arange(40))
    gains = {method: np.round(a[method] - a["fbcca"], 12) for method in ("cir", "sc")}
    rows = [dict(subject=f"S{i+1}", latency_ms=delays[i], latency_deviation_ms=deviation[i],
                 fbcca_acc40_all_1s=quality[i], fbcca_acc40_unseen=a["fbcca"][i], cir_acc40_unseen=a["cir"][i],
                 sc_acc40_unseen=a["sc"][i], cir_minus_fbcca=gains["cir"][i], sc_minus_fbcca=gains["sc"][i])
            for i in range(35)]
    correlations = [(method, variable, spearmanr(gain, values)) for method, gain in gains.items()
                    for variable, values in (("延迟偏离绝对值", deviation), ("1.0 s FBCCA 全目标准确率", quality))]
    return rows, median, correlations


def write_gate(rows, attribution, s0, gap, s0_passed, k1, k3, median, correlations, shifts, errors):
    def passed(row, effect, p):
        return row["mean_diff"] >= effect and row["p_value"] < p

    def status(ok):
        return "通过" if ok else "不通过"

    s1_passed = 120 <= median <= 155
    k1_passes = [name for name in ENCODERS if passed(k1[name], 0.03, 0.025)]
    k2 = attribution[0]
    lines = ["# T02 机制与诊断判读", "",
             "主分析采用 grid8、0.5 s、40 选 1 的未见目标试次。35 名被试各测试一次。"
             "均值 ± 样本标准差及胜/平/负均以被试为单位。双侧 Wilcoxon 检验报告原始 p 值，K1 使用 Bonferroni 阈值 0.025。", "",
             "## 预设门槛", "", "| 门槛 | 预设标准 | 实测 | 判定 |", "|---|---|---|---|",
             f"| S0 | `sc_ref` 距 T01 的 36.43% 不超过 1 个百分点 | {fmt_pair(s0)}，距 36.43% {gap*100:+.4f} 个百分点 | {status(s0_passed)} |",
             f"| S1 | 35 名被试视觉延迟的中位数在 [120, 155] ms | {median:.2f} ms | {status(s1_passed)} |"]
    for name in ENCODERS:
        lines.append(f"| K1 `{name}` | 相对 CIR ≥ 3 个百分点，p < 0.025 | {fmt_pair(k1[name])} | {status(name in k1_passes)} |")
    lines += [f"| K2 | `sc_d1_fixw` 相对 CIR ≥ 2 个百分点，p < 0.05 | {fmt_pair(k2)} | {status(passed(k2, 0.02, 0.05))} |",
              f"| K3 | `sc_stimnl` 相对 `sc_ref` ≥ 3 个百分点，p < 0.05 | {fmt_pair(k3)} | {status(passed(k3, 0.03, 0.05))} |",
              "", "## 论文 1 决策", ""]
    if k1_passes:
        best = max(k1_passes, key=lambda name: k1[name]["mean_diff"])
        lines.append(f"**K1 通过，按决策表采用方法与边界的定位。** T03 在 BETA 上使用 `{best}`、CIR 和 FBCCA 独立复现。")
    else:
        lines.append("**K1 不通过，按决策表采用边界论文的定位。** T03 使用 `sc`（lin）、CIR 和 FBCCA，重点检验迁移边界与跨数据集表现。")
    if not s0_passed:
        lines.append("S0 未通过，0.5 s grid8 的线性参考使用本轮 `sc_ref`。其他窗长或划分缺少同条件的重训参考，相应比较留空。Q5、Q6 使用 T01 作为历史诊断数据。")

    lines += ["", "## H1、H1c、H2、H3 的描述性比较", "",
              "归因链的第一步同时改变了训练损失和训练流程。封闭集 参照沿用同一被试划分，预处理有差异。", "",
              "| 条件 | 窗长 | 方法 − 参照 | 均值、差值和配对统计 |", "|---|---|---|---|"]
    for r in rows:
        if r["condition"] != "S0":
            lines.append(f"| {r['condition']} | {r['tw']:.1f} s | `{r['method']}` − `{r['reference']}` | {fmt_pair(r)} |")

    lines += ["", "## D1 时移诊断", "", "δ 为测试片段截窗起点相对 0.14 s 的平移量。下表为 40 选 1 的被试均值。", "",
              "| δ (ms) | 方法 | 未见目标 | 见过目标 | 未见目标相对 δ=0 的差（百分点） |", "|---|---|---|---|---|"]
    for r in shifts:
        lines.append(f"| {r['delta_ms']:+d} | {r['method']} | {r['acc40_unseen']:.2%} | "
                     f"{r['acc40_seen']:.2%} | {100*r['acc40_unseen_diff_from_zero']:+.2f} |")

    lines += ["", "## Q5 T01 错误结构与频率覆盖", "",
              "错误类别比例以未见目标的错误试次为分母。随机参照在每个真实目标的 39 个错误候选中均匀抽取。", "",
              "| 划分 | 方法 | 错误类别 | 实测比例 | 随机期望 | 错误试次 |", "|---|---|---|---|---|---|"]
    for r in errors:
        if r["analysis"] == "error_type":
            lines.append(f"| {r['split']} | {r['method']} | {r['group']} | {r['proportion']:.2%} | "
                         f"{r['random_expected']:.2%} | {r['trial_count']} |")
    lines += ["", "grid32 内插目标按最近训练频率距离分组，范围外的 4 个目标合为一组。", "",
              "| 方法 | 与最近见过频率的距离 | 目标数 | 未见目标准确率 |", "|---|---|---|---|"]
    for r in errors:
        if r["analysis"] == "distance":
            lines.append(f"| {r['method']} | {r['group']} | {r['targets']} | {r['acc40_unseen']:.2%} ± {r['acc40_unseen_sd']:.2%} |")

    lines += ["", "## Q6 T01 被试间差异", "",
              "视觉延迟使用测试被试的有标签数据事后估计，训练、推理及 D1 截窗偏移均未使用这些估计。"
              "1.0 s FBCCA 全目标准确率用作信号质量代理。", ""]
    if s1_passed:
        lines += ["| 相对 FBCCA 的增益 | 被试变量 | Spearman ρ | 原始 p 值 |", "|---|---|---|---|"]
        for method, variable, fit in correlations:
            lines.append(f"| {method} | {variable} | {fit.statistic:+.3f} | {fit.pvalue:.4g} |")
    else:
        lines.append("S1 未通过，按任务说明暂停 Q6 判读。逐被试延迟估计见 subjects.csv。")

    lines += ["", "[任务说明](../../docs/tasks/T02_wp1_mechanism.md) · [汇总](summary.csv) · [归因](attribution.csv) · "
              "[时移](shift.csv) · [误差](errors.csv) · [被试](subjects.csv)", ""]
    (RESULTS / "gate.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    folds = data.folds()
    labels = np.tile(np.arange(40), 6)
    freqs, phases = data.stimulus_table()
    held_out = {split: data.target_split(freqs, split) for split in ("grid8", "grid32", "extrap")}
    held_out["closed"] = np.arange(40)
    t01 = {(split, tw): predictions(WP1_SCORES / split / f"tw{tw}", folds, labels, held_out[split], METHODS)
           for split, windows in (("grid8", (0.3, 0.5, 0.7, 1.0)), ("grid32", (0.5,)), ("extrap", (0.5, 1.0)))
           for tw in windows}
    t02 = {}
    for conditions in RUNS.values():
        for condition, split, variants, windows in conditions:
            unseen = np.array([], dtype=int) if split == "closed" else held_out[split]
            for variant in variants:
                for tw in windows:
                    folder = SCORES / condition / variant / f"tw{tw}"
                    t02[condition, variant, tw] = predictions(folder, folds, labels, unseen, (variant,))[variant]

    rows, attribution, s0, gap, s0_passed, k1, k3 = model_comparisons(t01, t02, folds, labels, held_out)
    baseline = dict(**t01["grid8", 0.5], sc_ref=t02["S0", "sc_ref", 0.5])
    shifts = shift_metrics(folds, labels, held_out["grid8"], baseline)
    errors = error_metrics(t01, labels, freqs, phases, held_out)
    subjects, median, correlations = subject_diagnostics(t01, labels, freqs, phases, held_out["grid8"])

    write_csv(RESULTS / "summary.csv", PAIR_FIELDS, rows)
    write_csv(RESULTS / "attribution.csv", PAIR_FIELDS, attribution)
    write_csv(RESULTS / "shift.csv", tuple(shifts[0]), shifts)
    error_fields = ("analysis", "split", "method", "group", "targets", "trial_count", "count", "proportion",
                    "random_expected", "acc40_unseen", "acc40_unseen_sd")
    write_csv(RESULTS / "errors.csv", error_fields, errors)
    write_csv(RESULTS / "subjects.csv", tuple(subjects[0]), subjects)
    write_gate(rows, attribution, s0, gap, s0_passed, k1, k3, median, correlations, shifts, errors)


if __name__ == "__main__":
    main()
