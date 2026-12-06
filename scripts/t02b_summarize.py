"""汇总 T02b 的时移扫描和预设门槛。"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.t02_mechanism import SCORES as D1_SCORES, SHIFTS_MS
from scripts.t02b_latency import DELTAS, GRID, RESULTS, SCORES, TEST_SHIFTS, search_scores, select_oracle_shift
from scripts.wp1_summarize import paired, write_csv
from ssvep1 import data

METHODS = ("fbcca", "cir", "sc_ref")
TEMPLATES = ("cir", "sc_ref")
N_SUBJECTS = 35
ACCURACY = ("acc40_unseen", "acc40_seen")


def collect(labels, unseen):
    mask = np.isin(labels, unseen)
    scores = {method: {} for method in METHODS}
    margins = {method: {} for method in TEMPLATES}
    mismatches = []
    for delta in GRID:
        totals = {method: np.empty((N_SUBJECTS, len(labels), 40)) for method in METHODS}
        band_margins = {method: np.empty((N_SUBJECTS, 5)) for method in TEMPLATES}
        for fold, _, test in data.folds():
            path = SCORES / str(delta) / f"fold{fold}.npz"
            with np.load(path) as file:
                n = len(test)
                np.testing.assert_array_equal(file["y"], np.tile(labels, n), err_msg=str(path))
                np.testing.assert_array_equal(file["subjects"], np.repeat(np.array(test) + 1, len(labels)),
                                              err_msg=str(path))
                np.testing.assert_array_equal(file["unseen"], unseen, err_msg=str(path))
                for method in METHODS:
                    total = file[method]
                    assert np.isfinite(total).all(), (path, method)
                    totals[method][test] = total.reshape(n, len(labels), 40)
                for method in TEMPLATES:
                    bands = file[f"{method}_bands"]
                    assert bands.shape == (n * len(labels), 5, 40), (path, method)
                    np.testing.assert_allclose(bands.sum(axis=1), file[method], rtol=0, atol=1e-5,
                                               err_msg=f"{path} · {method}")
                    values = bands.reshape(n, len(labels), 5, 40)[:, mask].astype(np.float64)
                    truth = np.take_along_axis(values, labels[mask][None, :, None, None], axis=-1)[..., 0]
                    band_margins[method][test] = ((40 * truth - values.sum(axis=-1)) / 39).mean(axis=1)
                if delta in SHIFTS_MS:
                    with np.load(D1_SCORES / "shift" / str(delta) / f"fold{fold}.npz") as d1:
                        for key in ("y", "subjects", "unseen", *METHODS):
                            if not np.array_equal(file[key], d1[key]):
                                mismatches.append(f"D1 δ={delta:+d} ms，fold{fold}，{key}")
        for method in METHODS:
            scores[method][delta] = totals[method]
        for method in TEMPLATES:
            margins[method][delta] = band_margins[method]
        fixed = totals["sc_ref"]
        identity = search_scores(scores["sc_ref"], delta, (0,))
        if not (np.array_equal(identity, fixed) and np.array_equal(identity.argmax(-1), fixed.argmax(-1))):
            mismatches.append(f"Δ={{0}}，δ={delta:+d} ms")
    return scores, margins, mismatches


def accuracy(prediction, labels, mask):
    return (prediction[:, mask] == labels[mask]).mean(axis=1)


def stats(values):
    return dict(mean=values.mean(), sd=values.std(ddof=1))


def summarize_sweep(accuracies, margins):
    rows = []
    for delta in GRID:
        for method in METHODS:
            for metric in ACCURACY:
                rows.append(dict(delta_ms=delta, method=method, metric=metric,
                                 **stats(accuracies[method, delta, metric])))
        for method in TEMPLATES:
            for k, values in enumerate(margins[method][delta].T, 1):
                rows.append(dict(delta_ms=delta, method=method, band=k, metric="unseen_true_class_margin",
                                 **stats(values)))
    write_csv(RESULTS / "sweep.csv", ("delta_ms", "method", "band", "metric", "mean", "sd"), rows)


def half_width(curve, band, sign):
    zero = curve[0][:, band].mean()
    if zero <= 0:
        return np.nan
    last = zero
    for x in range(4, 41, 4):
        value = curve[sign * x][:, band].mean()
        if value <= zero / 2:
            return x - 4 + 4 * (last - zero / 2) / (last - value)
        last = value
    return np.nan


def summarize_oracle(predictions, accuracies, labels, unseen):
    with (ROOT / "results/t02/subjects.csv").open(newline="", encoding="utf-8") as source:
        by_subj = {row["subject"]: float(row["latency_ms"]) for row in csv.DictReader(source)}
    delays = np.array([by_subj[f"S{i+1}"] for i in range(N_SUBJECTS)])
    seen = np.setdiff1d(np.arange(40), unseen)
    rows = [dict(subject=f"S{i+1}", latency_ms=delays[i]) for i in range(N_SUBJECTS)]
    comparisons = {}
    for method in TEMPLATES:
        best = select_oracle_shift(predictions[method], labels, seen)
        zero = accuracies[method, 0, ACCURACY[0]]
        tuned = np.array([accuracies[method, d, ACCURACY[0]][i] for i, d in enumerate(best)])
        for i, row in enumerate(rows):
            row.update({f"{method}_delta_star_ms": best[i], f"{method}_unseen_at_zero": zero[i],
                        f"{method}_unseen_at_delta_star": tuned[i], f"{method}_difference": tuned[i] - zero[i]})
        distribution = dict(zip(*np.unique(best, return_counts=True)))
        comparisons[method] = (distribution, paired(tuned, zero), spearmanr(best, delays))
    write_csv(RESULTS / "oracle.csv", tuple(rows[0]), rows)
    return rows, comparisons


def summarize_search(scores, accuracies, labels, mask):
    rows = []
    index = {}
    for delta in TEST_SHIFTS:
        for method in METHODS:
            control = accuracies[method, delta, ACCURACY[0]]
            fbcca = accuracies["fbcca", delta, ACCURACY[0]]
            variants = ((0,),) if method == "fbcca" else ((0,), (-4, 0, 4), DELTAS,
                        tuple(range(-12, 13, 4)), tuple(range(-20, 21, 4)))
            for offsets in variants:
                predicted = search_scores(scores[method], delta, offsets).argmax(-1)
                values = accuracy(predicted, labels, mask)
                row = dict(delta_test_ms=delta, offsets_ms=" ".join(map(str, offsets)), method=method,
                           analysis=("main" if method == "sc_ref" and offsets == DELTAS else
                                     "control" if offsets == (0,) else "descriptive"), **stats(values))
                for name, comparator in (("fbcca", fbcca), ("unsearched", control)):
                    row.update({f"{name}_{key}": value for key, value in paired(values, comparator).items()})
                rows.append(row)
                index[method, delta, offsets] = row
    write_csv(RESULTS / "search.csv", tuple(rows[0]), rows)
    return index


def report(search, oracle, oracle_comparisons, cir_margins):
    def status(ok):
        return "通过" if ok else "不通过"

    def percent(value):
        return f"{100 * value:.2f}%"

    l1_row = search["sc_ref", 0, DELTAS]
    l1 = l1_row["unsearched_mean_diff"] >= -0.01
    l2_rows = [search["sc_ref", d, DELTAS] for d in (-8, 8)]
    l2 = all(row["fbcca_mean_diff"] >= 0.05 and row["fbcca_p_value"] < 0.025 for row in l2_rows)
    widths = np.array([[half_width(cir_margins, band, sign) for sign in (-1, 1)] for band in range(5)])
    averages = widths.mean(axis=1)
    p1 = np.isfinite(averages).all() and (np.diff(averages) < 0).all()
    lines = [
        "# T02b 时间错配与单试次时延搜索", "",
        "Benchmark，grid8，0.5 s，35 名被试，未见目标 40 选 1。模板固定在 140 ms。",
        "主分析对当前试次的 −8、−4、0、+4、+8 ms 候选平移逐类取最大得分。", "",
        "## 预设判读", "",
        "- **L0 通过。** 与 D1 重合的 7 个平移、10 折和三种方法逐试次得分完全一致。"
        "所有平移在 Δ = {0} 下的 sc_ref 得分和预测逐试次一致。",
        f"- **L1 {status(l1)}。** 对齐时搜索相对 sc_ref 的被试平均变化 "
        f"{l1_row['unsearched_mean_diff'] * 100:+.2f} 个百分点，门槛 ≥ −1.00 个百分点。",
        f"- **L2 {status(l2)}。** ±8 ms 各自要求较 FBCCA 高至少 5 个百分点且 p < 0.025。", "",
        "| 模拟错配（ms） | SCNet 搜索均值 ± SD | FBCCA 均值 ± SD | 差（百分点） | 配对 p | 胜 / 平 / 负 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in l2_rows:
        d = row["delta_test_ms"]
        base = search["fbcca", d, (0,)]
        lines.append(f"| {d:+d} | {percent(row['mean'])} ± {percent(row['sd'])} | "
                     f"{percent(base['mean'])} ± {percent(base['sd'])} | {100 * row['fbcca_mean_diff']:+.2f} | "
                     f"{row['fbcca_p_value']:.5g} | {row['fbcca_wins']} / {row['fbcca_ties']} / {row['fbcca_losses']} |")
    if l1 and l2:
        conclusion = ("单试次搜索满足对齐时的代价门槛，并在 ±8 ms 错配下保住相对 FBCCA 的优势。"
                      "按决策表，T03 和 T04 以加搜索的 SCNet 为主，同时报告不搜索版本。论文 1 写入时间边界和零校准修补。")
    elif l2:
        conclusion = ("单试次搜索在错配时保住优势，对齐时的准确率代价超过门槛。"
                      "按决策表，T03 以不搜索为主，T04 跨库时使用搜索。论文 1 报告这项权衡。")
    else:
        conclusion = ("按预设判据，0.5 s 单试次搜索不足以在 ±8 ms 错配下同时保住相对 FBCCA 的优势。"
                      "按决策表，T04 做数据集层面的对齐，用无标签多试次估计时延，按测试时适应单独报告。论文 1 写入这项边界。")
    lines += ["", f"**决策。** {conclusion}", "", "## Q1 平移与子带边际", "",
              f"**P1 {'成立，结果支持谐波相位解释' if p1 else '未确认谐波相位解释'}。** CIR 各子带真实类边际"
              "分别沿两侧下降至 δ = 0 边际一半时，取首次穿越的位置，按 4 ms 网格线性插值。", "",
              "| CIR 子带 | 负向半宽（ms） | 正向半宽（ms） | 两侧平均（ms） |", "|---:|---:|---:|---:|"]
    for k, ((left, right), average) in enumerate(zip(widths, averages), 1):
        cells = [f"{value:.2f}" if np.isfinite(value) else "未确认" for value in (left, right, average)]
        lines.append(f"| {k} | {' | '.join(cells)} |")
    lines += ["", "## Q2 逐被试神谕平移", "",
              "CIR 与 sc_ref 各自用测试被试的有标签见过试次选平移。并列先取绝对值较小者，再取有符号值较小者。"
              "结果只作诊断上界。", ""]
    for method, (distribution, comp, rho) in oracle_comparisons.items():
        counts = "、".join(f"{shift:+d} ms（{n} 人）" for shift, n in distribution.items())
        lines.append(f"- {method} 的最优平移分布为 {counts}。未见准确率平均变化 "
                     f"{100 * comp['mean_diff']:+.2f} 个百分点，差值 SD {100 * comp['sd_diff']:.2f}，"
                     f"与 T02 Q6 延迟估计的 Spearman ρ = {rho.statistic:.3f}，p = {rho.pvalue:.4g}。")
    lines += ["", "δ = 0 时 CIR 未见准确率低于 10% 的被试", "",
              "| 被试 | CIR 平移（ms） | CIR 准确率变化 | sc_ref 平移（ms） | sc_ref 准确率变化 |",
              "|---|---:|---:|---:|---:|"]
    for row in oracle:
        if row["cir_unseen_at_zero"] < 0.10:
            pairs = [f"{row[f'{m}_delta_star_ms']:+d} | {percent(row[f'{m}_unseen_at_zero'])} → "
                     f"{percent(row[f'{m}_unseen_at_delta_star'])}" for m in TEMPLATES]
            lines.append(f"| {row['subject']} | {' | '.join(pairs)} |")
    lines += ["", "## Q3 主搜索曲线", "",
              "| 模拟错配（ms） | FBCCA | CIR | CIR 搜索 | sc_ref | SCNet 搜索 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for d in TEST_SHIFTS:
        variants = (("fbcca", (0,)), ("cir", (0,)), ("cir", DELTAS), ("sc_ref", (0,)), ("sc_ref", DELTAS))
        values = " | ".join(percent(search[method, d, offsets]["mean"]) for method, offsets in variants)
        lines.append(f"| {d:+d} | {values} |")
    lines += ["", "完整扫移和子带边际见 [sweep.csv](sweep.csv)。逐被试神谕结果见 [oracle.csv](oracle.csv)。"
              "±4、±12、±20 ms 搜索的描述性结果和各组配对检验见 [search.csv](search.csv)。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    labels = np.tile(np.arange(40), 6)
    freqs, _ = data.stimulus_table()
    unseen = data.target_split(freqs, "grid8")
    mask = np.isin(labels, unseen)
    scores, margins, mismatches = collect(labels, unseen)
    if mismatches:
        (RESULTS / "gate.md").write_text("# T02b 时间错配与单试次时延搜索\n\n**L0 不通过。**\n\n"
                                        + "\n".join(f"- {item}" for item in mismatches) + "\n",
                                        encoding="utf-8")
        raise SystemExit("T02b L0 不通过，见 results/t02b/gate.md")
    predictions = {method: {d: scores[method][d].argmax(-1) for d in GRID} for method in METHODS}
    accuracies = {(method, d, key): accuracy(predicted, labels, subset)
                  for method, shifts in predictions.items() for d, predicted in shifts.items()
                  for key, subset in zip(ACCURACY, (mask, ~mask))}
    summarize_sweep(accuracies, margins)
    oracle, comparisons = summarize_oracle(predictions, accuracies, labels, unseen)
    search = summarize_search(scores, accuracies, labels, mask)
    report(search, oracle, comparisons, margins["cir"])
    print(f"T02b 汇总完成 | {RESULTS / 'gate.md'}")


if __name__ == "__main__":
    main()
