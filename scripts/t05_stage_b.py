"""T05 阶段 B 的单被试计时、0.6 s OAECA-M 对照和 A2 判读。"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.t05_baselines import BLOCKS, COMMIT, DATASETS, PHASES, SEEDS, SUBJECTS, itr, load_filtered_trials
from scripts.wp1_summarize import write_csv
from ssvep1 import data, oacca, oaeca

RESULTS = ROOT / "results/t05/B"
PREDICTIONS = data.CACHE.parent / "results/t05/B"
SAMPLE_COUNT = 150
DELAYS = {"Benchmark": 35, "BETA": 33}
NEIGHBORS = {"Benchmark": 12, "BETA": 10}
THRESHOLDS = {"Benchmark": 3.85, "BETA": 5.65}
METHODS = ("oaeca_m", "oacca_simplified", "oacca_original")
DIFFERENCES = (
    "阶段 B 固定 0.6 s，种子 0–9 全试次重排。B03 评估多个窗长，未给出重排种子。",
    "沿用阶段 A 的梳状陷波、Chebyshev I 参数、滤波前截取范围及逐通道标准化。"
    "Benchmark 延迟 35 点，BETA 延迟 33 点。",
    "OAECA-M 和简化 OACCA 的参考按 B03 式 1 从 1/fs 起，用数据集相位及五次谐波。"
    "原作者 OACCA 保留阶段 A 的硬编码相位及零起点。",
    "B03 引用 msSAME 的邻域优化值，未给出 OAECA 的具体数值。采用该引用作者 eTRCA 示例的 "
    "Benchmark 12、BETA 10。沿频率维平移边缘邻域，等距借低频。用逐类充分统计量计算拼接最小二乘。",
    "MITL 在各模型的 40 类融合得分上逐试次减最小值后算可靠度，全相同时记 0。"
    "六项按 B03 式 15 直接相加，子带线性合并。",
    "先输出再用 MITL 伪标签更新 PSF、OMSCCA、模板及 GSF。"
    "冷启动从 CCA 开始，缺失所需模板或滤波器的附加项记 0。类内散度奇异时暂缓该子带 GSF。",
    "A2 只以 B03 §II-B 的简化 OACCA 为对照。原作者 OACCA 在相同 EEG 与顺序上的结果仅作描述。",
)


def prediction_path(dataset, subject):
    return PREDICTIONS / dataset / f"S{subject}.npz"


def run_subject(job):
    dataset, subject = job
    path = prediction_path(dataset, subject)
    if path.is_file():
        with np.load(path) as stored:
            return dataset, subject, float(stored["elapsed_seconds"])
    tick = perf_counter()
    x, freqs, phases = load_filtered_trials(dataset, subject, DELAYS[dataset])
    x = x[..., :SAMPLE_COUNT]
    orders = np.stack([np.random.default_rng(seed).permutation(len(x)) for seed in SEEDS])
    labels = np.tile(np.arange(40), BLOCKS[dataset])[orders]
    original = oacca.prepare_trials(x, freqs, PHASES)
    simplified = oacca.prepare_trials(x, freqs, phases, sample_offset=1)
    extended = oaeca.prepare_trials(x, freqs, phases, NEIGHBORS[dataset])
    predictions = {method: np.empty(orders.shape, dtype=np.uint8) for method in METHODS}
    for j, order in enumerate(orders):
        scores = {
            "oaeca_m": oaeca.score_stream(extended, order),
            "oacca_simplified": oacca.score_stream(simplified, order, simplified=True),
            "oacca_original": oacca.score_stream(original, order),
        }
        for method in METHODS:
            assert np.isfinite(scores[method]).all(), (dataset, subject, method, SEEDS[j])
            predictions[method][j] = scores[method].argmax(axis=1)
    elapsed = perf_counter() - tick
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, subjects=np.full(len(x), subject), y=labels, order=orders, seeds=SEEDS,
                 window_samples=SAMPLE_COUNT, elapsed_seconds=elapsed, **predictions)
    tmp.replace(path)
    return dataset, subject, elapsed


def subject_metrics(dataset, subject):
    path = prediction_path(dataset, subject)
    n = BLOCKS[dataset] * 40
    orders = np.stack([np.random.default_rng(seed).permutation(n) for seed in SEEDS])
    row = dict(dataset=dataset, subject=subject, window_s=SAMPLE_COUNT / data.FS)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["subjects"], np.full(n, subject))
        np.testing.assert_array_equal(saved["order"], orders)
        np.testing.assert_array_equal(saved["y"], orders % 40)
        np.testing.assert_array_equal(saved["seeds"], SEEDS)
        assert saved["window_samples"] == SAMPLE_COUNT, path
        for method in METHODS:
            preds = saved[method]
            assert preds.shape == orders.shape and np.all(preds < 40), (path, method)
            acc = (preds == saved["y"]).mean(axis=-1)
            row[f"{method}_acc"] = acc.mean()
            row[f"{method}_itr"] = itr(acc, SAMPLE_COUNT).mean()
    for base in METHODS[1:]:
        row[f"oaeca_minus_{base}_pp"] = 100 * (row["oaeca_m_acc"] - row[f"{base}_acc"])
    return row


def summarize(jobs):
    rows = [subject_metrics(dataset, subject) for dataset, subject in jobs]
    write_csv(RESULTS / "per_subject.csv", tuple(rows[0]), rows)
    grouped = []
    for dataset in DATASETS:
        local = [row for row in rows if row["dataset"] == dataset]
        assert len(local) == SUBJECTS[dataset]
        row = dict(dataset=dataset, window_s=SAMPLE_COUNT / data.FS, n=len(local), a2_threshold_pp=THRESHOLDS[dataset])
        for key in rows[0]:
            if key not in ("dataset", "subject", "window_s"):
                values = np.array([person[key] for person in local])
                row[f"{key}_mean"] = values.mean()
                row[f"{key}_sd"] = values.std(ddof=1)
        row["a2_pass"] = row["oaeca_minus_oacca_simplified_pp_mean"] >= THRESHOLDS[dataset]
        grouped.append(row)
    write_csv(RESULTS / "summary.csv", tuple(grouped[0]), grouped)
    write_gate(grouped)


def write_gate(rows):
    lines = ["# T05 阶段 B · OAECA-M 锚点复现", "",
             "0.6 s，所有 40 类，10 种全试次随机顺序。准确率先按被试和顺序计算，再取被试平均。"
             "提升以百分点计。原作者版 OACCA 在同一输入上的差值仅作描述。", "",
             "| 数据集 | OAECA-M | 简化 OACCA | 原作者 OACCA | 相对简化版提升 | A2 门槛 | 判定 | 相对原作者版提升 |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in rows:
        acc = " | ".join(f"{row[f'{method}_acc_mean']:.2%}" for method in METHODS)
        decision = "通过" if row["a2_pass"] else "不通过"
        lines.append(f"| {row['dataset']} | {acc} | {row['oaeca_minus_oacca_simplified_pp_mean']:+.2f} | "
                     f"{row['a2_threshold_pp']:.2f} | {decision} | {row['oaeca_minus_oacca_original_pp_mean']:+.2f} |")
    passed = all(row["a2_pass"] for row in rows)
    decision = "通过" if passed else "不通过"
    lines += ["", f"**A2 {decision}。**"]
    if not passed:
        lines.append("按预设，阶段 C 可继续比较，OAECA-M 标注“未能复现原文”。")
    lines += ["", "## 与论文的差异", "", *(f"- {text}" for text in DIFFERENCES), "",
              "逐被试和汇总结果见 [per_subject.csv](per_subject.csv) 和 [summary.csv](summary.csv)。"]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T05-B | A2 {decision}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"T05-B | {args.mode} | CPU | {args.workers} 进程", flush=True)
    if args.mode == "pilot":
        dataset, subject, seconds = run_subject(("Benchmark", 1))
        subject_metrics(dataset, subject)
        (RESULTS / "pilot_timing.json").write_text(json.dumps(dict(dataset=dataset, subject=subject,
                                                                  elapsed_seconds=seconds), indent=2) + "\n")
        print(f"T05-B | {dataset} S{subject} | {seconds:.2f}s", flush=True)
        return

    cfg = dict(upstream_oacca_commit=COMMIT, device="cpu", workers=args.workers, subjects=SUBJECTS, blocks=BLOCKS,
               seeds=SEEDS, window_samples=SAMPLE_COUNT, delay_samples=DELAYS, targets=40, gaze_shift_seconds=0.5,
               n_neig=NEIGHBORS, delta=oaeca.DELTA, methods=METHODS, a2_reference="oacca_simplified",
               a2_threshold_pp=THRESHOLDS, predictions=str(PREDICTIONS), differences=DIFFERENCES)
    (RESULTS / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    jobs = [(dataset, subject) for dataset in DATASETS for subject in range(1, SUBJECTS[dataset] + 1)]
    with mp.get_context("fork").Pool(processes=args.workers) as pool:
        for dataset, subject, seconds in pool.imap_unordered(run_subject, jobs):
            print(f"T05-B | {dataset} S{subject} | {seconds:.2f}s", flush=True)
    summarize(jobs)


if __name__ == "__main__":
    main()
