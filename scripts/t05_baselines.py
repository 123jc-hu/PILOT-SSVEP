"""T05 阶段 A 的单被试计时、OACCA 锚点实验与预设 A1 汇总。"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import signal
from scipy.io import loadmat
from scipy.special import xlogy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wp1_summarize import write_csv
from ssvep1 import beta, data
from ssvep1.oacca import prepare_trials, score_stream

RESULTS = ROOT / "results/t05/A"
PREDICTIONS = data.CACHE.parent / "results/t05/A"
WINDOW_SAMPLES = tuple(range(150, 376, 25))
SEEDS = tuple(range(10))
DATASETS = ("Benchmark", "BETA")
SUBJECTS = {"Benchmark": 35, "BETA": 70}
BLOCKS = {"Benchmark": 6, "BETA": 4}
DELAY_SAMPLES = {"Benchmark": 30, "BETA": 33}
METHODS = ("cca", "oacca")
ANCHORS = {"Benchmark": {"cca": 94.60, "oacca": 158.87}, "BETA": {"cca": 85.80, "oacca": 123.91}}
COMMIT = "50892d92689ddbfbaa574f88c7e0661414038fc2"
TARGET_ORDER = np.arange(40).reshape(5, 8).T.ravel()  # MATLAB tsinghua 脚本第 11–13 行
FREQUENCIES = 8.0 + 0.2 * np.arange(40)
PHASES = (np.arange(40) % 4) * (np.pi / 2)
DIFFERENCES = (
    "用 SciPy 实现第 5 阶 50 Hz 梳状陷波（Q = 35）和五子带 Chebyshev I。"
    "前后向滤波使用奇反射，各端长度为滤波器阶数的 3 倍。与 MATLAB 未做逐数对跑。",
    "CCA 用中心化 QR 和 SVD，OMSCCA 用 SciPy 对称广义特征分解。"
    "保留 MATLAB 的 B 范数归一、最大根选择与 u1(1) == 1 分支。",
    "各重复按任务给定的种子 0–9 从原固定顺序置换全部试次。MATLAB 用未显式设种的 randperm，"
    "并在上一次已置换的流上重复置换，因此具体序列不同。",
    "Benchmark 采用 MATLAB 的频率排序。BETA 沿用作者脚本的频率顺序和固定参考相位，"
    "本地元数据相位抽查与固定相位整体相差 −π/2。MATLAB 遇到此差异会打印提示并继续。",
    "A1 用各窗长的被试及顺序平均 ITR 的最大值。原文第 IV-A 节在图 9 附近给出的四个锚点，"
    "对应跨被试、窗长及随机顺序的平均。图 3 单独比较各窗长并报告峰值。按任务原样判读 A1，"
    "另列跨窗长平均帮助定位口径差异。",
)


def _matlab_filtfilt(b, a, x):
    return signal.filtfilt(b, a, x, axis=-1, padlen=3 * (max(len(a), len(b)) - 1))


def load_filtered_trials(dataset, subject, delay):
    start = int(data.ONSET * data.FS)
    region = slice(start, start + delay + 2 * data.FS)
    n_blocks = BLOCKS[dataset]
    freqs = FREQUENCIES
    if dataset == "Benchmark":
        raw = loadmat(data.RAW / "benchmark/mat" / f"S{subject}.mat")["data"]
        f, p = data.stimulus_table()
        np.testing.assert_allclose(f[TARGET_ORDER], freqs)
        np.testing.assert_allclose(p[TARGET_ORDER], PHASES)
        phases = p[TARGET_ORDER]
        raw = raw[data.CH, region][:, :, TARGET_ORDER, :].transpose(3, 2, 0, 1)
    else:
        raw, info = beta.read(subject)
        freqs = np.roll(freqs, -3)
        phases = info.phases
        np.testing.assert_allclose(info.freqs, freqs)
        assert [c.upper() for c in np.asarray(info.chan)[data.CH, 3]] == beta.CH_NAMES
        raw = raw[data.CH, region].transpose(2, 3, 0, 1)
    raw = raw.reshape(n_blocks * 40, len(data.CH), 2 * data.FS + delay)
    b, a = signal.iircomb(50, 35, ftype="notch", fs=data.FS)
    notched = _matlab_filtfilt(b, a, raw)
    bands = []
    for k in range(1, 6):
        order, edges = signal.cheb1ord((8 * k, 90), (8 * k - 2, 100), 3, 40, fs=data.FS)
        b, a = signal.cheby1(order, 0.5, edges, btype="bandpass", fs=data.FS)
        bands.append(_matlab_filtfilt(b, a, notched)[..., delay:])
    return np.stack(bands, axis=1), freqs, phases


def load_anchor(dataset, subject):
    trials, freqs, _ = load_filtered_trials(dataset, subject, DELAY_SAMPLES[dataset])
    return trials, freqs


def prediction_path(dataset, subject):
    return PREDICTIONS / dataset / f"S{subject}.npz"


def run_subject(job):
    dataset, subject = job
    path = prediction_path(dataset, subject)
    if path.is_file():
        return dataset, subject, None
    started = perf_counter()
    x, freqs = load_anchor(dataset, subject)
    orders = np.stack([np.random.default_rng(seed).permutation(len(x)) for seed in SEEDS])
    labels = np.tile(np.arange(40), BLOCKS[dataset])[orders]
    preds = {method: np.empty((len(WINDOW_SAMPLES), *orders.shape), dtype=np.uint8) for method in METHODS}
    for i, size in enumerate(WINDOW_SAMPLES):
        trials = prepare_trials(x[..., :size], freqs, PHASES)
        cca = trials.cca.transpose(0, 2, 1) @ trials.weights
        preds["cca"][i] = cca[orders].argmax(axis=-1)
        for j, order in enumerate(orders):
            scores = score_stream(trials, order)
            assert np.isfinite(scores).all(), (dataset, subject, size, SEEDS[j])
            preds["oacca"][i, j] = scores.argmax(axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    elapsed = perf_counter() - started
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as dest:
        np.savez(dest, subjects=np.full(len(x), subject), order=orders, y=labels, seeds=SEEDS,
                 window_samples=WINDOW_SAMPLES, elapsed_seconds=elapsed, **preds)
    tmp.replace(path)
    return dataset, subject, elapsed


def itr(acc, size):
    bits = np.log2(40) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / 39)) / np.log(2)
    return np.where(acc < 1 / 40, 0, 60 * bits / (size / data.FS + 0.5))


def summarize(jobs):
    rows = []
    for dataset, subject in jobs:
        path = prediction_path(dataset, subject)
        with np.load(path) as file:
            n_trials = BLOCKS[dataset] * 40
            expected_order = np.stack([np.random.default_rng(seed).permutation(n_trials) for seed in SEEDS])
            np.testing.assert_array_equal(file["window_samples"], WINDOW_SAMPLES)
            np.testing.assert_array_equal(file["seeds"], SEEDS)
            np.testing.assert_array_equal(file["subjects"], np.full(n_trials, subject))
            np.testing.assert_array_equal(file["order"], expected_order)
            np.testing.assert_array_equal(file["y"], expected_order % 40)
            for method in METHODS:
                preds = file[method]
                assert preds.shape == (len(WINDOW_SAMPLES), len(SEEDS), n_trials) and np.all(preds < 40), path
                for size, prediction in zip(WINDOW_SAMPLES, preds):
                    acc = (prediction == file["y"]).mean(axis=-1)
                    rows.append(dict(dataset=dataset, subject=subject, method=method, window_s=size / data.FS,
                                     acc=acc.mean(), itr=itr(acc, size).mean()))
    grouped = []
    for dataset in DATASETS:
        for method in METHODS:
            for size in WINDOW_SAMPLES:
                window = size / data.FS
                selected = [r for r in rows if (r["dataset"], r["method"], r["window_s"]) == (dataset, method, window)]
                assert len(selected) == SUBJECTS[dataset]
                acc, bits = ([r[key] for r in selected] for key in ("acc", "itr"))
                grouped.append(dict(dataset=dataset, method=method, window_s=window, n=len(selected),
                                    acc_mean=np.mean(acc), acc_sd=np.std(acc, ddof=1),
                                    itr_mean=np.mean(bits), itr_sd=np.std(bits, ddof=1)))
    write_csv(RESULTS / "per_subject.csv", tuple(rows[0]), rows)
    write_csv(RESULTS / "summary.csv", tuple(grouped[0]), grouped)
    write_gate(grouped)


def write_gate(grouped):
    lines = ["# T05 阶段 A · OACCA 锚点复现", "",
             "Benchmark 35 人、BETA 70 人。全部 40 类，10 种全试次随机顺序，窗长 0.6–1.5 s。"
             "每人每顺序先计算 ITR，再依次平均。T 等于窗长加 0.5 s。", "",
             "| 数据集 | 方法 | 实测最高 ITR | 窗长（s） | 原文锚点 | ±10% 区间 | 判读 | 实测跨窗长平均 ITR |",
             "|---|---|---:|---:|---:|---:|---|---:|"]
    checks = {}
    for dataset in DATASETS:
        for method in METHODS:
            values = [r for r in grouped if (r["dataset"], r["method"]) == (dataset, method)]
            peak = max(values, key=lambda r: r["itr_mean"])
            ref = ANCHORS[dataset][method]
            low, high = 0.9 * ref, 1.1 * ref
            ok = low <= peak["itr_mean"] <= high
            checks[dataset, method] = ok
            avg = np.mean([r["itr_mean"] for r in values])
            lines.append(f"| {dataset} | {method.upper()} | {peak['itr_mean']:.2f} | {peak['window_s']:.1f} | "
                         f"{ref:.2f} | {low:.3f}–{high:.3f} | {'通过' if ok else '不通过'} | {avg:.2f} |")
    passed = all(checks.values())
    lines += ["", f"**A1 {'通过' if passed else '不通过'}。** ITR 单位为 bits/min。"]
    if not passed:
        lines.append("按预设判据，阶段 A 在此暂停，等待核对。")
    lines += ["", "逐窗长结果见 [summary.csv](summary.csv)，逐被试结果见 [per_subject.csv](per_subject.csv)。",
              "", "## 与原作者代码及论文的差异", "", *(f"- {item}" for item in DIFFERENCES)]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T05-A | A1 {'通过' if passed else '不通过'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_jobs = [(dataset, i) for dataset in DATASETS for i in range(1, SUBJECTS[dataset] + 1)]
    print(f"T05-A | {args.mode} | CPU | {args.workers} 进程", flush=True)
    if args.mode == "pilot":
        dataset, subject, seconds = run_subject(("Benchmark", 1))
        if seconds is None:
            with np.load(prediction_path(dataset, subject)) as f:
                seconds = float(f["elapsed_seconds"])
        (RESULTS / "pilot_timing.json").write_text(json.dumps(dict(dataset=dataset, subject=subject,
                                                                  elapsed_seconds=seconds), indent=2) + "\n")
        print(f"T05-A | {dataset} S{subject} | {seconds:.2f}s", flush=True)
        return

    cfg = dict(upstream_commit=COMMIT, device="cpu", workers=args.workers, reused=[["Benchmark", 1]],
               subjects=SUBJECTS, blocks=BLOCKS, seeds=SEEDS, window_samples=WINDOW_SAMPLES,
               delay_samples=DELAY_SAMPLES, gaze_shift_seconds=0.5, targets=40,
               anchors=ANCHORS, threshold_fraction=0.1, predictions=str(PREDICTIONS))
    (RESULTS / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with mp.get_context("fork").Pool(processes=args.workers) as pool:
        for dataset, subject, seconds in pool.imap_unordered(run_subject, all_jobs):
            status = "复用" if seconds is None else f"{seconds:.2f}s"
            print(f"T05-A | {dataset} S{subject} | {status}", flush=True)
    summarize(all_jobs)


if __name__ == "__main__":
    main()
