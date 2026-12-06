"""T12 阶段 A：在原文协议下复现在线 msCCA、在线 msTRCA、在线 TDCA（Wang 等，JBHI 2026），检查锚点 A3。

协议取自作者代码（external/Online-Adaptation-Framework，commit b87ac31）：
- Benchmark：9 通道，刺激后 0.5 s 起取 5 s，50 Hz 梳状陷波 + 5 子带 Chebyshev I（filter_benchmark.m），延迟 0.14 s；
- 每次重复把全部试次整体随机打乱（不分 block），所有被试和窗长共用同一顺序；窗长 0.5–1.5 s；
- 子带权重 k^-1.25 + 0.25；"常规 CCA" = 子带 r 的线性加权（作者脚本 r_1）。
UCSD 不在作者代码里，按原文表 II：256 Hz、8 通道、延迟 0.135 s、间隔 1 s；陷波与滤波器组按本项目口径（见 gate.md）。
"""

import argparse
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
from ssvep1 import data, ucsd
from ssvep1.online_ls import run_stream

RESULTS = ROOT / "results/t12/A"
PREDICTIONS = data.CACHE.parent / "results/t12/A"
WINDOWS = tuple(np.round(np.arange(0.5, 1.51, 0.1), 1))
RUNS = tuple(range(8))  # 原文 20 次；为控制在预先批准的 3 小时内取 8 次
METHODS = ("omscca", "omstrca", "otdca")
FB = np.arange(1, 6) ** -1.25 + 0.25
SUBJECTS = {"Benchmark": 35, "UCSD": 10}
FS = {"Benchmark": 250, "UCSD": 256}
LATENCY = {"Benchmark": 0.14, "UCSD": 0.135}
BREAK = {"Benchmark": 0.5, "UCSD": 1.0}
ANCHORS = {"Benchmark": {"cca": (117.993, 1.3), "otdca": (174.754, 0.8), "omscca": (156.410, 1.1), "omstrca": (168.550, 1.0)},
           "UCSD": {"cca": (84.647, 1.4), "otdca": (117.194, 1.1), "omscca": (101.815, 1.2), "omstrca": (116.040, 1.1)}}


def _mf(b, a, x):
    return signal.filtfilt(b, a, x, axis=-1, padlen=3 * (max(len(a), len(b)) - 1))


def _bank(x, fs):
    bands = []
    for k in range(1, 6):
        order, edges = signal.cheb1ord((8 * k, 90), (8 * k - 2, 100), 3, 40, fs=fs)
        b, a = signal.cheby1(order, 0.5, edges, btype="bandpass", fs=fs)
        bands.append(_mf(b, a, x))
    return np.stack(bands, -3)


def load(dataset, subject):
    """返回 x (试次, 子带, C, L_全长)（延迟起点之后）、y、freqs、phases。试次 = block*类别数 + 类别。"""
    fs = FS[dataset]
    if dataset == "Benchmark":
        raw = loadmat(data.RAW / "benchmark/mat" / f"S{subject}.mat")["data"][data.CH, 125:125 + 5 * fs]
        raw = raw.transpose(3, 2, 0, 1).reshape(240, len(data.CH), -1)
        b, a = signal.iircomb(50, 35, ftype="notch", fs=fs)
        freqs, phases = data.stimulus_table()
        n_class = 40
    else:
        eeg = loadmat(ucsd.RAW / f"s{subject}.mat")["eeg"][np.argsort(ucsd.class_index())]  # (12, 8, 1114, 15)
        onset = round(ucsd.ONSET * fs)
        raw = eeg[..., onset:onset + 4 * fs, :].transpose(3, 0, 1, 2).reshape(180, 8, -1).astype(np.float64)
        b, a = signal.iirnotch(60, 35, fs=fs)
        freqs, phases = ucsd.stimulus_table()
        n_class = 12
    x = _bank(_mf(b, a, raw), fs)
    delay = int(np.floor(LATENCY[dataset] * fs + 0.5))
    return x[..., delay:], np.tile(np.arange(n_class), len(raw) // n_class), freqs, phases


def prediction_path(dataset, subject, run):
    return PREDICTIONS / dataset / f"S{subject}_run{run}.npz"


def run_job(job):
    dataset, subject, run = job
    path = prediction_path(dataset, subject, run)
    if path.exists():
        return
    started = perf_counter()
    x, y, freqs, phases = load(dataset, subject)
    order = np.random.default_rng(run).permutation(len(y))
    out = {m: np.empty((len(WINDOWS), len(y)), np.int16) for m in ("cca",) + METHODS}
    for i, w in enumerate(WINDOWS):
        n = int(np.floor(w * FS[dataset] + 0.5))
        xw = x[order][..., :n].transpose(0, 1, 3, 2)
        for j, m in enumerate(METHODS):
            rng = np.random.default_rng([SUBJECTS[dataset], subject, run, i, j])
            scores, cca, _ = run_stream(m, xw, y[order], freqs, phases, FS[dataset], FB, rng)
            out[m][i] = scores.argmax(1)
            out["cca"][i] = cca.argmax(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".partial.npz"), order=order, y=y[order], windows=WINDOWS, **out)
    path.with_suffix(".partial.npz").replace(path)
    print(f"T12-A {dataset} S{subject} run{run} | {perf_counter() - started:.1f}s", flush=True)


def itr(acc, n_class, seconds):
    bits = np.log2(n_class) + (xlogy(acc, acc) + xlogy(1 - acc, (1 - acc) / (n_class - 1))) / np.log(2)
    return np.where(acc < 1 / n_class, 0, 60 * bits / seconds)


def summarize():
    rows, lines = [], ["# T12 阶段 A：原文协议下的锚点（A3）", ""]
    for dataset, n_sub in SUBJECTS.items():
        n_class = 40 if dataset == "Benchmark" else 12
        acc = {}
        for m in ("cca",) + METHODS:
            per = np.zeros((n_sub, len(RUNS), len(WINDOWS)))
            for s in range(1, n_sub + 1):
                for r in RUNS:
                    with np.load(prediction_path(dataset, s, r)) as d:
                        per[s - 1, r] = (d[m] == d["y"]).mean(1)
            acc[m] = per
            for wi, w in enumerate(WINDOWS):
                it = itr(per[..., wi], n_class, w + BREAK[dataset])
                rows.append(dict(dataset=dataset, method=m, window=w, acc=per[..., wi].mean(),
                                 itr_mean_of_runs=it.mean(), itr_of_mean_acc=itr(per[..., wi].mean(1), n_class, w + BREAK[dataset]).mean()))
        lines += [f"## {dataset}", "", "| 方法 | 原文最高 ITR（窗长） | 复现最高 ITR（窗长） | 偏差 | 准确率 | 判读 |", "|---|---|---|---|---|---|"]
        for m in ("cca",) + METHODS:
            sub = [r for r in rows if r["dataset"] == dataset and r["method"] == m]
            best = max(sub, key=lambda r: r["itr_mean_of_runs"])
            ref, ref_w = ANCHORS[dataset][m]
            dev = best["itr_mean_of_runs"] / ref - 1
            gate = ("通过" if abs(dev) <= 0.10 else "不通过") if m in ("cca", "otdca") else "描述"
            lines.append(f"| {m} | {ref:.3f}（{ref_w} s） | {best['itr_mean_of_runs']:.3f}（{best['window']} s） | {dev:+.1%} | {best['acc']:.3f} | {gate} |")
        lines.append("")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "summary.csv", list(rows[0]), rows)
    (RESULTS / "gate.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full", "summarize"))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    if args.mode == "pilot":
        started = perf_counter()
        run_job(("UCSD", 1, 0))
        print(f"T12-A pilot UCSD S1 run0 | {perf_counter() - started:.1f}s", flush=True)
        return
    if args.mode == "full":
        jobs = [(d, s, r) for d in SUBJECTS for r in RUNS for s in range(1, SUBJECTS[d] + 1)]
        print(f"T12-A | CPU | 开始 {len(jobs)} 个任务", flush=True)
        with mp.get_context("fork").Pool(args.workers) as pool:
            for _ in pool.imap_unordered(run_job, jobs, chunksize=1):
                pass
    summarize()


if __name__ == "__main__":
    main()
