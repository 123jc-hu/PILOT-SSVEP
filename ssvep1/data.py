"""Benchmark 数据读取、预处理、被试划分与目标划分。

预处理流程：截窗后逐试次、逐通道去均值，两端各对称填充一个窗长，依次做
50 Hz 陷波（Q=35）、7–90 Hz Butterworth（原型 3 阶），最后分解为 5 个 Chebyshev I
子带，全部用 filtfilt 零相位滤波。
"""

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RAW = Path.home() / "datasets_cache/SSVEP_raw"   # benchmark/、beta/ 的目录结构见 README
SPLIT_CSV = ROOT / "splits/10fold_subjects.csv"
CACHE = Path.home() / "datasets_cache/SSVEP_derived/benchmark_norm5"  # 派生数组不放进项目目录

FS = 250
ONSET = 0.5      # epoch 内刺激开始时刻 (s)
LATENCY = 0.14   # 视觉通路潜伏期 (s)，窗口起点 = ONSET + LATENCY
CH = [47, 53, 54, 55, 56, 57, 60, 61, 62]  # Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2

NOTCH = signal.iirnotch(50, 35, fs=FS)
BUTTERWORTH = signal.butter(3, (7, 90), btype="bandpass", fs=FS)
# 后两个子带按前三个的规律外推。
SUBBANDS = [(6, 4), (14, 10), (22, 16), (30, 24), (38, 32)]


def _bank():
    out = []
    for pass_low, stop_low in SUBBANDS:
        order, edges = signal.cheb1ord((pass_low, 90), (stop_low, 100), 3, 40, fs=FS)
        out.append(signal.cheby1(order, 0.5, edges, btype="bandpass", fs=FS))
    return out


BANK = _bank()


def _filtfilt(ba, x):
    b, a = ba
    return signal.filtfilt(b, a, x, axis=-1, padlen=3 * (len(b) - 1))


def preprocess_broadband(x, tw, latency=LATENCY, onset=ONSET, notch=NOTCH):
    """用同一截窗和去噪流程，取滤波器组前的宽带信号。onset、notch 只为 UCSD（刺激起点 0.148 s、60 Hz 工频）改动。"""
    start = round((onset + latency) * FS)
    n = round(tw * FS)
    x = x[..., start:start + n]
    x = x - x.mean(-1, keepdims=True)
    x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(n, n)], mode="symmetric")
    x = _filtfilt(notch, x)
    return _filtfilt(BUTTERWORTH, x)[..., n:-n]


def filterbank(x):
    return np.stack([_filtfilt(ba, x) for ba in BANK], axis=-3).astype(np.float32)


def preprocess(x, tw, latency=LATENCY, onset=ONSET, notch=NOTCH):
    """x: (..., C, L) 原始 250 Hz epoch。返回 (..., K, C, T) float32。"""
    return filterbank(preprocess_broadband(x, tw, latency, onset, notch))


def stimulus_table():
    m = loadmat(RAW / "benchmark/_metadata/Freq_Phase.mat")
    return m["freqs"].ravel().astype(np.float64), m["phases"].ravel().astype(np.float64)


def cache_path(tw, latency=LATENCY):
    suffix = "" if latency == LATENCY else f"_latency{round(latency * 1000):03d}ms"
    return CACHE / f"benchmark_tw{tw}_norm5{suffix}.npz"


def prepare(tws, latency=LATENCY, *, latencies=None):
    """每个被试只读一次原始数据，生成所需窗长与偏移的缓存。"""
    shifts = (latency,) if latencies is None else latencies
    todo = [(tw, start) for tw in tws for start in shifts if not cache_path(tw, start).exists()]
    if not todo:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {key: [] for key in todo}
    for i in range(1, 36):
        x = loadmat(RAW / f"benchmark/mat/S{i}.mat")["data"]          # (64, 1500, 40, 6)
        x = x.transpose(3, 2, 0, 1).reshape(240, 64, -1)[:, CH]       # 试次 = block*40 + 类别
        for tw, start in todo:
            out[tw, start].append(preprocess(x, tw, start))
        if latencies is None and latency == LATENCY:
            print(f"preprocessed S{i}", flush=True)
    freqs, phases = stimulus_table()
    for tw, start in todo:
        path = cache_path(tw, start)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez(file, x=np.stack(out.pop((tw, start))), y=np.tile(np.arange(40), 6), freqs=freqs, phases=phases)
        tmp.replace(path)


def load(tw, latency=LATENCY):
    """返回 x (35, 240, K, C, T)、y (240,)、freqs (40,)、phases (40,)。"""
    prepare([tw], latency)
    with np.load(cache_path(tw, latency)) as d:
        return d["x"], d["y"], d["freqs"], d["phases"]


def folds(dataset="Benchmark"):
    """Benchmark、BETA 的 10 折被试划分（splits/10fold_subjects.csv）。返回 [(fold, train_idx, test_idx)]，索引从 0 开始。"""
    out = []
    for line in SPLIT_CSV.read_text(encoding="utf-8-sig").splitlines()[1:]:
        ds, fold, _, _, train, test = line.split(",")
        if ds != dataset:
            continue
        idx = lambda s: [int(t[1:]) - 1 for t in s.split()]
        out.append((int(fold), idx(train), idx(test)))
    return out


def target_split(freqs, kind):
    # GZSL-SSVEP 图 7(b)(i)，已与 Freq_Phase.mat 核对。
    grid = np.arange(16, 24)
    return {
        "grid8": grid,
        "grid32": np.setdiff1d(np.arange(40), grid),
        "extrap": np.sort(np.argsort(freqs)[-10:]),
    }[kind]
