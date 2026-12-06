"""UCSD 12 类 JFPM 数据集（Nakanishi 等 2015，PLoS One），10 名被试 × 15 block。

原始数据在 ~/datasets_cache/SSVEP_raw/12JFPM_SSVEP（github.com/mnakanishi/12JFPM_SSVEP，commit 2d4e281），只读。
从 256 Hz 重采样到 250 Hz，使项目里所有按 250 Hz 写的代码可以原样使用。重采样滤波器是双向的，
所以每个窗长只对决策时刻之前的原始采样做重采样。
"""

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

from . import data
from .data import CACHE, FS, filterbank

RAW = Path.home() / "datasets_cache/SSVEP_raw/12JFPM_SSVEP/data"
UCSD_CACHE = CACHE.parent / "ucsd12_prefix_norm5"
N_SUBJECTS = 10
N_BLOCKS = 15
RAW_FS = 256
ONSET = 38 / RAW_FS          # README：刺激在第 39 个采样点开始（1 起算），即 0.148 s
LATENCY = 0.135              # 原文的截取延迟
NOTCH = signal.iirnotch(60, 35, fs=FS)  # 美国采集，工频 60 Hz
# README 给出的数据中类别顺序（Hz）；本项目的类别编号按频率升序 0…11。
RAW_ORDER = np.array([9.25, 11.25, 13.25, 9.75, 11.75, 13.75, 10.25, 12.25, 14.25, 10.75, 12.75, 14.75])


def stimulus_table():
    """频率升序；相位从 0 起每档加 0.5π（原文：phases started from 0 with an interval of 0.5π）。"""
    k = np.arange(12)
    return 9.25 + 0.5 * k, np.mod(0.5 * np.pi * k, 2 * np.pi)


def class_index():
    freqs, _ = stimulus_table()
    idx = np.array([np.flatnonzero(np.isclose(freqs, f))[0] for f in RAW_ORDER])
    assert np.array_equal(np.sort(idx), np.arange(12))
    return idx


def subject_trials(i):
    """返回 256 Hz 的原始 x (180, 8, 1114)，试次 = block*12 + 类别（频率升序编号），以及 y。"""
    eeg = loadmat(RAW / f"s{i}.mat")["eeg"]                     # (12, 8, 1114, 15)
    assert eeg.shape == (12, 8, 1114, N_BLOCKS)
    x = eeg.astype(np.float64)[np.argsort(class_index())]       # 按频率升序重排类别
    x = x.transpose(3, 0, 1, 2).reshape(N_BLOCKS * 12, 8, -1)
    return x, np.tile(np.arange(12), N_BLOCKS)


def preprocess_broadband(x, tw, latency=LATENCY):
    """x: (..., C, 1114) 256 Hz。边界的对称延拓与 data.preprocess_broadband 的窗内滤波一致。"""
    n = int(np.ceil((ONSET + latency + tw) * RAW_FS))           # 时刻早于决策时刻的采样数
    x = signal.resample_poly(x[..., :n], FS, RAW_FS, axis=-1, padtype="symmetric")
    return data.preprocess_broadband(x, tw, latency, onset=ONSET, notch=NOTCH)


def preprocess(x, tw, latency=LATENCY):
    return filterbank(preprocess_broadband(x, tw, latency))


def cache_path(tw):
    return UCSD_CACHE / f"ucsd_tw{tw}_norm5.npz"


def load(tw):
    """返回 x (10, 180, K, C, T)、y (180,)、freqs、phases。缓存只在第一次调用时生成。"""
    path = cache_path(tw)
    if not path.exists():
        UCSD_CACHE.mkdir(parents=True, exist_ok=True)
        x = np.stack([preprocess(subject_trials(i)[0], tw) for i in range(1, N_SUBJECTS + 1)])
        freqs, phases = stimulus_table()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, x=x, y=np.tile(np.arange(12), N_BLOCKS), freqs=freqs, phases=phases)
        tmp.replace(path)
    with np.load(path) as d:
        return d["x"], d["y"], d["freqs"], d["phases"]
