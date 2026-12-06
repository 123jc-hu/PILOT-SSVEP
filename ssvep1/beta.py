"""BETA 读取：按被试在内存中预处理多个平移，不写缓存（/home 剩余空间不足）。

类别按频率映射到 Benchmark 的类别编号，之后的所有代码都用 Benchmark 编号。
"""

import numpy as np
from scipy.io import loadmat

from .data import CH, RAW, preprocess, stimulus_table

N_SUBJECTS = 70
N_BLOCKS = 4
CH_NAMES = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]  # BETA suppl_info.chan 中 CH 对应的名称，2026-12-02 核对


def read(i):
    s = loadmat(RAW / f"beta/mat/S{i}.mat", squeeze_me=True, struct_as_record=False)["data"]
    return s.EEG, s.suppl_info


def class_map(info):
    """返回 BETA 条件 → Benchmark 类别编号；频率和相位都必须一致。"""
    freqs, phases = stimulus_table()
    idx = np.array([np.flatnonzero(np.isclose(freqs, f))[0] for f in info.freqs])
    assert np.array_equal(np.sort(idx), np.arange(40))
    assert np.allclose(np.mod(phases[idx] - info.phases, 2 * np.pi), 0)
    return idx


def load_all(tw, latency=0.14):
    """返回 x (70, 160, K, C, T)，已重排为 试次 = block*40 + Benchmark 类别；y = tile(arange(40), 4)。"""
    out = []
    for i in range(1, N_SUBJECTS + 1):
        shifted, y = load_subject(i, tw, [latency])
        sorted_x = np.empty_like(shifted[latency])
        sorted_x[np.arange(N_BLOCKS).repeat(40) * 40 + y] = shifted[latency]
        out.append(sorted_x)
    return np.stack(out), np.tile(np.arange(40), N_BLOCKS)


def subject_trials(i):
    eeg, info = read(i)
    assert list(np.asarray(info.chan)[CH, 3]) == CH_NAMES
    y = np.tile(class_map(info), N_BLOCKS)
    x = eeg.transpose(2, 3, 0, 1).reshape(N_BLOCKS * 40, 64, -1)[:, CH]
    return x, y


def load_subject(i, tw, latencies):
    """返回 {latency: x (160, K, C, T)}，以及 y (160,)：试次 = block*40 + 条件，y 为 Benchmark 编号。"""
    x, y = subject_trials(i)
    return {lat: preprocess(x, tw, lat) for lat in latencies}, y
