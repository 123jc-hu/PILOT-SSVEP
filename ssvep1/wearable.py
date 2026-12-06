"""Wearable SSVEP 数据集（Zhu 等 2021，Sensors），102 名被试 × 湿/干电极 × 10 block × 12 目标。

原始数据在 ~/datasets_cache/SSVEP_raw/wearable（FigShare 10.6084/m9.figshare.13560281），只读。
data 维度为 [通道 8, 时间 710, 电极 2（1 湿 2 干）, block 10, 目标 12]，250 Hz，刺激从 0.5 s 开始，未做任何处理（Readme.pdf）。
目标顺序与频率、相位见 stimulation_information.pdf，与 UCSD 的原始顺序完全相同，因此沿用 ucsd 的映射。
"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .data import CACHE, preprocess
from .ucsd import class_index, stimulus_table

RAW = Path.home() / "datasets_cache/SSVEP_raw/wearable"
WEAR_CACHE = CACHE.parent / "wearable_norm5"
N_SUBJECTS = 102
N_BLOCKS = 10
# Readme 写"1: wet, 2: dry"，但 2026-12-02 核对发现顺序相反：索引 0 的阻抗中位数 146.5 kΩ（索引 1 为 15.5 kΩ），
# 原始信号标准差约为 2 倍、50 Hz 功率约为 8 倍，FBCCA 准确率更低。原文结论是湿电极更好，因此索引 0 为干电极。
ELECTRODES = {"dry": 0, "wet": 1}
LATENCY = 0.14  # Readme.pdf 写明 0.14 s 视觉延迟


def subject_trials(i, electrode):
    """返回 x (120, 8, 710)，试次 = block*12 + 类别（频率升序编号），以及 y。"""
    d = loadmat(RAW / f"S{i:03d}.mat")["data"]
    assert d.shape == (8, 710, 2, N_BLOCKS, 12)
    x = d[:, :, ELECTRODES[electrode]]                          # (8, 710, 10, 12)
    x = x[..., np.argsort(class_index())]                       # 目标按频率升序重排
    x = x.transpose(2, 3, 0, 1).reshape(N_BLOCKS * 12, 8, -1)
    return x, np.tile(np.arange(12), N_BLOCKS)


def cache_path(tw, electrode):
    return WEAR_CACHE / f"wearable_{electrode}_tw{tw}_norm5.npz"


def load(tw, electrode):
    """返回 x (102, 120, K, C, T)、y (120,)、freqs、phases。预处理与 Benchmark 相同（50 Hz 陷波、0.14 s 延迟）。"""
    path = cache_path(tw, electrode)
    if not path.exists():
        WEAR_CACHE.mkdir(parents=True, exist_ok=True)
        x = np.stack([preprocess(subject_trials(i, electrode)[0], tw, LATENCY) for i in range(1, N_SUBJECTS + 1)])
        freqs, phases = stimulus_table()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, x=x, y=np.tile(np.arange(12), N_BLOCKS), freqs=freqs, phases=phases)
        tmp.replace(path)
    with np.load(path) as d:
        return d["x"], d["y"], d["freqs"], d["phases"]
