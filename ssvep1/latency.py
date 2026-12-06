"""Benchmark 原文的相位斜率估计，仅用于事后诊断。"""

import numpy as np

from .data import FS


def estimate_latency(blocks, freqs, phases):
    spectrum = np.fft.rfft(blocks.mean(axis=-1), axis=-1)
    bins = np.rint(freqs * blocks.shape[1] / FS).astype(int)
    relative_phase = np.unwrap(np.angle(spectrum[np.arange(len(freqs)), bins]) - phases)
    slope, _ = np.polyfit(freqs, relative_phase, 1)
    return -slope / (2 * np.pi)
