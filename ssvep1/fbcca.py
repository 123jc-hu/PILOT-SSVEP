"""FBCCA（Chen et al., 2015）：免训练，可以直接用于任意刺激频率。"""

import numpy as np

from .data import FS


def sincos_ref(freqs, n, n_harm=5):
    t = np.arange(n) / FS
    ref = []
    for f in freqs:
        comps = []
        for h in range(1, n_harm + 1):
            comps += [np.sin(2 * np.pi * h * f * t), np.cos(2 * np.pi * h * f * t)]
        ref.append(np.stack(comps))
    return np.stack(ref)  # (N, 2H, T)


def _orth(a):
    """a: (..., T, P)，去均值后返回列空间的正交基。"""
    a = a - a.mean(-2, keepdims=True)
    q, _ = np.linalg.qr(a)
    return q


def fbcca_scores(x, freqs, n_harm=5, a=1.25, b=0.25):
    """x: (N, K, C, T)。返回 (N, 候选数) 的得分。最大典型相关 = Qx^T Qy 的最大奇异值。"""
    n_trial, k_bands, _, n = x.shape
    qy = _orth(sincos_ref(freqs, n, n_harm).transpose(0, 2, 1))         # (F, T, 2H)
    qx = _orth(x.transpose(0, 1, 3, 2))                                 # (N, K, T, C)
    w = np.arange(1, k_bands + 1, dtype=np.float64) ** (-a) + b
    scores = np.zeros((n_trial, len(freqs)))
    for k in range(k_bands):
        m = np.einsum("ntc,fth->nfch", qx[:, k], qy)                     # (N, F, C, 2H)
        rho = np.linalg.svd(m, compute_uv=False)[..., 0]
        scores += w[k] * rho ** 2
    return scores
