"""用源被试与见过的频率拟合共享线性模板。"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .models import stimulus_harmonics


KERNEL = 90
N_HARM = 5


def _design(freqs, phases, n):
    u = stimulus_harmonics(freqs, phases, n, KERNEL, N_HARM).numpy().astype(np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(u, KERNEL, axis=-1)
    return windows.transpose(0, 2, 1, 3).reshape(len(freqs) * n, -1)


def fit_cir(x, y, train, seen, freqs, phases, blocks=6):
    keep = np.flatnonzero(np.isin(y, seen))
    assert np.array_equal(y[keep], np.tile(seen, blocks))
    means = x[np.ix_(train, keep)].reshape(len(train), blocks, len(seen), *x.shape[2:]).mean(1, dtype=np.float64)
    k, c, n = means.shape[2:]
    design = _design(freqs[seen], phases[seen], n)
    gram = design.T @ design
    ridge = cho_factor(gram + 1e-3 * gram.diagonal().mean() * np.eye(len(gram)))
    # 每个源被试共用相同的刺激设计，先按源被试平均充分统计量。
    mean_eeg = means.mean(0).transpose(0, 3, 1, 2).reshape(-1, k * c)
    cross = (design.T @ mean_eeg).reshape(-1, k, c).transpose(1, 2, 0)
    cov = np.einsum("sfkct,sfkdt->kcd", means, means) / len(train)
    eps = 1e-6 * cov.diagonal(axis1=-2, axis2=-1).mean(-1)
    cov += eps[:, None, None] * np.eye(c)
    w = np.zeros((k, c))
    w[:, 7] = 1  # Oz 在 Benchmark 的 9 导联顺序中是第 8 个，见 data.CH。
    for _ in range(30):
        r = cho_solve(ridge, np.einsum("kcl,kc->lk", cross, w)).T
        w = np.linalg.solve(cov, np.einsum("kcl,kl->kc", cross, r)[..., None])[..., 0]
        w /= np.linalg.norm(w, axis=-1, keepdims=True)
    return w, r


def cir_scores(x, w, r, freqs, phases, return_bands=False):
    n = x.shape[-1]
    templates = (_design(freqs, phases, n) @ r.T).reshape(len(freqs), n, len(w)).transpose(0, 2, 1)
    eeg = np.einsum("nkct,kc->nkt", x, w)
    for a in (eeg, templates):
        a -= a.mean(-1, keepdims=True)
        a /= np.linalg.norm(a, axis=-1, keepdims=True) + 1e-6
    weights = np.arange(1, len(w) + 1) ** -1.25 + 0.25
    total = np.einsum("nkt,fkt,k->nf", eeg, templates, weights)
    if return_bands:
        return total, np.einsum("nkt,fkt,k->nkf", eeg, templates, weights)
    return total
