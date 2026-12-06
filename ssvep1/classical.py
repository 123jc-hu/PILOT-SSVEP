"""T05 的宽带 CCA、MSI、MEC 和 tt-CCA 朴素扩展。"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import xlogy

from .data import FS
from .fbcca import _orth, sincos_ref

CCA_HARMONICS = 6  # Lin 等 §II-C 的参考设计
MSI_HARMONICS = 2  # Zhang 等 §III
MEC_HARMONICS = 2  # Friman 等 §V
MEC_AR_ORDER = 15  # Friman 等 §III-D 提及的 AR 阶数
TTCCA_HARMONICS = 2  # Yuan 等 §3.3


def _center(x):
    return x - x.mean(axis=-2, keepdims=True)


def _cca_inputs(x, freqs, n_harm):
    eeg = _center(x.astype(np.float64).swapaxes(-1, -2))
    qx, rx = np.linalg.qr(eeg)
    qy = _orth(sincos_ref(freqs, eeg.shape[-2], n_harm).swapaxes(-1, -2))
    cross = np.einsum("ntc,fth->nfch", qx, qy, optimize=True)
    return eeg, rx, qy, cross


def cca_scores(x, freqs, n_harm=CCA_HARMONICS):
    _, _, _, cross = _cca_inputs(x, freqs, n_harm)
    return np.linalg.svd(cross, compute_uv=False)[..., 0]


def msi_scores(x, freqs):
    _, _, _, cross = _cca_inputs(x, freqs, MSI_HARMONICS)
    canonical = np.linalg.svd(cross, compute_uv=False).clip(0, 1)
    p, q = cross.shape[-2:]
    # Zhang 等式 6 的谱为 1±rho，另有 |p−q| 个 1。
    a, b = (1 + canonical) / (p + q), (1 - canonical) / (p + q)
    entropy_term = (xlogy(a, a) + xlogy(b, b)).sum(axis=-1) - abs(p - q) * np.log(p + q) / (p + q)
    return 1 + entropy_term / np.log(p + q)


def _ar_power(residual, frequency):
    n = residual.shape[-1]
    fft_size = next_fast_len(2 * n - 1)
    spectrum = rfft(residual, n=fft_size)
    lags = irfft(abs(spectrum) ** 2, n=fft_size)[..., :MEC_AR_ORDER + 1] / n
    error = lags[..., 0].copy()
    coefs = np.empty((*error.shape, MEC_AR_ORDER))
    for i in range(MEC_AR_ORDER):
        prior = coefs[..., :i]
        reflection = -(lags[..., i + 1] + (prior * lags[..., i:0:-1]).sum(axis=-1)) / error
        prior += reflection[..., None] * prior[..., ::-1]
        coefs[..., i] = reflection
        error *= 1 - reflection ** 2
    harmonics = np.arange(1, MEC_HARMONICS + 1) * frequency
    angles = -2j * np.pi / FS * np.outer(np.arange(1, MEC_AR_ORDER + 1), harmonics)
    return (np.pi * n / 4) * error[..., None] / abs(1 + coefs @ np.exp(angles)) ** 2


def mec_scores(x, freqs):
    eeg = _center(x.astype(np.float64).swapaxes(-1, -2))
    eeg /= eeg.std(axis=-2, keepdims=True)
    refs = sincos_ref(freqs, eeg.shape[-2], MEC_HARMONICS)
    scores = np.empty((len(x), len(freqs)))
    for k, ref in enumerate(refs):
        qy = np.linalg.qr(ref.T)[0]
        residual = eeg - qy @ (qy.T @ eeg)
        eigenvalues, eigenvectors = np.linalg.eigh(residual.swapaxes(-1, -2) @ residual)
        weights = eigenvectors / np.sqrt(eigenvalues[:, None])
        keep = eigenvalues.cumsum(axis=1) - eigenvalues <= 0.1 * eigenvalues.sum(axis=1, keepdims=True)
        # 式 11–17：最小能量分量及其经 AR 噪声校正的谐波能量。
        powers = (ref @ (eeg @ weights)).reshape(len(x), MEC_HARMONICS, 2, x.shape[1])
        harmonic_power = (powers ** 2).sum(axis=2).swapaxes(-1, -2)
        noise_power = _ar_power((residual @ weights).swapaxes(-1, -2), freqs[k])
        scores[:, k] = ((harmonic_power / noise_power).mean(axis=-1) * keep).sum(axis=1) / keep.sum(axis=1)
    return scores


def _projected_corr(eeg, templates, weights):
    x = np.einsum("ntc,nfc->nft", eeg, weights)
    y = np.einsum("ftc,nfc->nft", templates, weights)
    return (x * y).sum(axis=-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))


def ttcca_scores(x, freqs, seen, transferred):
    """B07 图 2 的三个相关项。迁移模板只给见过类。"""
    eeg, rx, qy, cross = _cca_inputs(x, freqs, TTCCA_HARMONICS)
    u, s, _ = np.linalg.svd(cross, full_matrices=False)
    scores = s[..., 0].copy()
    tests = np.linalg.solve(rx[:, None], u[:, seen, :, :1])[..., 0]
    templates = _center(transferred.swapaxes(-1, -2))
    qt, rt = np.linalg.qr(templates)
    v, _, _ = np.linalg.svd(qt.swapaxes(-1, -2) @ qy[seen], full_matrices=False)
    source = np.linalg.solve(rt, v[..., :1])[..., 0]
    scores[:, seen] += _projected_corr(eeg, templates, np.broadcast_to(source, tests.shape))
    scores[:, seen] += _projected_corr(eeg, templates, tests)
    return scores
