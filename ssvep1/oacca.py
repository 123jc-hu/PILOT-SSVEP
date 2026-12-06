"""OACCA（Wong 等，TBME 2022），按原作者 MATLAB 提交 50892d9。"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

from .data import FS


class OACCATrials(NamedTuple):
    eeg: np.ndarray
    reference: np.ndarray
    centered_reference: np.ndarray
    reference_q: np.ndarray
    cca: np.ndarray
    psf_update: np.ndarray
    xx: np.ndarray
    weights: np.ndarray
    cca_rx: np.ndarray = None   # 仅 teacher 模式（T08）使用
    cca_u: np.ndarray = None


def phased_ref(freqs, phases, n, n_harm=5, *, sample_offset=0):
    """原作者的 (类别, 时间, 谐波) 参考，先余弦后正弦。"""
    t = (np.arange(n) + sample_offset) / FS
    h = np.arange(1, n_harm + 1)
    angle = (2 * np.pi * freqs[:, None, None] * t[None, :, None] + phases[:, None, None]) * h
    return np.concatenate((np.cos(angle), np.sin(angle)), axis=-1)


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _cca_trials(x, freqs, phases, sample_offset):
    x = x.astype(np.float64)
    x -= x.mean(axis=-1, keepdims=True)
    x /= x.std(axis=-1, ddof=1, keepdims=True)
    eeg = np.ascontiguousarray(x.transpose(0, 1, 3, 2))
    reference = phased_ref(freqs, phases, eeg.shape[-2], sample_offset=sample_offset)
    centered = reference - reference.mean(axis=1, keepdims=True)
    qy, _ = np.linalg.qr(centered)
    qx, rx = np.linalg.qr(eeg)
    cross = np.einsum("nktc,fth->nkfch", qx, qy, optimize=True)
    u, s, _ = np.linalg.svd(cross, full_matrices=False)
    return eeg, reference, centered, qy, rx, u[..., 0].copy(), s[..., 0].copy()


def prepare_trials(x, freqs, phases, a=1.25, b=0.25, *, sample_offset=0):
    """一次性计算每试次独立的 CCA，各呈现顺序共用。"""
    eeg, reference, centered, qy, rx, u, cca = _cca_trials(x, freqs, phases, sample_offset)
    weights = np.arange(1, eeg.shape[1] + 1) ** (-a) + b

    labels = (cca.transpose(0, 2, 1) @ weights).argmax(axis=1)
    first_u = u[np.arange(len(eeg)), :, labels]
    selected = _unit(np.linalg.solve(rx, first_u[..., None])[..., 0])
    psf_update = selected[..., :, None] * selected[..., None, :]
    xx = eeg.transpose(0, 1, 3, 2) @ eeg
    qy_by_time = np.ascontiguousarray(qy.transpose(1, 0, 2))
    return OACCATrials(eeg, reference, centered, qy_by_time, cca, psf_update, xx, weights, rx, u)


def _psf_filters(uu):
    return np.linalg.eigh(uu)[1][..., -1]


def _psf_scores(eeg, spatial, ref_q):
    series = _unit((eeg @ spatial[..., None])[..., 0])
    projected = series @ ref_q.reshape(ref_q.shape[0], -1)
    return np.linalg.norm(projected.reshape(len(eeg), *ref_q.shape[1:]), axis=-1)


def _omscca_filters(xx, xy):
    n_bands, n_ch, n_ref = xy.shape
    a = np.zeros((n_ch + n_ref, n_ch + n_ref))
    b = np.eye(n_ch + n_ref)
    wx = np.empty((n_bands, n_ch))
    wy = np.empty((n_bands, n_ref))
    for band in range(n_bands):
        a[:n_ch, n_ch:] = xy[band]
        a[n_ch:, :n_ch] = xy[band].T
        b[:n_ch, :n_ch] = xx[band]
        _, vec = eigh(a, b, check_finite=False, subset_by_index=(len(a) - 1, len(a) - 1))
        wx[band], wy[band] = vec[:n_ch, 0], vec[n_ch:, 0]
        if wx[band, 0] == 1:
            wx[band] = 0
            wx[band, -3:] = 1
    return wx, wy


def _omscca_scores(eeg, wx, wy, ref_centered):
    projected = ref_centered.reshape(-1, ref_centered.shape[-1]) @ wy.T
    projected = projected.reshape(*ref_centered.shape[:2], len(wy)).transpose(2, 0, 1)
    series = _unit((eeg @ wx[..., None])[..., 0])
    return np.einsum("kft,kt->kf", _unit(projected), series)


def score_stream(trials, order, components=("r1", "r2", "r3"), *, simplified=False, teacher=None, return_labels=False):
    """先打分再更新，三个分量对应 MATLAB 的 CCA、OMSCCA、PSF。

    teacher：按呈现顺序的伪标签（T08），替代 CCA 输出用于 PSF 的门控与类别、以及 OMSCCA 的标签；不传时为原作者版。
    return_labels：另返回每个试次 OMSCCA 实际使用的标签与 PSF 是否更新（T17），不改变得分。
    """
    _, n_bands, _, n_ch = trials.eeg.shape
    n_targets, _, n_ref = trials.reference.shape
    scores = np.empty((len(order), n_targets))
    weights = trials.weights
    uu = np.zeros((n_bands, n_ch, n_ch))
    xx = np.zeros_like(uu)
    xy = np.zeros((n_bands, n_ch, n_ref))
    psf_ready = False  # 有老师时，PSF 要等老师与最终预测第一次一致才初始化
    used, gated = np.empty(len(order), dtype=int), np.zeros(len(order), dtype=bool)
    for step, index in enumerate(order):
        eeg = trials.eeg[index]
        r1 = trials.cca[index]
        r2 = _omscca_scores(eeg, wx, wy, trials.centered_reference) if step else 0
        r3 = _psf_scores(eeg, spatial, trials.reference_q) if step and psf_ready else 0

        cca_label = (weights @ r1).argmax()
        final_label = (weights @ (r1 + r2 + r3)).argmax()
        oms_label = cca_label if simplified else (weights @ (r1 + r3)).argmax()
        parts = dict(r1=r1, r2=r2, r3=r3)
        scores[step] = weights @ sum((parts[name] for name in components), start=np.zeros_like(r1))
        if teacher is not None and teacher[step] >= 0:      # T31：−1 表示这一步用自身标签
            oms_label = teacher[step]
            if teacher[step] == final_label:
                gated[step] = True
                u = _unit(np.linalg.solve(trials.cca_rx[index], trials.cca_u[index, :, teacher[step], :, None])[..., 0])
                uu += u[..., :, None] * u[..., None, :]
                spatial, psf_ready = _psf_filters(uu), True
        elif simplified or cca_label == final_label:
            gated[step] = True
            uu += trials.psf_update[index]
            spatial, psf_ready = _psf_filters(uu), True
        xx += trials.xx[index]
        xy += eeg.transpose(0, 2, 1) @ trials.reference[oms_label]
        wx, wy = _omscca_filters(xx, xy)
        used[step] = oms_label
    if return_labels:
        return scores, used, gated
    return scores


def oacca_online(x, freqs, phases, components=("r1", "r2", "r3"), a=1.25, b=0.25, *, simplified=False):
    """默认使用原作者版，simplified=True 使用 B03 §II-B。"""
    trials = prepare_trials(x, freqs, phases, a, b, sample_offset=int(simplified))
    if components == ("r1",):
        return trials.cca.transpose(0, 2, 1) @ trials.weights
    return score_stream(trials, np.arange(len(x)), components, simplified=simplified)
