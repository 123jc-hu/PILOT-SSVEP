"""B03 §II-C 的 OAECA-M，按 T05 确认的输入和在线更新口径。"""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

from .oacca import _cca_trials, _omscca_filters, _omscca_scores, _psf_filters, _psf_scores, _unit

DELTA = 0.015


class OAECATrials(NamedTuple):
    eeg: np.ndarray
    reference: np.ndarray
    centered_reference: np.ndarray
    ref_q: np.ndarray
    ref_q_by_time: np.ndarray
    ref_gram: np.ndarray
    cca: np.ndarray
    cca_rx: np.ndarray
    cca_u: np.ndarray
    xx: np.ndarray
    weights: np.ndarray
    neighbors: np.ndarray
    nearest: np.ndarray


def reliability(scores):
    shifted = scores - scores.min(axis=-1, keepdims=True)
    total = shifted.sum(axis=-1)
    top = np.partition(shifted, -2, axis=-1)[..., -2:]
    return np.divide(top[..., 1] - top[..., 0], total, out=np.zeros_like(total, dtype=float), where=total != 0)


def mitl_label(cca_label, model_label, d_cca, d_model):
    return np.where(d_model - d_cca >= DELTA, model_label, cca_label)


def prepare_trials(x, freqs, phases, n_neig):
    eeg, refs, centered, qy, rx, u, cca = _cca_trials(x, freqs, phases, sample_offset=1)
    weights = np.arange(1, eeg.shape[1] + 1) ** -1.25 + 0.25
    frequency_order = np.argsort(freqs)
    ranks = np.argsort(frequency_order)
    # [33] 偶数宽度窗口向低频侧多取一类，边界保持原宽度。
    starts = np.clip(ranks - n_neig // 2, 0, len(freqs) - n_neig)
    neighbors = (ranks >= starts[:, None]) & (ranks < starts[:, None] + n_neig)
    # 比较整数频率秩距离，避免 0.2 Hz 的浮点表示破坏等距排序。
    nearest = frequency_order[np.argsort(abs(ranks[:, None] - np.arange(len(freqs))), axis=1, kind="stable")]
    return OAECATrials(eeg, refs, centered, qy, np.ascontiguousarray(qy.transpose(1, 0, 2)),
                       refs.swapaxes(-1, -2) @ refs, cca, rx, u, eeg.swapaxes(-1, -2) @ eeg, weights,
                       neighbors.astype(np.float64), nearest)


def _template_coefficients(trials, counts, sum_yx):
    """逐类加总式 10 的充分统计量，等价于历史试次逐条拼接。"""
    n_targets, n_ref = trials.reference.shape[0], trials.reference.shape[-1]
    n_ch = sum_yx.shape[-1]
    valid = trials.neighbors @ counts > 0
    gram = trials.neighbors[valid] @ (counts[:, None] * trials.ref_gram.reshape(n_targets, -1))
    cross = trials.neighbors[valid] @ sum_yx.transpose(1, 0, 2, 3).reshape(n_targets, -1)
    cross = cross.reshape(-1, len(sum_yx), n_ref, n_ch).transpose(1, 0, 2, 3)
    coeff = np.empty_like(sum_yx)
    coeff[:, valid] = np.linalg.solve(gram.reshape(-1, n_ref, n_ref), cross)
    nearest = trials.nearest[~valid]
    usable = nearest[np.arange(len(nearest)), valid[nearest].argmax(axis=1)]
    coeff[:, ~valid] = coeff[:, usable]
    return coeff


def _gsf_filters(templates, coeff, gram, counts, xx, sum_yx):
    centered = templates - templates.mean(axis=1, keepdims=True)
    between = (centered.swapaxes(-1, -2) @ centered).mean(axis=1)

    # 展开式 12 的残差散度，所有历史试次都用当前模板。
    transposed = coeff.swapaxes(-1, -2)
    mixed = (transposed @ sum_yx).sum(axis=1)
    model_energy = np.einsum("f,kfcd->kcd", counts, transposed @ gram @ coeff)
    within = (xx - mixed - mixed.swapaxes(-1, -2) + model_energy) / counts.sum()

    spectrum = np.linalg.eigvalsh(within)
    valid = spectrum[:, 0] > (within.shape[-1] * np.finfo(float).eps * spectrum[:, -1])
    spatial = np.empty((len(within), within.shape[-1]))
    for band in np.flatnonzero(valid):
        n = within.shape[-1]
        _, vec = eigh(between[band], within[band], check_finite=False, subset_by_index=(n - 1, n - 1))
        spatial[band] = vec[:, 0]
    return spatial, valid


def _extended_scores(eeg, templates, spatial, usable_gsf, ref_q, ref_q_by_time):
    """式 14 的分量，仅计算已有相应模板或空间滤波器的子带。"""
    added = eeg[:, None] + templates
    added -= added.mean(axis=-2, keepdims=True)
    qx = np.linalg.qr(added)[0]
    r4 = np.linalg.svd(qx.swapaxes(-1, -2) @ ref_q, compute_uv=False)[..., 0]
    r5 = np.zeros_like(r4)
    r6 = np.zeros_like(r4)
    if usable_gsf.any():
        active = spatial[usable_gsf]
        r5[usable_gsf] = _psf_scores(eeg[usable_gsf], active, ref_q_by_time)
        test = (eeg[usable_gsf] @ active[..., None])[..., 0]
        template = (templates[usable_gsf] @ active[:, None, :, None])[..., 0]
        template -= template.mean(axis=-1, keepdims=True)
        r6[usable_gsf] = np.einsum("kt,kft->kf", _unit(test), _unit(template))
    return r4, r5, r6


def score_stream(trials, order, baseline=None, return_labels=False):
    """baseline：按呈现顺序的 (试次, 类别) 得分，替代 CCA 作为数据清洗的基线（T07）；不传时为原 OAECA-M。
    return_labels：另返回每个试次清洗后实际用于更新的标签（T17），不改变得分。"""
    eeg, refs, weights = trials.eeg, trials.reference, trials.weights
    _, n_bands, _, n_ch = eeg.shape
    n_targets, _, n_ref = refs.shape
    scores = np.empty((len(order), n_targets))
    counts = np.zeros(n_targets, dtype=np.int64)
    uu = np.zeros((n_bands, n_ch, n_ch))
    xx = np.zeros_like(uu)
    xy = np.zeros((n_bands, n_ch, n_ref))
    sum_yx = np.zeros((n_bands, n_targets, n_ref, n_ch))
    used = np.empty(len(order), dtype=int)
    for step, index in enumerate(order):
        trial = eeg[index]
        r1 = trials.cca[index]
        base = weights @ r1 if baseline is None else baseline[step]
        if step:
            r2 = _psf_scores(trial, psf, trials.ref_q_by_time)
            r3 = _omscca_scores(trial, wx, wy, trials.centered_reference)
            r4, r5, r6 = _extended_scores(trial, templates, spatial, usable_gsf, trials.ref_q, trials.ref_q_by_time)
            scores[step] = weights @ (r1 + r2 + r3 + r4 + r5 + r6)
        else:
            scores[step] = base

        clean = int(mitl_label(base.argmax(), scores[step].argmax(),
                               reliability(base), reliability(scores[step])))
        counts[clean] += 1
        used[step] = clean
        new_yx = refs[clean].T @ trial
        sum_yx[:, clean] += new_yx
        xx += trials.xx[index]
        xy += new_yx.swapaxes(-1, -2)
        wx, wy = _omscca_filters(xx, xy)

        cca_spatial = _unit(np.linalg.solve(trials.cca_rx[index], trials.cca_u[index, :, clean, :, None])[..., 0])
        uu += cca_spatial[..., :, None] * cca_spatial[..., None, :]
        psf = _psf_filters(uu)

        coeff = _template_coefficients(trials, counts, sum_yx)
        templates = refs @ coeff
        spatial, usable_gsf = _gsf_filters(templates, coeff, trials.ref_gram, counts, xx, sum_yx)
    if return_labels:
        return scores, used
    return scores


def oaeca_online(x, freqs, phases, *, n_neig):
    trials = prepare_trials(x, freqs, phases, n_neig)
    return score_stream(trials, np.arange(len(x)))
