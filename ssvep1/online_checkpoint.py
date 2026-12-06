"""T11 的检查点模型，当前试次先打分，获准后才提交给在线状态。"""

from typing import NamedTuple

import numpy as np

from scripts import t02h_reliable_pseudolabel as t02h
from scripts.t07_prior_oaeca import zscore
from . import oacca, oaeca
from .cir import _design, cir_scores
from .fbcca import fbcca_scores


class CheckpointData(NamedTuple):
    window: float
    x: np.ndarray
    freqs: np.ndarray
    phases: np.ndarray
    prior: tuple
    design: np.ndarray
    fbcca: np.ndarray
    cir: np.ndarray
    oacca: oacca.OACCATrials
    oaeca: oaeca.OAECATrials


def prepare(window, x, freqs, phases, prior, neighbors):
    w, r, _ = prior
    return CheckpointData(window, x, freqs, phases, prior, _design(freqs, phases, x.shape[-1]),
                          fbcca_scores(x.astype(np.float64), freqs), cir_scores(x, w, r, freqs, phases),
                          oacca.prepare_trials(x, freqs, phases), oaeca.prepare_trials(x, freqs, phases, neighbors))


class OACCA:
    def __init__(self, trials):
        self.trials = trials
        _, bands, _, channels = trials.eeg.shape
        self.uu = np.zeros((bands, channels, channels))
        self.xx = np.zeros_like(self.uu)
        self.xy = np.zeros((bands, channels, trials.reference.shape[-1]))
        self.wx = self.wy = self.psf = None

    def score(self, index, teacher=None):
        t = self.trials
        eeg, r1 = t.eeg[index], t.cca[index]
        r2 = oacca._omscca_scores(eeg, self.wx, self.wy, t.centered_reference) if self.wx is not None else 0
        r3 = oacca._psf_scores(eeg, self.psf, t.reference_q) if self.psf is not None else 0
        scores = t.weights @ (r1 + r2 + r3)
        final_label = scores.argmax()
        if teacher is None:
            label = (t.weights @ (r1 + r3)).argmax()
            psf_trial = t.psf_update[index] if (t.weights @ r1).argmax() == final_label else None
        else:
            label, psf_trial = teacher, None
            if teacher == final_label:
                u = oacca._unit(np.linalg.solve(t.cca_rx[index], t.cca_u[index, :, label, :, None])[..., 0])
                psf_trial = u[..., :, None] * u[..., None, :]
        return scores, (label, psf_trial)

    def add(self, index, update):
        label, psf_trial = update
        t = self.trials
        if psf_trial is not None:
            self.uu += psf_trial
            self.psf = oacca._psf_filters(self.uu)
        self.xx += t.xx[index]
        self.xy += t.eeg[index].transpose(0, 2, 1) @ t.reference[label]
        self.wx, self.wy = oacca._omscca_filters(self.xx, self.xy)


class OAECA:
    def __init__(self, trials):
        self.trials = trials
        _, bands, _, channels = trials.eeg.shape
        targets, _, harmonics = trials.reference.shape
        self.counts = np.zeros(targets, dtype=np.int64)
        self.uu = np.zeros((bands, channels, channels))
        self.xx = np.zeros_like(self.uu)
        self.xy = np.zeros((bands, channels, harmonics))
        self.sum_yx = np.zeros((bands, targets, harmonics, channels))
        self.wx = self.wy = self.psf = None

    def score(self, index, baseline=None):
        t = self.trials
        eeg, r1 = t.eeg[index], t.cca[index]
        base = t.weights @ r1 if baseline is None else baseline
        scores = base
        if self.wx is not None:
            r2 = oacca._psf_scores(eeg, self.psf, t.ref_q_by_time)
            r3 = oacca._omscca_scores(eeg, self.wx, self.wy, t.centered_reference)
            r4, r5, r6 = oaeca._extended_scores(eeg, self.templates, self.spatial, self.usable_gsf,
                                                t.ref_q, t.ref_q_by_time)
            scores = t.weights @ (r1 + r2 + r3 + r4 + r5 + r6)
        clean = int(oaeca.mitl_label(base.argmax(), scores.argmax(), oaeca.reliability(base),
                                   oaeca.reliability(scores)))
        return scores, clean

    def add(self, index, clean):
        t = self.trials
        self.counts[clean] += 1
        new_yx = t.reference[clean].T @ t.eeg[index]
        self.sum_yx[:, clean] += new_yx
        self.xx += t.xx[index]
        self.xy += new_yx.swapaxes(-1, -2)
        self.wx, self.wy = oacca._omscca_filters(self.xx, self.xy)

        u = oacca._unit(np.linalg.solve(t.cca_rx[index], t.cca_u[index, :, clean, :, None])[..., 0])
        self.uu += u[..., :, None] * u[..., None, :]
        self.psf = oacca._psf_filters(self.uu)

        coeff = oaeca._template_coefficients(t, self.counts, self.sum_yx)
        self.templates = t.reference @ coeff
        self.spatial, self.usable_gsf = oaeca._gsf_filters(self.templates, coeff, t.ref_gram, self.counts,
                                                        self.xx, self.sum_yx)


class OnDual:
    def __init__(self, data):
        self.data = data
        self.n_fit = 0
        self.weights = np.arange(1, len(data.prior[0]) + 1) ** -1.25 + 0.25
        self.set_model(*data.prior[:2])

    def set_model(self, w, r):
        d = self.data
        self.w = w
        templates = (d.design @ r.T).reshape(len(d.freqs), d.x.shape[-1], len(w)).transpose(0, 2, 1)
        templates -= templates.mean(-1, keepdims=True)
        templates /= np.linalg.norm(templates, axis=-1, keepdims=True) + 1e-6
        self.templates = templates

    def refresh(self, history):
        d = self.data
        count = len(history)
        if count != self.n_fit:
            self.set_model(*t02h.adapt(d.x[history], d.fbcca[history], *d.prior, d.freqs, d.phases, "dual"))
            self.n_fit = count

    def score(self, index):
        d = self.data
        eeg = np.einsum("kct,kc->kt", d.x[index], self.w)
        eeg -= eeg.mean(-1, keepdims=True)
        eeg /= np.linalg.norm(eeg, axis=-1, keepdims=True) + 1e-6
        return np.einsum("kt,fkt,k->f", eeg, self.templates, self.weights)


class OnlineCheckpoint:
    def __init__(self, data, method):
        self.data = data
        self.method = method
        self.history = []
        self.host = None
        self.dual = None
        if method in ("oacca", "oacca_teacher", "fuse_teacher"):
            self.host = OACCA(data.oacca)
        elif method in ("oaeca_m", "oaeca_prior", "fuse_prior"):
            self.host = OAECA(data.oaeca)
        if method in ("on_dual", "oacca_teacher", "fuse_teacher", "oaeca_prior", "fuse_prior"):
            self.dual = OnDual(data)

    def score(self, index):
        method = self.method
        if method == "fbcca":
            return self.data.fbcca[index], None
        if method == "cir":
            return self.data.cir[index], None
        dual = self.dual.score(index) if self.dual is not None else None
        if method == "on_dual":
            return dual, None
        if method in ("oacca_teacher", "fuse_teacher"):
            scores, update = self.host.score(index, teacher=dual.argmax())
        elif method in ("oaeca_prior", "fuse_prior"):
            scores, update = self.host.score(index, baseline=dual)
        else:
            scores, update = self.host.score(index)
        if method in ("fuse_teacher", "fuse_prior"):
            scores = (zscore(dual[None]) + zscore(scores[None]))[0]
        return scores, update

    def add(self, index, stopped_at, update):
        assert stopped_at >= self.data.window, (index, stopped_at, self.data.window)
        if self.host is not None:
            self.host.add(index, update)
        self.history.append(index)

    def refresh(self):
        if self.dual is not None:
            self.dual.refresh(self.history)
