"""T11 的检查点模型，当前试次先打分，获准后才提交给在线状态。"""

from typing import NamedTuple

import numpy as np

from scripts import t02h_reliable_pseudolabel as t02h
from scripts.t02f_online_tta import ROUNDS, class_means
from scripts.t07_prior_oaeca import zscore
from . import data as common, oacca, oaeca, online_ls
from .cir import _design, cir_scores
from .fbcca import fbcca_scores


class CheckpointData(NamedTuple):
    window: float
    x: np.ndarray
    freqs: np.ndarray
    phases: np.ndarray
    prior: tuple
    response: np.ndarray    # 先验核对每个目标的响应 (目标, 子带, 采样点)
    deviation: list         # 每个子带：核偏差基对每个目标的响应 (目标, 采样点, 秩)
    fbcca: np.ndarray
    cir: np.ndarray
    oacca: oacca.OACCATrials
    oaeca: oaeca.OAECATrials
    tdca_r1: np.ndarray
    key: tuple


def prepare(window, x, freqs, phases, prior, neighbors, key=(0, 0)):
    """key：在线 TDCA 随机数种子中的 (数据集, 被试)，同 T12-B、E01。"""
    w, r, basis = prior
    design, shape = _design(freqs, phases, x.shape[-1]), (len(freqs), x.shape[-1], -1)
    return CheckpointData(window, x, freqs, phases, prior, (design @ r.T).reshape(shape).transpose(0, 2, 1),
                          [(design @ u.T).reshape(shape) for u in basis],
                          fbcca_scores(x.astype(np.float64), freqs), cir_scores(x, w, r, freqs, phases),
                          oacca.prepare_trials(x, freqs, phases), oaeca.prepare_trials(x, freqs, phases, neighbors),
                          tdca_r1(x, freqs, phases), key)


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


class TDCABand(online_ls.OnlineTDCA):
    """online_ls.OnlineTDCA 的批量写法（单个子带）：打分对类别向量化，r1 由外部按试次预先算好。"""

    def __init__(self, freqs, phases, fs, ch, n, rng):
        super().__init__(freqs, phases, fs, ch, n, rng)
        self.h = np.stack(self.com_h)
        self.h_ext = np.stack([h[:, r:] for h, r in zip(self.com_h_ext, self.remove)])
        self.q = np.stack(self.qref)
        self.xx = np.zeros((self.S, ch, ch))
        self.xh = np.zeros((self.S, ch, self.h.shape[1]))
        self.hh = self.h @ self.h.transpose(0, 2, 1)
        self.present = np.zeros(self.S, bool)

    def extend(self, top):
        """ext 的批量形式，输入已乘空间滤波器。"""
        return np.concatenate([top, self.ref @ (self.ref.transpose(0, 2, 1) @ top) / (self.n / 2)], 1)

    def update(self, X, s):
        super().update(X, s)
        self.template = None

    def update_ir(self):
        s = self.changed
        self.present[s] = self.raw_sum[s].sum() != 0
        self.xx[s] = self.raw_sum[s].T @ self.raw_sum[s]
        self.xh[s] = self.raw_sum[s].T @ self.h[s].T
        A, B, G = (m[self.present].sum(0) for m in (self.xx, self.xh, self.hh))
        ir, self.w_com = online_ls.cal_ir(A, B, G, self.rng)
        self.gen = (B @ np.linalg.pinv(G) @ self.h_ext).transpose(0, 2, 1)
        self.gen_template = ir @ self.h_ext

    def features(self, X):
        """返回 (r3, r4, r5, r6)，定义同 OnlineTDCA.eval。"""
        r3, r4, r5, r6 = np.zeros((4, self.S))
        if self.W is not None:
            W = self.W[:, :self.n_comp]
            if self.template is None:
                top = np.zeros((self.S, self.n, W.shape[1]))
                for i in range(self.d + 1):
                    top[:, :self.n - i] += self.gen[:, i:] @ W[i * self.ch:(i + 1) * self.ch]
                t = (self.omega_x @ W + self.extend(top)).reshape(self.S, -1)
                self.template = t - t.mean(1, keepdims=True)
            xdw = self.delay(X) @ W
            x = self.extend(np.broadcast_to(xdw, (self.S, *xdw.shape))).reshape(self.S, -1)
            r3 = _corr(x - x.mean(1, keepdims=True), self.template)
            if np.isnan(r3).any():  # 作者代码遇到 NaN 时把整个 r3 清零，再继续填后面的类别
                r3[:np.flatnonzero(np.isnan(r3))[-1] + 1] = 0
            # xdw 与其在参考子空间上的投影的典型相关，等于 xdw 与参考信号的典型相关
            r4 = _canon(online_ls._orth(xdw), self.q)
        if self.w_com is not None and not np.all(np.isnan(self.w_com)):
            xw = X @ self.w_com
            g = self.gen_template - self.gen_template.mean(1, keepdims=True)
            r5 = _corr((xw - xw.mean())[None], g)
            r6 = _canon(online_ls._orth(xw[:, None]), self.q)
        return r3, r4, r5, r6


def _corr(a, b):
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.where(den == 0, np.nan, (a * b).sum(1) / np.where(den == 0, 1, den))


def _canon(qx, q):
    return np.minimum(np.linalg.svd(qx.T @ q, compute_uv=False)[:, 0], 1.0) if qx.shape[1] else np.zeros(len(q))


def tdca_r1(x, freqs, phases):
    """在线 TDCA 的 CCA 特征 (试次, 子带, 类别)，与在线状态无关，只算一次。"""
    q = np.stack([online_ls._orth(r) for r in online_ls.ref_signals(freqs, phases, common.FS, x.shape[-1])])
    return np.array([[_canon(online_ls._orth(b.T), q) for b in trial] for trial in x])


class OTDCA:
    """在线 TDCA，逐试次等价于 online_ls.run_stream；一个随机数流依次供五个子带使用，与其相同。"""

    def __init__(self, data, rng):
        self.x, self.r1 = data.x, data.tdca_r1
        bands, channels, n = data.x.shape[1:]
        self.bands = [TDCABand(data.freqs, data.phases, common.FS, channels, n, rng) for _ in range(bands)]
        self.weights = np.arange(1, bands + 1) ** -1.25 + 0.25

    def score(self, index, teacher=None):
        feats = [online_ls.sq(self.r1[index, k]) + sum(map(online_ls.sq, b.features(self.x[index, k].T)))
                 for k, b in enumerate(self.bands)]
        scores = self.weights @ np.stack(feats)
        return scores, int(scores.argmax()) if teacher is None else int(teacher)

    def add(self, index, label):
        for k, b in enumerate(self.bands):
            b.changed = label
            b.update(self.x[index, k].T, label)


class OnDual:
    """教师 pCIR-OA。等价于 t02h.adapt(mode="dual")：核写成 r0 + a·U，设计矩阵与 r0、U 的乘积每个检查点只算一次。"""

    def __init__(self, data):
        self.data = data
        self.n_fit = 0
        self.weights = np.arange(1, len(data.prior[0]) + 1) ** -1.25 + 0.25
        self.set_model(data.prior[0], data.response)

    def set_model(self, w, response):
        self.w, self.templates = w, _unit_norm(response)

    def scores(self, x):
        eeg = _unit_norm((self.w[:, None] @ x)[..., 0, :])
        return np.einsum("nkf,k->nf", (self.templates.transpose(1, 0, 2) @ eeg.transpose(1, 2, 0)).transpose(2, 0, 1),
                         self.weights)

    def refresh(self, history):
        d = self.data
        if len(history) == self.n_fit:
            return
        self.n_fit = len(history)
        x, fb = d.x[history], d.fbcca[history]
        self.set_model(d.prior[0], d.response)
        response = d.response
        for _ in range(ROUNDS):
            sc = self.scores(x)
            pred = np.where(t02h.reliability(sc) < t02h.reliability(fb), fb.argmax(1), sc.argmax(1))
            classes, means = class_means(x, pred)
            cross = (means @ response[classes][..., None]).sum(0)
            cov = (means @ means.swapaxes(-1, -2)).sum(0)
            cov += (1e-6 * cov.diagonal(axis1=-2, axis2=-1).mean(-1))[:, None, None] * np.eye(cov.shape[-1])
            w = np.linalg.solve(cov, cross)[..., 0]
            w /= np.linalg.norm(w, axis=-1, keepdims=True)
            residual = (w[:, None] @ means)[..., 0, :] - d.response[classes]
            response = d.response.copy()
            for k, u in enumerate(d.deviation):
                a = np.linalg.lstsq(u[classes].reshape(-1, u.shape[-1]), residual[:, k].ravel(), rcond=None)[0]
                response[:, k] += u @ a
            self.set_model(w, response)

    def score(self, index):
        return self.scores(self.data.x[index][None])[0]


def _unit_norm(a):
    a = a - a.mean(-1, keepdims=True)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-6)


class OnlineCheckpoint:
    def __init__(self, data, method, seed=0):
        """seed：呈现顺序的编号，只用于在线 TDCA 的随机初始化。"""
        self.data = data
        self.method = method
        self.history = []
        self.host = None
        self.dual = None
        if method in ("oacca", "oacca_teacher", "fuse_teacher"):
            self.host = OACCA(data.oacca)
        elif method in ("oaeca_m", "oaeca_prior", "fuse_prior"):
            self.host = OAECA(data.oaeca)
        elif method in ("otdca", "otdca_teacher", "fuse_otdca"):
            stream_id = 0 if method == "otdca" else 10
            self.host = OTDCA(data, np.random.default_rng([*data.key, seed, round(data.window * 10), stream_id]))
        if method in ("on_dual", "oacca_teacher", "fuse_teacher", "oaeca_prior", "fuse_prior", "otdca_teacher", "fuse_otdca"):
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
        if method in ("oacca_teacher", "fuse_teacher", "otdca_teacher", "fuse_otdca"):
            scores, update = self.host.score(index, teacher=dual.argmax())
        elif method in ("oaeca_prior", "fuse_prior"):
            scores, update = self.host.score(index, baseline=dual)
        else:
            scores, update = self.host.score(index)
        if method in ("fuse_teacher", "fuse_prior", "fuse_otdca"):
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
