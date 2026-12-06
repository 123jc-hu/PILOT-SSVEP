"""在线 msCCA、在线 msTRCA、在线 TDCA（Wang 等，JBHI 2026）的 Python 移植。

逐行对照作者 MATLAB 代码 external/Online-Adaptation-Framework（commit b87ac31）：
online_mscca.m、online_mstrca.m、online_tdca.m、solve_lsframe.m、cal_ir.m、gen_common_H.m。
两处等价改写：cal_ir 的交替最小二乘用格拉姆矩阵（SS'、SH'、HH'）代替拼接全部历史；
online_tdca 的 F 更新把 3×3 分块组合矩阵展开成显式公式。每个对象对应一个子带。
"""

import warnings
from functools import lru_cache

import numpy as np
from scipy.linalg import LinAlgError, LinAlgWarning, lu_factor, lu_solve, qr, svd

warnings.filterwarnings("ignore", category=LinAlgWarning)  # 作者脚本 warning off

REFRESH = 60          # gen_common_H 默认刷新率
ERP_PERIOD = 1.05 / 8  # conv_H_0725.m：基频 8 Hz


def mround(x):
    """MATLAB round：0.5 远离零取整（numpy 的 round 是银行家舍入）。"""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def ref_signals(freqs, phases, fs, n, n_harm=5):
    """(类别, n, 2H)，列顺序 sin1, cos1, sin2, cos2, …，与作者代码一致。"""
    t = np.arange(n) / fs
    out = np.empty((len(freqs), n, 2 * n_harm))
    for h in range(1, n_harm + 1):
        arg = 2 * np.pi * h * np.outer(freqs, t) + h * np.asarray(phases)[:, None]
        out[:, :, 2 * h - 2], out[:, :, 2 * h - 1] = np.sin(arg), np.cos(arg)
    return out


def _conv_h(f0, ph, fs, tw):
    """conv_H_0725.m：按 60 Hz 刷新采样的刺激，在每个闪烁周期起点放一个脉冲，再错位堆成 (erp_len, n)。"""
    n = int(np.floor(tw * fs))
    t = np.arange(n) / fs
    h0 = np.cos(2 * np.pi * f0 * t + ph) + 1
    sel = mround(fs / REFRESH * np.arange(int(np.floor(REFRESH * tw - 1)) + 1)).astype(int) + 1  # 1 起算
    h = np.empty(n)
    val, cn = h0[0], 0
    for m in range(n):
        if m + 1 == sel[cn]:
            val = h0[m]
            if cn < len(sel) - 1:
                cn += 1
        h[m] = val
    phase = np.mod(2 * np.pi * f0 * t + ph, 2 * np.pi)
    hs = np.where(phase < 0.2 * 2 * np.pi, 2.0, 0.0)  # square(·, 20) + 1
    thres = int(np.floor(0.9 * fs / f0))
    count = thres + 1
    for m in range(n):
        if hs[m] == 0:
            count = thres + 1
        elif count >= thres:
            hs[m] = h[m]
            count = 1
        else:
            count += 1
            hs[m] = 0
    hs[hs > 1] = 2
    erp_len = int(mround(ERP_PERIOD * fs))
    H = np.zeros((erp_len, n + erp_len))
    for k in range(erp_len):
        H[k, k:k + n] = hs
    return H[:, :n]


@lru_cache(maxsize=None)
def common_h(f0, ph, fs, n):
    """gen_common_H.m + common_H.m：按 8/f0 拉伸冲激响应的时间轴，使所有频率共用一个 CIR。"""
    H = _conv_h(f0, ph, fs, n / fs)
    rows, cols = H.shape
    out = np.zeros_like(H)
    trans = 8 / f0
    for i in range(rows):
        for j in range(i, cols):
            if i == 0 or out[i - 1, j] == 0:
                out[i, j] = H[int(np.ceil(trans * (i + 1))) - 1, j]
    return out


def _orth(x):
    """canoncorr 的列空间：中心化后带主元 QR，按 MATLAB 的容差去掉相关列。"""
    x = x - x.mean(0)
    q, r, _ = qr(x, mode="economic", pivoting=True)
    d = np.abs(np.diag(r))
    tol = max(x.shape) * np.finfo(float).eps * (d[0] if len(d) else 0)
    return q[:, d > tol]


def canoncorr1(x, y=None, qy=None):
    """MATLAB canoncorr 的第一个典型相关系数。"""
    qx = _orth(x)
    qy = _orth(y) if qy is None else qy
    if qx.shape[1] == 0 or qy.shape[1] == 0:
        return 0.0
    return min(np.linalg.svd(qx.T @ qy, compute_uv=False)[0], 1.0)


def corrcoef(a, b):
    """MATLAB corrcoef(A, B)：两个矩阵先按列展平；常数输入得到 NaN。"""
    a, b = a.ravel(order="F") - a.mean(), b.ravel(order="F") - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return np.nan if den == 0 else (a @ b) / den


def matlab_inv(M):
    """MATLAB inv：LU 出现零主元时返回全 Inf（只出现少数类别时 HH' 恰好奇异）。"""
    lu, piv = lu_factor(M, check_finite=False)
    if np.any(np.diag(lu) == 0):
        return np.full_like(M, np.inf)
    return lu_solve((lu, piv), np.eye(len(M)))


def _polar_svd(P):
    """SciPy 的 gesdd 在 P 为正交阵的常数倍时也会不收敛（E01，eldBETA S17）；此时改用 gesvd，极分解相差约 1e-15。
    只在不收敛时换驱动，所以此前能算的情形逐位不变。"""
    try:
        return svd(P, full_matrices=False)
    except LinAlgError:
        return svd(P, full_matrices=False, lapack_driver="gesvd")


def solve_lsframe(F, K):
    """solve_lsframe.m：R = K^{-1/2}，W 与 M 交替更新至 M 收敛（最多 100 轮）。"""
    dk, vk = np.linalg.eigh((K + K.T) / 2)
    idx = np.argsort(dk)[::-1]
    dk, vk = dk[idx], vk[:, idx]
    if dk.min() > 0:  # MATLAB 中 K 正定时 R 为实数，R'FR 对称
        R = (vk / np.sqrt(dk)) @ vk.T
        dm, vm = np.linalg.eigh((R.T @ F @ R + (R.T @ F @ R).T) / 2)
        order = np.argsort(dm)[::-1]
    else:
        R = (vk / np.sqrt(dk.astype(complex))) @ vk.T
        dm, vm = np.linalg.eig(R.T @ F @ R)
        order = np.lexsort((np.angle(dm), np.abs(dm)))[::-1]
    m_old = vm[:, order]
    W = None
    for _ in range(100):
        W = np.linalg.solve(F, F @ R @ m_old)
        # M 是 P 的极分解（P 非奇异时唯一）。numpy 自带 OpenBLAS 的 gesdd 在 P 为正交阵的常数倍时会不收敛，改用 SciPy
        u, _, vh = _polar_svd(R.T @ F @ W)
        m = u @ vh
        diff = np.mean(np.abs(m - m_old) ** 2)
        m_old = m
        if diff < 1e-10:
            break
    return W


def cal_ir(A, B, G, rng):
    """cal_ir.m（reg_method='none'）。A = SS' (C,C)，B = SH' (C,E)，G = HH' (E,E)。返回 (ir, w)。"""
    if A.shape[0] == 1:
        return B @ np.linalg.pinv(G), np.ones(1)
    g_inv, a_inv = matlab_inv(G), matlab_inv(A)
    err = lambda w, x: np.sqrt(max(w @ A @ w - 2 * w @ B @ x + x @ G @ x, 0.0))
    w_old = rng.standard_normal(A.shape[0])
    x_old = w_old @ B @ g_inv
    e_old = err(w_old, x_old)
    it_err, it = 100.0, 1
    while it_err > 1e-4 and it < 200:
        w_new = x_old @ B.T @ a_inv
        x_new = w_new @ B @ g_inv
        e_new = err(w_new, x_new)
        it += 1
        it_err = abs(e_old - e_new)
        w_old, x_old, e_old = w_new / np.std(w_new, ddof=1), x_new / np.std(x_new, ddof=1), e_new
    return x_new, w_new


class _Base:
    """三种方法共用：参考信号、公共冲激响应（CIR）的在线估计与生成模板。"""

    def __init__(self, freqs, phases, fs, ch, n, rng, n_harm=5):
        self.S, self.fs, self.ch, self.n, self.rng = len(freqs), fs, ch, n, rng
        self.ref = ref_signals(freqs, phases, fs, n, n_harm)
        self.qref = [_orth(r) for r in self.ref]
        self.com_h = [common_h(float(f), float(p), fs, n) for f, p in zip(freqs, phases)]
        self.remove = [int(np.floor(1 / f * fs)) for f in freqs]
        self.com_h_ext = [common_h(float(f), float(p), fs, n + r) for f, p, r in zip(freqs, phases, self.remove)]
        self.raw_sum = np.zeros((self.S, n, ch))   # 各类伪标签试次之和（CIR 用）
        self.w_com = None
        self.gen = np.zeros((self.S, n, ch))
        self.gen_template = None

    def update_ir(self):
        present = [s for s in range(self.S) if self.raw_sum[s].sum() != 0]
        X = [self.raw_sum[s] for s in present]
        H = [self.com_h[s] for s in present]
        A = sum(x.T @ x for x in X)
        B = sum(x.T @ h.T for x, h in zip(X, H))
        G = sum(h @ h.T for h in H)
        ir, w = cal_ir(A, B, G, self.rng)
        self.w_com = w
        g_pinv = np.linalg.pinv(G)
        ir_ch = B @ g_pinv  # 单通道分支：每个通道的 CIR
        self.gen = np.stack([(ir_ch @ h)[:, r:].T for h, r in zip(self.com_h_ext, self.remove)])
        self.gen_template = np.stack([(ir @ h)[r:] for h, r in zip(self.com_h_ext, self.remove)])

    def r56(self, X):
        r5, r6 = np.zeros(self.S), np.zeros(self.S)
        if self.w_com is not None and not np.all(np.isnan(self.w_com)):  # MATLAB: if isnan(w) 仅在全为 NaN 时成立
            xw = X @ self.w_com
            for s in range(self.S):
                r5[s] = corrcoef(xw, self.gen_template[s])
                r6[s] = canoncorr1(xw[:, None], qy=self.qref[s])
        return r5, r6

    def r1(self, X):
        qx = _orth(X)
        return np.array([min(np.linalg.svd(qx.T @ q, compute_uv=False)[0], 1.0) for q in self.qref])


class OnlineMSCCA(_Base):
    def __init__(self, freqs, phases, fs, ch, n, rng):
        super().__init__(freqs, phases, fs, ch, n, rng)
        self.omega_y = np.zeros((self.ref.shape[2], ch))
        self.omega_x = np.zeros((self.S, n, ch))
        self.F, self.K = np.zeros((ch, ch)), np.zeros((ch, ch))
        self.W = self.V = None

    def update(self, X, s):
        q = self.ref[s].T @ X
        self.F += self.omega_y.T @ q + q.T @ self.omega_y + q.T @ q
        self.omega_y += q
        o = self.omega_x[s]
        self.K += o.T @ X + X.T @ o + X.T @ X
        self.omega_x[s] += X
        self.raw_sum[s] += X
        self.W = solve_lsframe(self.F, self.K)
        self.V = self.omega_y @ self.W
        self.update_ir()

    def eval(self, X):
        r1 = self.r1(X)
        r2, r3, r4 = np.zeros(self.S), np.zeros(self.S), np.zeros(self.S)
        if self.W is not None:
            xw = X @ self.W[:, 0]
            for s in range(self.S):
                r2[s] = corrcoef(xw, self.ref[s] @ self.V[:, 0])
                r = corrcoef(xw, (self.gen[s] + self.omega_x[s]) @ self.W[:, 0])
                r3[s] = corrcoef(xw, self.gen[s] @ self.W[:, 0]) if np.isnan(r) else r
                r4[s] = canoncorr1(xw[:, None], qy=self.qref[s])
        return (r1, r2, r3, r4, *self.r56(X))


class OnlineMSTRCA(_Base):
    def __init__(self, freqs, phases, fs, ch, n, rng):
        super().__init__(freqs, phases, fs, ch, n, rng)
        self.omega_x = np.zeros((self.S, n, ch))
        self.F, self.K = np.zeros((ch, ch)), np.zeros((ch, ch))
        self.W = None

    def update(self, X, s):
        o = self.omega_x[s]
        self.F += o.T @ X + X.T @ o + X.T @ X
        self.K += X.T @ X
        self.omega_x[s] += X
        self.raw_sum[s] += X
        self.W = np.real(solve_lsframe(self.F, self.K))
        self.update_ir()

    def eval(self, X):
        r1 = self.r1(X)
        r3, r4 = np.zeros(self.S), np.zeros(self.S)
        if self.W is not None:
            xw = X @ self.W[:, 0]
            for s in range(self.S):
                r = corrcoef(xw, (self.gen[s] + self.omega_x[s]) @ self.W[:, 0])
                if np.isnan(r):
                    r3 = np.zeros(self.S)
                else:
                    r3[s] = r
                r4[s] = canoncorr1(xw[:, None], qy=self.qref[s])
        return (r1, np.zeros(self.S), r3, r4, *self.r56(X))


class OnlineTDCA(_Base):
    def __init__(self, freqs, phases, fs, ch, n, rng, n_delay=6, nt=5, n_comp=8):
        super().__init__(freqs, phases, fs, ch, n, rng)
        self.d, self.nt, self.n_comp = n_delay - 1, nt, n_comp
        dim = ch * n_delay
        self.omega_x = np.zeros((self.S, 2 * n, dim))
        self.omega_all = np.zeros((2 * n, dim))
        self.F, self.K = np.zeros((dim, dim)), np.zeros((dim, dim))
        self.W = None
        self.ref_pinv = [np.linalg.pinv(r - r.mean(0)) for r in self.ref]

    def delay(self, X):
        return np.hstack([X] + [np.vstack([X[i:], np.zeros((i, X.shape[1]))]) for i in range(1, self.d + 1)])

    def ext(self, Xd, s):
        """get_ext_X：下半部分为 Y Y' Xd / (n/2)。"""
        r = self.ref[s]
        return np.vstack([Xd, r @ (r.T @ Xd) / (self.n / 2)])

    def update(self, X, s):
        self.raw_sum[s] += X
        x = self.ext(self.delay(X), s)
        S = self.S
        self.F += (-S * (self.omega_all.T @ x + x.T @ self.omega_all)
                   + S ** 2 * (self.omega_x[s].T @ x + x.T @ self.omega_x[s])
                   + S * (S - 1) * (x.T @ x))
        self.omega_x[s] += x
        e = self.nt * x - self.omega_x[s]
        self.K += e.T @ e
        self.omega_all += x
        self.W = None if self.K.sum() == 0 else np.real(solve_lsframe(self.F, self.K))
        self.update_ir()

    def eval(self, X):
        r1 = self.r1(X)
        r2, r3, r4 = np.zeros(self.S), np.zeros(self.S), np.zeros(self.S)
        if self.W is not None:
            W = self.W[:, :self.n_comp]
            Xd = self.delay(X)
            xdw = Xd @ W
            for s in range(self.S):
                Xi = self.ext(Xd, s)
                tmpl = self.omega_x[s] + self.ext(self.delay(self.gen[s]), s)
                xiw = Xi @ W
                r = corrcoef(xiw, tmpl @ W)
                if np.isnan(r):
                    r3 = np.zeros(self.S)
                else:
                    r3[s] = r
                # 作者代码的 r2（模板 CCA）不在原文式 (26) 的组合里，这里不计算，保持为 0
                v = self.ref_pinv[s] @ (xdw - xdw.mean(0))
                r4[s] = canoncorr1(xdw, self.ref[s] @ v)
        return (r1, r2, r3, r4, *self.r56(X))


def sq(r):
    return np.sign(r) * r ** 2


# 原文式 (26) 的特征组合（作者测试脚本：msCCA 用 r_6、msTRCA 用 r_6、TDCA 用 r_7，不含 TDCA 代码里额外的 r2）
COMBINE = {
    "omscca": lambda r: sum(sq(r[i]) for i in (0, 1, 2, 3, 4, 5)),
    "omstrca": lambda r: sum(sq(r[i]) for i in (0, 2, 3, 4, 5)),
    "otdca": lambda r: sum(sq(r[i]) for i in (0, 2, 3, 4, 5)),
}
CLASSES = {"omscca": OnlineMSCCA, "omstrca": OnlineMSTRCA, "otdca": OnlineTDCA}


def run_stream(method, x, labels, freqs, phases, fs, fb, rng, teacher=None):
    """x: (试次, 子带, n, C)，按呈现顺序。返回 (得分 (试次, 类别), CCA 得分, 用于更新的标签)。

    teacher：每个试次用于更新的伪标签（如先验老师或真实标签），None 时用方法自己的预测。
    """
    models = [CLASSES[method](freqs, phases, fs, x.shape[3], x.shape[2], rng) for _ in range(x.shape[1])]
    scores, cca, used = [], [], []
    for t in range(len(x)):
        feats = [m.eval(x[t, k]) for k, m in enumerate(models)]
        sc = fb @ np.stack([COMBINE[method](r) for r in feats])
        scores.append(sc)
        cca.append(fb @ np.stack([r[0] for r in feats]))
        label = int(sc.argmax()) if teacher is None else int(teacher[t])
        used.append(label)
        for k, m in enumerate(models):
            m.update(x[t, k], label)
    return np.array(scores), np.array(cca), np.array(used)
