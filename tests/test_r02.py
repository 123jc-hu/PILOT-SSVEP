"""R02：插值对照实现正确（不因延迟或相位写错而过弱），模板不用测试被试和未见目标。"""

import numpy as np

from scripts import r02_gain_interpolation as r02
from ssvep1 import data
from ssvep1.cir import KERNEL, N_HARM, _design

F, P = data.stimulus_table()
UNSEEN = data.target_split(F, "grid8")
SEEN = np.setdiff1d(np.arange(40), UNSEEN)


def kernel_responses(n=125):
    """平滑核生成的无噪声响应：各谐波的核是峰在 60–140 ms 的高斯包络。"""
    tau = np.arange(KERNEL)[::-1] / data.FS   # _design 的窗口按时间先后排列，最后一列延迟为 0
    r = np.concatenate([a / h * np.exp(-((tau - 0.06 - 0.02 * h) / 0.03) ** 2 / 2)
                        for h in range(1, N_HARM + 1) for a in (1.0, -0.6)])
    return (_design(F, P, n) @ r).reshape(40, 1, n)


def test_recovers_unseen_responses_of_a_shared_kernel():
    truth = kernel_responses()
    for loo in (False, True):
        out = r02.interpolated_templates(truth[SEEN], SEEN, F, P, loo)
        for c in UNSEEN:
            assert np.corrcoef(out[c, 0], truth[c, 0])[0, 1] > 0.99


def test_templates_ignore_test_subjects_and_unseen_trials():
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(40), 2)
    x = rng.standard_normal((4, 80, 2, 9, 125))
    w = rng.standard_normal((2, 9))
    build = lambda x: r02.interpolated_templates(r02.projected_means(x, y, [0, 1, 2], SEEN, w, 2), SEEN, F, P, True)
    ref = build(x)
    x[3] = rng.standard_normal(x[3].shape)
    x[:, np.isin(y, UNSEEN)] = rng.standard_normal((4, 16, 2, 9, 125))
    np.testing.assert_array_equal(build(x), ref)
