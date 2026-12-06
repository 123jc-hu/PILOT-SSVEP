"""E01：eldBETA 的标签与频率、缓存、划分、先验不泄漏。"""

import numpy as np

from scripts import e01_eldbeta as e01
from ssvep1 import data, eldbeta


def test_labels_frequencies_and_cache():
    raw, f, p, ch = eldbeta.subject_raw(1)
    x, y, cf, cp = eldbeta.load(0.5)
    np.testing.assert_array_equal(cf, f)
    np.testing.assert_array_equal(cp, p)
    np.testing.assert_array_equal(y, np.tile(np.arange(9), 7))
    np.testing.assert_allclose(np.sort(f[e01.UNSEEN]), [8.5, 10.0, 11.5])
    np.testing.assert_allclose(np.sort(f[e01.SEEN]), [8.0, 9.0, 9.5, 10.5, 11.0, 12.0])
    assert [ch[i] for i in data.CH] == eldbeta.CH_NAMES
    np.testing.assert_allclose(x[0], data.preprocess(raw[:, data.CH], 0.5), atol=1e-5)


def test_folds():
    tested = []
    for _, train, test in eldbeta.folds():
        assert not set(train) & set(test) and len(train) + len(test) == 100
        tested += test
    assert sorted(tested) == list(range(100))


def test_prior_ignores_test_subjects_and_unseen_trials():
    x, y, f, p = eldbeta.load(0.3)
    x = x[:12].copy()
    train, test = list(range(10)), [10, 11]
    ref = e01.fit_prior(x, y, f, p, train)
    rng = np.random.default_rng(0)
    x[test] = rng.standard_normal(x[test].shape)
    unseen = np.isin(y, e01.UNSEEN)
    x[:, unseen] = rng.standard_normal(x[:, unseen].shape)
    out = e01.fit_prior(x, y, f, p, train)
    for a, b in zip(ref[:2], out[:2]):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(ref[2], out[2]):
        np.testing.assert_array_equal(a, b)


def test_otdca_survives_gesdd_failure():
    """eldBETA S17、1.0 s、第 4 种顺序：solve_lsframe 中的 P 是正交阵的常数倍，SciPy 的 gesdd 不收敛（E01 首次运行时崩溃）。"""
    from ssvep1.online_ls import run_stream
    x, y, f, p = eldbeta.load(1.0)
    order = eldbeta.presentation_order(4)
    stream = np.ascontiguousarray(x[16].transpose(0, 1, 3, 2)[order])
    scores = run_stream("otdca", stream, y[order], f, p, data.FS, e01.FB, np.random.default_rng([4, 16, 4, 10, 0]))[0]
    assert np.isfinite(scores).all()
