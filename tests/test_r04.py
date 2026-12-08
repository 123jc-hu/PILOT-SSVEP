import numpy as np

from scripts import r04_closed_set as r04
from scripts import t12_stage_b as t12


def toy(seed, noise_unseen=None):
    """4 名被试 × 3 block × 6 目标；noise_unseen 给出时，把未见目标的试次换成另一组噪声。"""
    rng = np.random.default_rng(seed)
    y, unseen = np.tile(np.arange(6), 3), np.array([1, 4])
    x, wide = rng.standard_normal((4, 18, 5, 8, 125)), rng.standard_normal((4, 18, 8, 125))
    if noise_unseen is not None:
        other, k = np.random.default_rng(noise_unseen), np.isin(y, unseen)
        x[:, k], wide[:, k] = other.standard_normal(x[:, k].shape), other.standard_normal(wide[:, k].shape)
    ds = r04.Closed(x, y, 9.25 + np.arange(6) * 0.5, np.setdiff1d(np.arange(6), unseen), unseen, None, None)
    return ds, wide


def test_unseen_source_trials_never_used():
    out = []
    for noise in (None, 7):
        ds, wide = toy(0, noise)
        tr = t12.cssft_transfer_subject(ds, [0, 1, 2], squared=False)
        out.append((r04.transferred(wide, ds, [0, 1, 2]), tr,
                    t12.cssft_filters(t12.class_means(ds.bands[tr], ds.labels, ds.seen, 3), ds.freqs, ds.seen)[0]))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]
    np.testing.assert_array_equal(out[0][2], out[1][2])


def test_sum_fusion_leaves_fbcca_on_unseen():
    ds, _ = toy(1)
    filt = t12.cssft_filters(t12.class_means(ds.bands[0], ds.labels, ds.seen, 3), ds.freqs, ds.seen)
    s = t12.cssft_scores(ds.bands[3], ds.freqs, ds.seen, filt, squared=False)
    fb = t12.fbcca_scores(ds.bands[3], ds.freqs)
    np.testing.assert_allclose(s[:, ds.unseen], fb[:, ds.unseen])
    assert not np.allclose(s[:, ds.seen], fb[:, ds.seen])
