import numpy as np

from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts import t14_teacher_search as t14
from ssvep1 import data, ucsd
from ssvep1.fbcca import fbcca_scores


def _ucsd(window=0.5):
    ds = t10.load_dataset("UCSD", window)
    train = next(tr for _, tr, te in ds.folds if 0 in te)
    return ds, t10.fit_prior(ds, train)


def test_no_benchmark():
    assert "Benchmark" not in t14.DATASETS


def test_delta_zero_reproduces_dual_scores():
    ds, (w, r, basis) = _ucsd()
    order = ds.orders[0]
    x = ds.x[0][order]
    fb = fbcca_scores(x.astype(np.float64), ds.freqs)
    s, _ = t14.dual_scores_s([x], x, fb, w, r, basis, ds.freqs, ds.phases)
    np.testing.assert_array_equal(s, t07.dual_scores(x, fb, w, r, basis, ds.freqs, ds.phases))


def test_full_pipeline_delta_zero_matches_t10():
    """Δ = {0} 时，带搜索的五个方法与 T10 中不带搜索的版本逐试次一致（UCSD S1，0.7 s）。"""
    old = t14.DELTAS
    try:
        t14.DELTAS = (0,)
        t14.prepare_group("UCSD", 0.7)
        t14.PREDICTIONS = data.CACHE.parent / "results/t14_test"
        t14.run_subject(0)
        with np.load(t14.PREDICTIONS / "UCSD/tw0.7/S1.npz") as d:
            for new, ref in (("on_dual_s", "on_dual"), ("oacca_teacher_s", "oacca_teacher"), ("fuse_teacher_s", "fuse_teacher"),
                             ("oaeca_prior_s", "oaeca_prior"), ("fuse_prior_s", "fuse_prior")):
                np.testing.assert_array_equal(d[new], d[ref], err_msg=new)
    finally:
        t14.DELTAS = old


def test_search_max_and_pick():
    a = np.array([[0.1, 0.5, 0.2]])
    b = np.array([[0.4, 0.3, 0.9]])
    stacked = np.stack([a, b])
    best = stacked.max(0)
    np.testing.assert_array_equal(best, [[0.4, 0.5, 0.9]])
    pick = stacked[:, np.arange(1), best.argmax(1)].argmax(0)
    assert pick[0] == 1   # 预测类 2 的最高分来自第 2 个平移


def test_shift_is_one_sample():
    for name, onset in (("UCSD", ucsd.ONSET), ("BETA", data.ONSET), ("Wearable", data.ONSET)):
        starts = [round((onset + t14.shifted_latency(name, d)) * data.FS) for d in t14.DELTAS]
        assert np.diff(starts).tolist() == [1, 1], (name, starts)


def test_causal():
    ds, (w, r, basis) = _ucsd()
    xs = [t14.load_shift("UCSD", 0.5, d)[0][ds.orders[0][:40]] for d in t14.DELTAS]
    fb = fbcca_scores(xs[1].astype(np.float64), ds.freqs)
    a, _ = t14.dual_scores_s(xs, xs[1], fb, w, r, basis, ds.freqs, ds.phases)
    rng = np.random.default_rng(2)
    noisy = [x.copy() for x in xs]
    for x in noisy:
        x[26:] = rng.standard_normal(x[26:].shape).astype(np.float32)
    fb2 = fbcca_scores(noisy[1].astype(np.float64), ds.freqs)
    b, _ = t14.dual_scores_s(noisy, noisy[1], fb2, w, r, basis, ds.freqs, ds.phases)
    np.testing.assert_array_equal(a[:26].argmax(1), b[:26].argmax(1))
