import numpy as np

from scripts import t07_prior_oaeca as t07
from scripts import t09_wearable as t09
from ssvep1 import oaeca, wearable
from ssvep1.fbcca import fbcca_scores


def test_folds_partition_subjects():
    tested = sorted(s for _, _, te in t09.folds() for s in te)
    assert tested == list(range(wearable.N_SUBJECTS))
    for _, tr, te in t09.folds():
        assert not set(tr) & set(te) and len(tr) + len(te) == wearable.N_SUBJECTS


def test_prior_ignores_test_subjects_and_unseen_trials():
    x, y, f, p = wearable.load(0.5, "wet")
    k, train, test = t09.folds()[0]
    a = t09.fit_prior(x, y, f, p, train)
    altered = x.copy()
    rng = np.random.default_rng(2)
    altered[test] = rng.standard_normal(altered[test].shape).astype(x.dtype)
    unseen_trials = np.isin(y, t09.UNSEEN)
    altered[:, unseen_trials] = rng.standard_normal(altered[:, unseen_trials].shape).astype(x.dtype)
    b = t09.fit_prior(altered, y, f, p, train)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_fuse_prior_is_causal():
    x, y, f, p = wearable.load(0.5, "wet")
    k, train, test = t09.folds()[0]
    w, r, basis = t09.fit_prior(x, y, f, p, train)
    stream = x[test[0]][t09.presentation_order(0)[:40]]

    def predict(s):
        fb = fbcca_scores(s.astype(np.float64), f)
        dual = t07.dual_scores(s, fb, w, r, basis, f, p)
        prior = oaeca.score_stream(oaeca.prepare_trials(s, f, p, t09.N_NEIG), np.arange(len(s)), baseline=dual)
        return (t07.zscore(dual) + t07.zscore(prior)).argmax(1)

    noisy = stream.copy()
    noisy[26:] = np.random.default_rng(6).standard_normal(noisy[26:].shape).astype(np.float32)
    np.testing.assert_array_equal(predict(stream)[:26], predict(noisy)[:26])
