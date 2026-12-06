import numpy as np

from scripts import t13_prior_upgrade as t13
from ssvep1 import data
from ssvep1.cir import cir_scores, fit_cir


def _setup():
    x, y, f, p = data.load(0.5)
    unseen = data.target_split(f, "grid8")
    seen = np.setdiff1d(np.arange(40), unseen)
    fold, train, test = data.folds()[0]
    return x, y, f, p, seen, unseen, train, test


def test_k1_equals_cir():
    x, y, f, p, seen, unseen, train, test = _setup()
    comps = t13.fit_cir_k(x, y, train, seen, f, p, 1)
    w, r = fit_cir(x, y, train, seen, f, p)
    xs = x[test[0]]
    np.testing.assert_allclose(t13.score_cir_k(xs, comps, f, p), cir_scores(xs, w, r, f, p), atol=1e-10)


def test_models_ignore_test_subjects_and_unseen_trials():
    x, y, f, p, seen, unseen, train, test = _setup()
    a = t13.fit_all(x, y, train, seen, f, p)
    alt = x.copy()
    rng = np.random.default_rng(0)
    alt[test] = rng.standard_normal(alt[test].shape).astype(x.dtype)
    alt[:, np.isin(y, unseen)] = rng.standard_normal(alt[:, np.isin(y, unseen)].shape).astype(x.dtype)
    b = t13.fit_all(alt, y, train, seen, f, p)
    np.testing.assert_array_equal(a["templates"], b["templates"])
    np.testing.assert_array_equal(a["P2_gen_etrca"][0], b["P2_gen_etrca"][0])
    for u, v in zip(a["P3_gen_tdca"], b["P3_gen_tdca"]):
        np.testing.assert_array_equal(u, v)
    for (w1, r1), (w2, r2) in zip(a["P1_cir_k3"], b["P1_cir_k3"]):
        np.testing.assert_array_equal(w1, w2)
