import numpy as np

from scripts import t06_ucsd as t06
from scripts import t07_prior_oaeca as t07
from ssvep1 import oaeca
from ssvep1.fbcca import fbcca_scores


def _ucsd_subject():
    x, y, f, p = t06.load_trials()
    w, r, basis = t06.fit_prior(x, y, f, p, t06.subject_folds()[0][1])
    return x[0], f, p, (w, r, basis), t06.presentation_order(0)


def test_dual_scores_match_t02h_predictions():
    xs, f, p, (w, r, basis), order = _ucsd_subject()
    x, fb = xs[order], fbcca_scores(xs[order].astype(np.float64), f)
    scores = t07.dual_scores(x, fb, w, r, basis, f, p)
    np.testing.assert_array_equal(scores.argmax(1), t07.t02h.online(x, fb, w, r, basis, f, p)["on_dual"])


def test_oaeca_without_baseline_matches_saved_t06():
    xs, f, p, _, order = _ucsd_subject()
    trials = oaeca.prepare_trials(xs, f, p, t06.N_NEIG)
    with np.load(t06.PREDICTIONS / "S1.npz") as ref:
        np.testing.assert_array_equal(oaeca.score_stream(trials, order).argmax(1), ref["oaeca_m"][0])


def test_fuse_prior_is_causal():
    xs, f, p, (w, r, basis), order = _ucsd_subject()
    order = order[:40]

    def predict(x):
        fb = fbcca_scores(x.astype(np.float64), f)
        dual = t07.dual_scores(x, fb, w, r, basis, f, p)
        trials = oaeca.prepare_trials(x, f, p, t06.N_NEIG)
        prior = oaeca.score_stream(trials, np.arange(len(x)), baseline=dual)
        return (t07.zscore(dual) + t07.zscore(prior)).argmax(1)

    x = xs[order]
    noisy = x.copy()
    noisy[26:] = np.random.default_rng(3).standard_normal(noisy[26:].shape).astype(np.float32)
    np.testing.assert_array_equal(predict(x)[:26], predict(noisy)[:26])


def test_zscore_fusion_invariant_to_affine_rescaling():
    rng = np.random.default_rng(5)
    a, b = rng.standard_normal((6, 12)), rng.standard_normal((6, 12))
    fused = (t07.zscore(a) + t07.zscore(b)).argmax(1)
    np.testing.assert_array_equal((t07.zscore(3 * a + 7) + t07.zscore(0.2 * b - 1)).argmax(1), fused)
