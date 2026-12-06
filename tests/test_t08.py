import numpy as np

from scripts import t06_ucsd as t06
from scripts import t07_prior_oaeca as t07
from ssvep1 import oacca
from ssvep1.fbcca import fbcca_scores


def test_oacca_without_teacher_matches_saved_t06():
    x, y, f, p = t06.load_trials()
    trials = oacca.prepare_trials(x[0], f, p)
    with np.load(t06.PREDICTIONS / "S1.npz") as ref:
        np.testing.assert_array_equal(oacca.score_stream(trials, t06.presentation_order(0)).argmax(1),
                                      ref["oacca_original"][0])


def test_oacca_teacher_is_causal():
    x, y, f, p = t06.load_trials()
    w, r, basis = t06.fit_prior(x, y, f, p, t06.subject_folds()[0][1])
    stream = x[0][t06.presentation_order(0)[:40]]

    def predict(s):
        fb = fbcca_scores(s.astype(np.float64), f)
        teacher = t07.dual_scores(s, fb, w, r, basis, f, p).argmax(1)
        return oacca.score_stream(oacca.prepare_trials(s, f, p), np.arange(len(s)), teacher=teacher).argmax(1)

    noisy = stream.copy()
    noisy[26:] = np.random.default_rng(4).standard_normal(noisy[26:].shape).astype(np.float32)
    np.testing.assert_array_equal(predict(stream)[:26], predict(noisy)[:26])
