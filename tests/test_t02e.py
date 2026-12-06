import numpy as np

from ssvep1 import data
from ssvep1.cir import cir_scores, fit_cir
from scripts.t02e_unlabeled_spatial import subspace_scores, templates, tta


def test_subspace_dim1_equals_abs_cir_bands():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 5, 9, 125))
    f, p = data.stimulus_table()
    w = rng.standard_normal((5, 9))
    w /= np.linalg.norm(w, axis=-1, keepdims=True)
    r = rng.standard_normal((5, 900))
    _, ref = cir_scores(x, w, r, f, p, return_bands=True)
    _, bands = subspace_scores(x, w[:, :, None], templates(r, f, p, 125), return_bands=True)
    weights = np.arange(1, 6) ** -1.25 + 0.25
    np.testing.assert_allclose(bands, np.abs(ref) / weights[None, :, None], atol=1e-6)


def test_tta_ignores_trial_order():
    x, y, freqs, phases = data.load(0.5)
    seen = np.setdiff1d(np.arange(40), data.target_split(freqs, "grid8"))
    fold, train, test = data.folds()[0]
    w, r = fit_cir(x, y, train, seen, freqs, phases)
    xs = x[test[0]]
    perm = np.random.default_rng(1).permutation(len(xs))
    a = tta(xs, w, r, freqs, phases)[-1][0]
    b = tta(xs[perm], w, r, freqs, phases)[-1][0]
    np.testing.assert_allclose(a, b, atol=1e-8)
