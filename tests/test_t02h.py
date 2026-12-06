import numpy as np

from ssvep1 import data
from ssvep1.cir import _design, fit_cir
from ssvep1.fbcca import fbcca_scores
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.t02f_online_tta import presentation_order
from scripts.t02h_reliable_pseudolabel import online, reliability


def test_reliability_values():
    s = np.array([[0.0, 1.0, 3.0, 6.0], [2.0, 2.0, 2.0, 2.0]])
    d = reliability(s)
    np.testing.assert_allclose(d[0], (6 - 3) / (0 + 1 + 3 + 6))
    assert d[1] == 0  # 得分全相同：可靠度为 0，模型与 FBCCA 平局时取模型


def test_dual_online_is_causal():
    x, y, freqs, phases = data.load(0.5)
    seen = np.setdiff1d(np.arange(40), data.target_split(freqs, "grid8"))
    fold, train, test = data.folds()[0]
    w, r = fit_cir(x, y, train, seen, freqs, phases)
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[t], y, seen) for t in train], w, r, design, ridge_factor(design), 3)
    xs = x[test[0]][presentation_order()[:40]]
    a = online(xs, fbcca_scores(xs.astype(np.float64), freqs), w, r, basis, freqs, phases)
    noisy = xs.copy()
    noisy[25:] = np.random.default_rng(0).standard_normal(noisy[25:].shape).astype(np.float32)
    b = online(noisy, fbcca_scores(noisy.astype(np.float64), freqs), w, r, basis, freqs, phases)
    for k in a:
        np.testing.assert_array_equal(a[k][:25], b[k][:25])
