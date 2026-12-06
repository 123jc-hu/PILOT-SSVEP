import inspect

import numpy as np

from ssvep1 import data
from ssvep1.cir import _design, fit_cir
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.t02f_online_tta import T02B, online, presentation_order, tta_noprior


def test_online_is_causal():
    x, y, freqs, phases = data.load(0.5)
    seen = np.setdiff1d(np.arange(40), data.target_split(freqs, "grid8"))
    fold, train, test = data.folds()[0]
    w, r = fit_cir(x, y, train, seen, freqs, phases)
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[t], y, seen) for t in train], w, r, design, ridge_factor(design), 3)
    with np.load(T02B / f"fold{fold}.npz") as ref:
        fb = ref["fbcca"][:len(y)]
    order = presentation_order()[:60]
    xs, fbs = x[test[0]][order], fb[order]
    a = online(xs, fbs, w, r, basis, freqs, phases)
    cut = 35
    noisy, noisy_fb = xs.copy(), fbs.copy()
    rng = np.random.default_rng(0)
    noisy[cut:] = rng.standard_normal(noisy[cut:].shape).astype(np.float32)
    noisy_fb[cut:] = rng.standard_normal(noisy_fb[cut:].shape)
    b = online(noisy, noisy_fb, w, r, basis, freqs, phases)
    for k in a:
        np.testing.assert_array_equal(a[k][:cut], b[k][:cut])


def test_noprior_takes_only_test_eeg_and_fbcca():
    assert list(inspect.signature(tta_noprior).parameters) == ["x", "fbcca", "freqs", "phases", "rounds"]
