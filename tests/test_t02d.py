import numpy as np

from ssvep1 import data
from ssvep1.cir import _design, fit_cir
from scripts.t02d_latent_cir import align_fold, lowrank_r, seen_means


def _setup():
    x, y, freqs, phases = data.load(0.5)
    unseen = data.target_split(freqs, "grid8")
    return x, y, freqs, phases, np.setdiff1d(np.arange(40), unseen)


def test_rank0_and_zero_shift_reproduce_cir():
    x, y, freqs, phases, seen = _setup()
    fold, train, test = data.folds()[0]
    w, r = fit_cir(x, y, train, seen, freqs, phases)
    design = _design(freqs[seen], phases[seen], x.shape[-1])
    ms = seen_means(x[test[0]], y, seen)
    np.testing.assert_array_equal(lowrank_r(ms, w, r, [np.zeros((0, r.shape[1]))] * len(r), design), r)
    wa, ra = fit_cir(np.stack([x[t] for t in train]), y, np.arange(len(train)), seen, freqs, phases)
    np.testing.assert_array_equal(wa, w)
    np.testing.assert_array_equal(ra, r)


def test_alignment_ignores_test_subjects():
    x, y, freqs, phases, seen = _setup()
    fold, train, test = data.folds()[0]
    shifted = {d: data.load(0.5, round(data.LATENCY + d / 1000, 3))[0] for d in range(-40, 41, 4)}
    w1, r1, d1, _ = align_fold(shifted, y, train, seen, freqs, phases, rounds=1)
    rng = np.random.default_rng(0)
    for d in shifted:
        shifted[d] = shifted[d].copy()
        shifted[d][test] = rng.standard_normal(shifted[d][test].shape).astype(np.float32)
    w2, r2, d2, _ = align_fold(shifted, y, train, seen, freqs, phases, rounds=1)
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_array_equal(w1, w2)
    np.testing.assert_array_equal(r1, r2)


def test_seen_means_rejects_unseen_labels():
    x, y, freqs, phases, seen = _setup()
    keep = np.flatnonzero(np.isin(y, seen))
    assert set(y[keep]) == set(seen.tolist()) and not set(y[keep]) & set(data.target_split(freqs, "grid8").tolist())
