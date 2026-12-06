import numpy as np
import pytest

from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts import t16_supplement as t16
from ssvep1 import cir as cirmod
from ssvep1 import data
from ssvep1.cir import _design


@pytest.fixture(autouse=True)
def restore_params():
    yield
    t16.apply_params(t16.DEFAULT)


def test_splits_disjoint_and_sized():
    f = data.stimulus_table()[0]
    g8, g20, g32 = (t16.unseen_set(s, f) for s in ("grid8", "grid20", "grid32"))
    assert len(set(g20)) == 20 and len(set(g32)) == 32
    np.testing.assert_array_equal(np.sort(np.concatenate([g8, g32])), np.arange(40))
    # 图 7(g) 为棋盘格：相邻两行的奇偶性交替
    assert all((i // 8 + i % 8) % 2 == 1 for i in g20)


def test_unseen_targets_never_fitted(monkeypatch):
    ds = t10.load_dataset("Benchmark", 0.5)
    ds = ds._replace(unseen=t16.GRID20)
    seen_used = {}
    real = t16.fit_cir

    def spy(x, y, train, seen, *args, **kw):
        seen_used["seen"] = np.asarray(seen)
        return real(x, y, train, seen, *args, **kw)

    monkeypatch.setattr(t16, "fit_cir", spy)
    train = next(train for _, train, test in ds.folds if 0 in test)
    t16.fit_prior(ds, train[:4], 3)
    assert not set(seen_used["seen"]) & set(t16.GRID20)
    assert len(seen_used["seen"]) == 20


def test_source_subset():
    ds = t10.load_dataset("BETA", 0.5)
    for fold, train, test in ds.folds:
        for k in (5, 10, 20):
            cfg = dict(t16.DEFAULT, dataset="BETA", n_source=k, draw=1)
            a, b = t16.source_subjects(cfg, fold, train), t16.source_subjects(cfg, fold, train)
            np.testing.assert_array_equal(a, b)
            assert len(set(a)) == k and set(a) <= set(train) and not set(a) & set(test)
    cfg0, cfg1 = (dict(t16.DEFAULT, dataset="BETA", n_source=5, draw=d) for d in (0, 1))
    fold, train, _ = ds.folds[0]
    assert not np.array_equal(t16.source_subjects(cfg0, fold, train), t16.source_subjects(cfg1, fold, train))


def test_params_take_effect():
    f, p = data.stimulus_table()
    t16.apply_params(dict(t16.DEFAULT, kernel=60))
    assert _design(f[:2], p[:2], 125).shape[-1] == 2 * cirmod.N_HARM * 60
    ds = t10.load_dataset("Benchmark", 0.5)
    train = next(train for _, train, test in ds.folds if 0 in test)
    t16.apply_params(t16.DEFAULT)
    w, r, basis = t16.fit_prior(ds, train, 5)
    assert all(len(u) == 5 for u in basis)
    w, r, basis = t16.fit_prior(ds, train, 3)
    x, order = ds.x[0], ds.orders[0]
    from ssvep1.fbcca import fbcca_scores
    fb = fbcca_scores(x.astype(np.float64), ds.freqs)
    s10 = t07.dual_scores(x[order], fb[order], w, r, basis, ds.freqs, ds.phases)
    t16.apply_params(dict(t16.DEFAULT, every=5))
    assert t02h.EVERY == 5
    s5 = t07.dual_scores(x[order], fb[order], w, r, basis, ds.freqs, ds.phases)
    np.testing.assert_array_equal(s5[:5], s10[:5])
    assert not np.allclose(s5[5:10], s10[5:10])


@pytest.mark.parametrize("name", ["Benchmark", "BETA"])
def test_default_matches_t10(name):
    ds = t10.load_dataset(name, 0.5)
    train = next(train for _, train, test in ds.folds if 0 in test)
    actual = t16.predict(ds, 0, t16.fit_prior(ds, train, 3))
    reference = t10.saved_predictions(name, 1)
    for key in ("orders", "y") + t16.NEW:
        np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)
