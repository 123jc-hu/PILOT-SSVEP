import numpy as np
import pytest

from scripts import t07_prior_oaeca as t07
from scripts import t10_window_curve as t10
from scripts import t20_group_a as t20
from ssvep1.fbcca import fbcca_scores


@pytest.mark.parametrize("name", ["Benchmark", "UCSD", "Wearable"])
def test_seen_fit_reproduces_t10(name):
    ds = t10.load_dataset(name, 0.5)
    train = ds.folds[0][1]
    seen = np.setdiff1d(np.arange(len(ds.freqs)), ds.unseen)
    a, b = t20.fit_prior_targets(ds, train, seen), t10.fit_prior(ds, train)
    for u, v in zip(a[:2], b[:2]):
        np.testing.assert_allclose(u, v, rtol=1e-6, atol=1e-9)


def test_all_target_fit_uses_unseen(monkeypatch):
    ds = t10.load_dataset("UCSD", 0.5)
    used = {}
    real = t20.fit_cir

    def spy(x, y, train, targets, *a, **k):
        used["targets"] = np.asarray(targets)
        used["labels"] = np.unique(y)
        return real(x, y, train, targets, *a, **k)

    monkeypatch.setattr(t20, "fit_cir", spy)
    t20.fit_prior_targets(ds, ds.folds[0][1], np.arange(12))
    assert set(ds.unseen) <= set(used["targets"]) and set(ds.unseen) <= set(used["labels"])
    t20.fit_prior_targets(ds, ds.folds[0][1], np.setdiff1d(np.arange(12), ds.unseen))
    assert not set(ds.unseen) & set(used["labels"])


def test_choice_logging_keeps_scores():
    ds = t10.load_dataset("UCSD", 0.5)
    prior = t10.fit_prior(ds, ds.folds[0][1])
    x, order = ds.x[0], ds.orders[0][:40]
    fb = fbcca_scores(x.astype(np.float64), ds.freqs)
    a = t07.dual_scores(x[order], fb[order], *prior, ds.freqs, ds.phases)
    b, log = t20.dual_with_choice(x[order], fb[order], *prior, ds.freqs, ds.phases)
    np.testing.assert_array_equal(a, b)
    assert [n for n, _, _ in log] == [10, 20, 30]
