import inspect

import numpy as np
import pytest

from scripts import t10_window_curve as t10
from scripts import t20_group_b as b


@pytest.fixture(scope="module", autouse=True)
def data():
    b.DATA["Wearable"] = t10.load_dataset("Wearable", 0.5)
    b.DATA["Benchmark"] = t10.load_dataset("Benchmark", 0.5)


def test_b2_streams_own_trials_without_replacement():
    ds = b.DATA["Benchmark"]
    for setting in b.B2_SETTINGS:
        o = b.b2_stream("Benchmark", 0, setting, 0)
        assert abs(len(o) - 0.6 * len(ds.y)) <= len(ds.freqs) and len(set(o)) == len(o) and o.max() < len(ds.y)
        assert np.array_equal(o, b.b2_stream("Benchmark", 0, setting, 0))


def test_b2_unseen_quarter_ratio():
    ds = b.DATA["Wearable"]
    rates = []
    for seed in range(10):
        o = b.b2_stream("Wearable", 3, "unseen_quarter", seed)
        u = np.isin(ds.y[o], ds.unseen)
        rates.append((u.sum() / len(ds.unseen)) / ((~u).sum() / (12 - len(ds.unseen))))
    assert abs(np.mean(rates) - 0.25) < 0.03


def test_noisy_label_accuracy():
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(40), 500)
    for q in b.Q_GRID:
        lab = b.noisy_labels(y, q, rng, 40)
        assert abs((lab == y).mean() - q) < 0.02
        assert np.all((lab == y) | (lab != y))


def test_true_labels_only_build_inputs():
    src = inspect.getsource(b.b3_job)
    calls = [ln for ln in src.splitlines() if "score_stream(" in ln]
    assert calls and all("ds.y" not in ln for ln in calls)
