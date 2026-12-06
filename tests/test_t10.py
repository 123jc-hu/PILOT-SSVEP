import numpy as np
import pytest

from scripts import t10_window_curve as t10
from ssvep1.cir import KERNEL, cir_scores


@pytest.mark.parametrize("name", t10.DATASETS)
def test_saved_predictions_match(name):
    checked = t10.check_subject(name)
    expected = set(t10.METHODS)
    if name == "Wearable":
        expected.remove("fuse_teacher")  # 用户确认该方法没有 T09 归档。
    assert set(checked) == expected


def test_window_samples():
    assert t10.load_dataset("Benchmark", 0.3).x.shape[-1] == 75
    assert t10.load_dataset("Benchmark", 1.0).x.shape[-1] == 250


def test_cir_shorter_than_kernel():
    ds = t10.load_dataset("Benchmark", 0.3)
    _, train, test = ds.folds[0]
    w, r, _ = t10.fit_prior(ds, train)
    assert KERNEL > ds.x.shape[-1]
    assert np.isfinite(w).all() and np.isfinite(r).all()
    scores = cir_scores(ds.x[test[0]], w, r, ds.freqs, ds.phases)
    assert scores.shape == (len(ds.y), len(ds.freqs))
    assert np.isfinite(scores).all()
