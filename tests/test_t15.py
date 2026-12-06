import numpy as np
import pytest

from scripts import t11_dynamic_stopping as t11
from scripts import t15_wearable_stopping as t15


def test_theta_comes_only_from_paired_dataset():
    shape = (len(t15.METHODS), len(t11.THETA), 4, 5)
    tables = {n: np.zeros(shape) for n in t15.DATASETS}
    tables["UCSD"][:, 5, :, 0] = 50          # 配对集已见 ITR 在 θ 索引 5 最高
    tables["Wearable"][:, 2, :, 0] = 99      # 目标集自己的最高点不能被选中
    np.testing.assert_array_equal(t15.select_theta("Wearable", "UCSD", tables), 5)
    with pytest.raises(AssertionError):
        t15.select_theta("Wearable", "Wearable", tables)


def test_seen_itr_ignores_unseen_trials():
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(12), (2, 10))
    unseen = np.array([1, 4, 7, 10])
    pred = rng.integers(0, 12, size=(1, 2, *y.shape))
    stop = rng.choice(t11.WINDOWS, size=pred.shape)
    base = t15.metrics(pred, stop, y, unseen)
    mask = np.isin(y, unseen)
    pred2, stop2 = pred.copy(), stop.copy()
    pred2[..., mask] = (pred2[..., mask] + 1) % 12
    stop2[..., mask] = 1.0
    other = t15.metrics(pred2, stop2, y, unseen)
    np.testing.assert_allclose(other[..., 0], base[..., 0])
    assert not np.allclose(other[..., 3], base[..., 3])
