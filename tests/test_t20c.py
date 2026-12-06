import numpy as np

from scripts import t10_window_curve as t10
from scripts import t20_group_c as c
from ssvep1 import data, models


def test_onset_aware_zero_before_onset_only():
    f, p = data.stimulus_table()
    a = c._ORIGINAL_HARMONICS(f[:3], p[:3], 125, 90, 5).numpy()
    b = c.onset_aware_harmonics(f[:3], p[:3], 125, 90, 5).numpy()
    t = models.LATENCY + (np.arange(125 + 89) - 89) / models.FS
    assert np.all(b[..., t < 0] == 0) and (t < 0).sum() > 0
    np.testing.assert_array_equal(a[..., t >= 0], b[..., t >= 0])


def test_extrap_split_is_highest_frequencies():
    for name, k in (("Benchmark", 10), ("UCSD", 3)):
        ds = t10.load_dataset(name, 0.5)
        u = c.extrap_unseen(ds)
        assert len(u) == k and ds.freqs[u].min() > ds.freqs[np.setdiff1d(np.arange(len(ds.freqs)), u)].max()
