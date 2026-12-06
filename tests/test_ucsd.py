import numpy as np
from scipy import signal
from scipy.io import loadmat

from ssvep1 import ucsd


def test_reorder_matches_readme_frequency():
    freqs, _ = ucsd.stimulus_table()
    x, y = ucsd.subject_trials(1)
    raw = loadmat(ucsd.RAW / "s1.mat")["eeg"]
    for c in (0, 5, 11):
        p = np.flatnonzero(np.isclose(ucsd.RAW_ORDER, freqs[c]))[0]
        for b in (0, 14):
            expected = signal.resample_poly(raw[p, :, :, b].astype(np.float64), 250, 256, axis=-1)
            np.testing.assert_allclose(x[b * 12 + c], expected)
            assert y[b * 12 + c] == c


def test_phase_rule():
    freqs, phases = ucsd.stimulus_table()
    np.testing.assert_allclose(phases[[0, 1, 2, 3, 4]], np.pi * np.array([0, 0.5, 1, 1.5, 0]))
    np.testing.assert_allclose(np.diff(freqs), 0.5)
