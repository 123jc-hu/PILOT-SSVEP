import numpy as np
from scipy.io import loadmat

from ssvep1 import ucsd, wearable


def test_dry_index_has_higher_impedance():
    imp = loadmat(wearable.RAW / "Impedance.mat")
    imp = imp[[k for k in imp if not k.startswith("__")][0]]          # (8, 10, 2, 102)
    assert np.median(imp[:, :, wearable.ELECTRODES["dry"]]) > 5 * np.median(imp[:, :, wearable.ELECTRODES["wet"]])


def test_target_reorder_matches_stimulation_table():
    freqs, _ = ucsd.stimulus_table()
    x, y = wearable.subject_trials(1, "wet")
    raw = loadmat(wearable.RAW / "S001.mat")["data"][:, :, wearable.ELECTRODES["wet"]]
    for c in (0, 5, 11):
        p = np.flatnonzero(np.isclose(ucsd.RAW_ORDER, freqs[c]))[0]   # stimulation_information.pdf 与 UCSD 顺序相同
        for b in (0, 9):
            np.testing.assert_array_equal(x[b * 12 + c], raw[:, :, b, p])
            assert y[b * 12 + c] == c
