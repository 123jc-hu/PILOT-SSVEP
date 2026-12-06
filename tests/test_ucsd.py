import numpy as np
from scipy.io import loadmat

from ssvep1 import ucsd


def test_reorder_matches_readme_frequency():
    freqs, _ = ucsd.stimulus_table()
    x, y = ucsd.subject_trials(1)
    raw = loadmat(ucsd.RAW / "s1.mat")["eeg"]
    for c in (0, 5, 11):
        p = np.flatnonzero(np.isclose(ucsd.RAW_ORDER, freqs[c]))[0]
        for b in (0, 14):
            np.testing.assert_array_equal(x[b * 12 + c], raw[p, :, :, b])
            assert y[b * 12 + c] == c


def test_phase_rule():
    freqs, phases = ucsd.stimulus_table()
    np.testing.assert_allclose(phases[[0, 1, 2, 3, 4]], np.pi * np.array([0, 0.5, 1, 1.5, 0]))
    np.testing.assert_allclose(np.diff(freqs), 0.5)


def test_features_ignore_samples_after_decision(monkeypatch):
    """决策时刻之后的原始采样任意改动，T11 各检查点的特征必须逐点不变。"""
    rng = np.random.default_rng(0)
    raw = 1000 + 20 * rng.standard_normal((12, 8, 1114, 15))
    for tw in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        cut = ucsd.ONSET + ucsd.LATENCY + tw
        altered = raw.copy()
        altered[:, :, np.arange(1114) / ucsd.RAW_FS >= cut] += 500
        out = []
        for eeg in (raw, altered):
            monkeypatch.setattr(ucsd, "loadmat", lambda _, eeg=eeg: {"eeg": eeg})
            out.append(ucsd.preprocess(ucsd.subject_trials(1)[0], tw))
        assert out[0].shape[-1] == round(tw * 250)
        np.testing.assert_array_equal(out[0], out[1], err_msg=str(tw))
