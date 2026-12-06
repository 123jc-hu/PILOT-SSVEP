import numpy as np
import pytest
from scipy.io import loadmat

from scripts import wp1_feasibility
from ssvep1 import data
from ssvep1.fbcca import fbcca_scores
from ssvep1.models import stimulus_harmonics


def test_s2_trials_match_stimulus_labels():
    raw = loadmat(data.RAW / "benchmark/mat/S2.mat")["data"]
    x = raw.transpose(3, 2, 0, 1).reshape(240, 64, -1)[:, data.CH]
    cached, labels, freqs, phases = data.load(1.0)
    raw_freqs, raw_phases = data.stimulus_table()
    np.testing.assert_array_equal(cached[1], data.preprocess(x, 1.0))
    np.testing.assert_array_equal(labels, np.tile(np.arange(40), 6))
    np.testing.assert_array_equal(freqs, raw_freqs)
    np.testing.assert_array_equal(phases, raw_phases)
    predicted = fbcca_scores(cached[1].astype(np.float64), freqs).argmax(1)
    correct = (predicted == labels).reshape(6, 40).sum(axis=0)
    assert np.count_nonzero(correct > 3) >= 35


def test_folds_hold_out_each_subject_once():
    folds = data.folds()
    assert len(folds) == 10
    for _, train, test in folds:
        assert set(train).isdisjoint(test)
        assert sorted(train + test) == list(range(35))
    assert sorted(subject for _, _, test in folds for subject in test) == list(range(35))


def test_target_splits_match_benchmark_metadata():
    freqs, phases = data.stimulus_table()
    grid8 = data.target_split(freqs, "grid8")
    grid32 = data.target_split(freqs, "grid32")
    extrap = data.target_split(freqs, "extrap")
    np.testing.assert_array_equal(grid8, np.arange(16, 24))
    np.testing.assert_array_equal(grid32, np.r_[0:16, 24:40])
    np.testing.assert_array_equal(extrap, np.sort(np.argsort(freqs)[-10:]))
    np.testing.assert_allclose(np.sort(freqs[extrap]), np.arange(14.0, 16.0, 0.2))
    np.testing.assert_allclose(np.unique(phases[grid8]), np.pi * np.arange(4) / 2)
    np.testing.assert_allclose(np.unique(phases[grid32]), np.pi * np.arange(4) / 2)


def test_sc_rejects_training_targets_outside_seen_set(tmp_path):
    x = np.ones((4, 5, 9, 75), dtype=np.float32)
    labels = np.array([0, 0, 1, 2])
    seen = np.array([0, 1])
    freqs = np.array([8.0, 8.2, 8.4])
    with pytest.raises(AssertionError):
        wp1_feasibility.train_sc(x, labels, seen, freqs, np.zeros(3), "cpu", 1, tmp_path / "loss.csv")


def test_cir_fit_ignores_held_out_eeg():
    from ssvep1.cir import fit_cir

    rng = np.random.default_rng(8)
    y = np.tile(np.arange(4), 6)
    x = rng.standard_normal((3, len(y), 5, 9, 75), dtype=np.float32)
    train = [0, 1]
    seen = np.array([0, 2])
    freqs = np.array([8.0, 9.2, 10.4, 11.6])
    phases = np.arange(4) * np.pi / 2
    changed = x.copy()
    changed[2] *= 100
    changed[:, ~np.isin(y, seen)] *= 50

    w, r = fit_cir(x, y, train, seen, freqs, phases)
    changed_w, changed_r = fit_cir(changed, y, train, seen, freqs, phases)
    np.testing.assert_array_equal(changed_w, w)
    np.testing.assert_array_equal(changed_r, r)
    np.testing.assert_allclose(np.linalg.norm(w, axis=1), np.ones(x.shape[2]))


def test_sc_training_scale_ignores_held_out_eeg():
    x = np.arange(24, dtype=np.float32).reshape(3, 4, 1, 1, 2)
    y = np.array([0, 1, 0, 1])
    train = [0, 1]
    seen = np.array([0])
    changed = x.copy()
    changed[2] *= 100
    changed[:, y == 1] *= 50
    selected, labels, scale = wp1_feasibility.training_trials(x, y, train, seen)
    changed_selected, changed_labels, changed_scale = wp1_feasibility.training_trials(changed, y, train, seen)
    np.testing.assert_array_equal(selected.ravel(), [0, 1, 4, 5, 8, 9, 12, 13])
    np.testing.assert_array_equal(labels, np.zeros(4))
    np.testing.assert_array_equal(changed_selected, selected)
    np.testing.assert_array_equal(changed_labels, labels)
    assert changed_scale == scale == selected.std()


def test_stimulus_time_axis_starts_from_visual_latency():
    freqs = np.array([8.4, 9.4])
    phases = np.array([np.pi, 1.5 * np.pi])
    harmonics = stimulus_harmonics(freqs, phases, n=125, kernel=90, n_harm=5)
    expected = np.sin(2 * np.pi * freqs * 0.14 + phases)
    np.testing.assert_allclose(harmonics[:, 0, 89].numpy(), expected, atol=1e-7)
