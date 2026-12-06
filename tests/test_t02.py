import math

import numpy as np
import pytest
import torch
from scipy import signal
from scipy.io import loadmat

from scripts.wp1_feasibility import train_sc, training_trials
from ssvep1 import data
from ssvep1.models import SCNet, stimulus_harmonics


def test_latency_cache_preserves_t01_and_moves_three_samples():
    raw = loadmat(data.RAW / "benchmark/mat/S2.mat")["data"]
    trial = raw[data.CH, :, 16, 0]
    t01_path = data.CACHE / "benchmark_tw0.5_norm5.npz"
    assert data.cache_path(0.5, latency=0.14) == t01_path
    assert data.cache_path(0.5, latency=0.152) != t01_path
    with np.load(t01_path) as saved:
        np.testing.assert_array_equal(data.preprocess(trial, 0.5, latency=0.14), saved["x"][1, 16])

    cut = trial[:, 163:288]
    padded = np.pad(cut - cut.mean(axis=-1, keepdims=True), ((0, 0), (125, 125)), mode="symmetric")
    notched = signal.filtfilt(*data.NOTCH, padded, padlen=6)
    broadband = signal.filtfilt(*data.BUTTERWORTH, notched, padlen=18)[:, 125:-125]
    shifted = np.stack([
        signal.filtfilt(b, a, broadband, padlen=3 * (len(b) - 1)) for b, a in data.BANK
    ]).astype(np.float32)
    np.testing.assert_array_equal(data.preprocess(trial, 0.5, latency=0.152), shifted)


def test_d1_fixed_weights_survive_training(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((6, 5, 9, 75), dtype=np.float32)
    y = np.tile([0, 1], 3)
    model = train_sc(x, y, np.arange(2), np.array([8.4, 9.4]), np.zeros(2), "cpu", 7,
                     tmp_path / "loss.csv", n_latent=1, train_band_weights=False)
    expected = torch.from_numpy((np.arange(1, 6) ** -1.25 + 0.25).astype(np.float32))
    assert torch.equal(torch.nn.functional.softplus(model.band_w), expected)
    assert not model.band_w.requires_grad
    assert model.log_scale.requires_grad and not math.isclose(model.log_scale.item(), math.log(20), abs_tol=1e-6)


def test_variants_keep_candidate_shape_and_default_parameter_layout():
    shapes = {name: tuple(p.shape) for name, p in SCNet().named_parameters()}
    assert shapes == {"spatial": (5, 8, 9), "band_w": (5,), "log_scale": (), "stim.weight": (40, 10, 90)}
    x = torch.randn(2, 5, 9, 75)
    refs = stimulus_harmonics(np.array([8.4, 9.4, 10.4]), np.zeros(3), 75, 90, 5)
    with torch.no_grad():
        for options in ({"n_latent": 1}, {"n_latent": 32}, {"nonlinear_stimulus": True}):
            model = SCNet(**options).eval()
            assert model(x, refs).shape == (2, 3)
            assert model.encode_stim(refs).shape == (3, 5, options.get("n_latent", 8), 75)
    stim = SCNet(nonlinear_stimulus=True).stim
    assert (stim[0].in_channels, stim[0].out_channels, stim[0].kernel_size) == (10, 64, (90,))
    assert isinstance(stim[1], torch.nn.GELU)
    assert (stim[2].in_channels, stim[2].out_channels, stim[2].kernel_size) == (64, 40, (1,))


def test_variants_train_only_on_intended_classes(tmp_path):
    from scripts.t02_mechanism import RUNS, VARIANTS, training_split

    freqs, phases = data.stimulus_table()
    y = np.tile(np.arange(40), 2)
    x = np.broadcast_to(y[None, :, None, None, None], (3, len(y), 5, 9, 75))
    for runs in RUNS.values():
        for _, split, variants, _ in runs:
            seen, unseen = training_split(freqs, split)
            expected = {
                "closed": np.arange(40),
                "grid8": np.r_[0:16, 24:40],
                "extrap": np.flatnonzero(freqs < 14.0),
            }[split]
            selected, labels, _ = training_trials(x, y, [0, 1], seen)
            np.testing.assert_array_equal(np.unique(labels), expected)
            np.testing.assert_array_equal(selected[:, 0, 0, 0], labels)
            assert not np.isin(labels, unseen).any()
            for variant in variants:
                bad_labels = labels.copy()
                bad_labels[0] = unseen[0] if len(unseen) else 40
                with pytest.raises(AssertionError):
                    train_sc(selected, bad_labels, seen, freqs, phases, "cpu", 7, tmp_path / "loss.csv",
                             **VARIANTS[variant])


def test_latency_estimate_recovers_delayed_phase_slope():
    from ssvep1.latency import estimate_latency

    rng = np.random.default_rng(44)
    f = np.arange(8, 16, dtype=float)
    p = np.arange(8) * np.pi / 2
    t = np.arange(1250) / 250
    signal_by_class = np.sin(2 * np.pi * f[:, None] * (t - 0.130) + p[:, None])
    blocks = signal_by_class[..., None] + rng.normal(0, 0.4, (8, len(t), 6))
    assert abs(estimate_latency(blocks, f, p) - 0.130) < 0.005
