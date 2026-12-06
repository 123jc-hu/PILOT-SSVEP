import numpy as np

from ssvep1 import beta, data
from scripts.t04_cross_dataset import GRID, fit_prior, latency, online, presentation_order


def test_beta_class_map_matches_benchmark():
    freqs, phases = data.stimulus_table()
    for i in (1, 16, 70):
        _, info = beta.read(i)
        idx = beta.class_map(info)
        np.testing.assert_allclose(freqs[idx], info.freqs)
        np.testing.assert_allclose(np.mod(phases[idx] - info.phases + np.pi, 2 * np.pi) - np.pi, 0, atol=1e-9)
        assert list(np.asarray(info.chan)[data.CH, 3]) == beta.CH_NAMES
    unseen = data.target_split(freqs, "grid8")
    np.testing.assert_allclose(freqs[unseen], [8.4, 9.4, 10.4, 11.4, 12.4, 13.4, 14.4, 15.4])


def test_online_wrd_is_causal():
    freqs, phases = data.stimulus_table()
    w, r, basis = fit_prior()
    order = presentation_order()[:40]
    shifted, _ = beta.load_subject(3, 0.5, [latency(d) for d in GRID])
    shifted = {d: shifted[latency(d)][order] for d in GRID}
    a, _ = online(shifted, w, r, basis, freqs, phases)
    rng = np.random.default_rng(0)
    noisy = {d: v.copy() for d, v in shifted.items()}
    for v in noisy.values():
        v[25:] = rng.standard_normal(v[25:].shape).astype(np.float32)
    b, _ = online(noisy, w, r, basis, freqs, phases)
    for k in a:
        np.testing.assert_array_equal(a[k][:25], b[k][:25])
