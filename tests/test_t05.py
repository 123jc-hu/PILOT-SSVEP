import numpy as np

from ssvep1 import oacca


def test_oacca_linear_scores_and_pseudolabel_gates(monkeypatch):
    r1 = np.array([[[0.75, 0.55, 0.0], [0.10, 0.55, 0.0]],
                   [[0.8, 0.35, 0.5], [0.8, 0.35, 0.5]]])
    r2 = np.tile([0.0, 0.0, 0.9], (2, 1))
    r3 = np.tile([0.0, 0.8, 0.0], (2, 1))
    weights = np.array([1.25, 2 ** -1.25 + 0.25])
    x = np.arange(16, dtype=float).reshape(2, 2, 2, 2)
    refs = np.arange(6, dtype=float).reshape(3, 2, 1)
    updates = np.arange(16, dtype=float).reshape(2, 2, 2, 2)
    psf_updates, oms_updates = [], []

    def psf_filters(uu):
        psf_updates.append(uu.copy())
        return None

    def omscca_filters(xx, xy):
        oms_updates.append(xy.copy())
        return None, None

    monkeypatch.setattr(oacca, "_psf_filters", psf_filters)
    monkeypatch.setattr(oacca, "_omscca_filters", omscca_filters)
    monkeypatch.setattr(oacca, "_psf_scores", lambda *args: r3)
    monkeypatch.setattr(oacca, "_omscca_scores", lambda *args: r2)
    prepared = oacca.OACCATrials(x, refs, None, None, r1, updates, x.transpose(0, 1, 3, 2) @ x, weights)
    scores = oacca.score_stream(prepared, [0, 1])

    np.testing.assert_allclose(scores, [(r1[0].T @ weights), ((r1[1] + r2 + r3).T @ weights)])
    np.testing.assert_array_equal(scores.argmax(axis=1), [1, 2])
    np.testing.assert_array_equal(psf_updates, [updates[0]])
    # 第二个试次的 CCA 为 0，最终预测为 2，OMSCCA 仍取 CCA + PSF 的类别 1。
    np.testing.assert_array_equal(oms_updates, [x[0].transpose(0, 2, 1) @ refs[1],
                                               (x[0] + x[1]).transpose(0, 2, 1) @ refs[1]])

    psf_updates.clear()
    oms_updates.clear()
    monkeypatch.setattr(oacca, "prepare_trials", lambda *args, **kwargs: prepared)
    simplified = oacca.oacca_online(x, None, None, simplified=True)
    np.testing.assert_array_equal(simplified, scores)
    np.testing.assert_array_equal(psf_updates, [updates[0], updates[0] + updates[1]])
    np.testing.assert_array_equal(oms_updates, [x[0].transpose(0, 2, 1) @ refs[1],
                                               x[0].transpose(0, 2, 1) @ refs[1]
                                               + x[1].transpose(0, 2, 1) @ refs[0]])


def test_oacca_future_noise_does_not_change_earlier_scores():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(9, 2, 4, 125))
    freqs = np.array([8.0, 10.4, 15.8])
    phases = np.array([0, np.pi / 2, np.pi])
    a = oacca.oacca_online(x, freqs, phases)
    x[5:] = rng.normal(size=x[5:].shape)
    b = oacca.oacca_online(x, freqs, phases)
    np.testing.assert_array_equal(a[:5], b[:5])


def test_mitl_uses_model_at_delta():
    from ssvep1.oaeca import mitl_label, reliability

    np.testing.assert_array_equal(reliability(np.array([[5, 5, 5], [-1, 2, 0]])), [0, 0.5])
    delta = 0.015
    scores = np.array([np.nextafter(delta, 0), delta, np.nextafter(delta, 1)])
    np.testing.assert_array_equal(mitl_label(0, 1, 0, scores), [0, 1, 1])


def test_oaeca_future_noise_does_not_change_earlier_scores():
    from ssvep1.oaeca import oaeca_online

    rng = np.random.default_rng(10)
    x = rng.normal(size=(12, 2, 4, 150))
    freqs = np.array([8.0, 8.4, 9.0, 11.0, 15.8])
    phases = np.arange(len(freqs)) * np.pi / 2
    a = oaeca_online(x, freqs, phases, n_neig=2)
    cca = oacca.oacca_online(x, freqs, phases, components=("r1",), simplified=True)
    x[7:] = rng.normal(size=x[7:].shape)
    b = oaeca_online(x, freqs, phases, n_neig=2)

    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a[0], cca[0])
    np.testing.assert_array_equal(a[:7], b[:7])
    assert not np.allclose(a[1:7], cca[1:7])


def test_classical_methods_recognize_noisy_sinusoid():
    from ssvep1.classical import cca_scores, mec_scores, msi_scores

    rng = np.random.default_rng(17)
    freqs = np.array([8.6, 11.4, 14.2])
    t = np.arange(125) / 250
    x = np.cos(2 * np.pi * freqs[:, None, None] * t + np.arange(4)[None, :, None])
    x += rng.normal(scale=0.24, size=x.shape)
    for score in (cca_scores, msi_scores, mec_scores):
        values = score(x, freqs)
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values.argmax(axis=1), np.arange(3))


def test_ttcca_unseen_has_only_cca_term():
    from ssvep1.classical import cca_scores, ttcca_scores

    rng = np.random.default_rng(11)
    x = rng.normal(size=(7, 4, 125))
    f = np.array([8.0, 10.4, 12.0, 14.8])
    seen, unseen = np.array([0, 3]), np.array([1, 2])
    templates = rng.normal(size=(len(seen), 4, 125))
    result = ttcca_scores(x, f, seen, templates)
    base = cca_scores(x, f, n_harm=2)
    np.testing.assert_allclose(result[:, unseen], base[:, unseen], atol=1e-14)
    assert not np.allclose(result[:, seen], base[:, seen])


def test_stage_c_seed_zero_matches_t02h_benchmark():
    from scripts.t05_stage_c import load_dataset, run_predictions, t02h

    dataset = load_dataset("Benchmark")
    subject = 1
    prediction = run_predictions(dataset, subject, seeds=(0,))
    fold = dataset.fold_by_subject[subject]
    with np.load(t02h.PREDS / f"Benchmark_fold{fold}.npz") as expected:
        row, = np.flatnonzero(expected["subjects"] == subject)
        for method in ("on_wr", "on_dual"):
            np.testing.assert_array_equal(prediction[method][0], expected[method][row])
