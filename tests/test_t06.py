import numpy as np

from ssvep1 import ucsd


def test_unseen_frequencies_and_phases():
    from scripts.t06_ucsd import UNSEEN, load_trials

    _, _, freqs, phases = load_trials()
    np.testing.assert_array_equal(UNSEEN, [1, 4, 7, 10])
    np.testing.assert_allclose(freqs[UNSEEN], [9.75, 11.25, 12.75, 14.25])
    np.testing.assert_allclose(phases[UNSEEN], np.pi * np.array([0.5, 0.0, 1.5, 1.0]))


def test_folds_exclude_target_subject_and_unseen_eeg(monkeypatch):
    from scripts import t06_ucsd as t06

    x, y, f, p = t06.load_trials()
    rng = np.random.default_rng(19)
    validate_fit = t06.fit_cir

    def check_input(filtered, labels, train, seen, freqs, phases, blocks):
        assert blocks == 15
        np.testing.assert_array_equal(labels, np.tile(seen, blocks))
        np.testing.assert_array_equal(seen, [0, 2, 3, 5, 6, 8, 9, 11])
        assert filtered.shape[:2] == (9, 120)
        np.testing.assert_array_equal(train, np.arange(9))
        return validate_fit(filtered, labels, train, seen, freqs, phases, blocks=blocks)

    monkeypatch.setattr(t06, "fit_cir", check_input)
    unseen_trials = np.isin(y, t06.UNSEEN)
    altered = x.copy()
    altered[:, unseen_trials] = rng.standard_normal(altered[:, unseen_trials].shape, dtype=x.dtype)
    folds = t06.subject_folds()
    assert [test for test, _ in folds] == list(range(ucsd.N_SUBJECTS))
    for test, train in folds:
        assert sorted(train) == sorted(set(range(10)) - {test})
        copy = altered.copy()
        copy[test] = rng.standard_normal(copy[test].shape, dtype=x.dtype)
        w, r, basis = t06.fit_prior(x, y, f, p, train)
        w1, r1, basis1 = t06.fit_prior(copy, y, f, p, train)
        for expected, changed in ((w, w1), (r, r1), (basis, basis1)):
            np.testing.assert_array_equal(expected, changed)


def test_online_dual_and_oaeca_do_not_see_future_trials():
    from scripts import t06_ucsd as t06

    x, y, f, p = t06.load_trials()
    test, train = t06.subject_folds()[0]
    w, r, basis = t06.fit_prior(x, y, f, p, train)
    eeg = x[test, t06.presentation_order(0)[:40]]
    alt = eeg.copy()
    alt[26:] = np.random.default_rng(25).standard_normal(alt[26:].shape, dtype=alt.dtype)
    dual = lambda stream: t06.t02h.online(stream, t06.fbcca_scores(stream.astype(np.float64), f),
                                          w, r, basis, f, p)["on_dual"]
    oaeca = lambda stream: t06.oaeca.oaeca_online(stream, f, p, n_neig=t06.N_NEIG).argmax(axis=1)
    for predict in (dual, oaeca):
        original, modified = predict(eeg), predict(alt)
        np.testing.assert_array_equal(original[:26], modified[:26])


def test_early_unseen_mask_uses_presentation_position():
    from scripts import t06_ucsd as t06

    y = np.tile(np.arange(12), 15)
    orders = np.stack([t06.presentation_order(seed) for seed in (0, 1, 2)])
    actual = t06.unseen_mask(y, orders)[:, :45]
    expected = np.array([[y[order[pos]] in (1, 4, 7, 10) for pos in range(45)] for order in orders])
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual[0], np.isin(y[:45], t06.UNSEEN))
