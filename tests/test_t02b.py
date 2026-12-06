import numpy as np
import torch

from ssvep1 import data
from ssvep1.cir import cir_scores
from ssvep1.models import SCNet, stimulus_harmonics


def test_t02b_recomputes_d1_trial_scores():
    from scripts.t02_mechanism import SCORES as T02_SCORES, SHIFTS_MS
    from scripts.t02b_latency import fit_folds, load_shift, score_fold

    device = torch.device("cuda")
    folds = data.folds()
    fit, y, freqs, phases, unseen = fit_folds(folds, device)
    for delta in SHIFTS_MS:
        x = load_shift(delta, y, freqs, phases)
        for fold, _, test in folds:
            actual = score_fold(x[test].reshape(-1, *x.shape[2:]), fit[fold], freqs, phases, device)
            with np.load(T02_SCORES / "shift" / str(delta) / f"fold{fold}.npz") as expected:
                np.testing.assert_array_equal(expected["subjects"], np.repeat(np.array(test) + 1, len(y)))
                np.testing.assert_array_equal(expected["y"], np.tile(y, len(test)))
                np.testing.assert_array_equal(expected["unseen"], unseen)
                for name in ("sc_ref", "fbcca"):
                    np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"{delta} ms · fold {fold} · {name}")
                # 2026-12-06 重算的 cir 得分与 12-01 所存相差至多 3.9e-14（数值库版本差异），预测逐试次相同。
                np.testing.assert_allclose(actual["cir"], expected["cir"], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(actual["cir"].argmax(1), expected["cir"].argmax(1))


def test_band_components_sum_to_original_scores():
    from scripts.t02b_latency import score_sc_bands

    rng = np.random.default_rng(501)
    x = rng.standard_normal((3, 5, 9, 125), dtype=np.float32)
    f, p = data.stimulus_table()
    w = rng.standard_normal((5, 9))
    r = rng.standard_normal((5, 900))
    total, bands = cir_scores(x, w, r, f, p, return_bands=True)
    assert bands.shape == (3, 5, 40)
    np.testing.assert_array_equal(total, cir_scores(x, w, r, f, p))
    np.testing.assert_allclose(bands.sum(axis=1), total, rtol=0, atol=1e-5)

    model = SCNet().eval()
    h = stimulus_harmonics(f, p, 125, 90, 5)
    total, bands = score_sc_bands(model, x, f, p, "cpu")
    assert bands.shape == (3, 5, 40)
    with torch.no_grad():
        np.testing.assert_array_equal(total, model(torch.from_numpy(x), h).numpy())
    np.testing.assert_allclose(bands.sum(axis=1), total, rtol=0, atol=1e-5)


def test_search_uses_max_of_the_prescribed_offsets():
    from scripts.t02b_latency import DELTAS, search_scores, shift_indices

    scores = {
        0: np.array([[1.0, 2.0], [4.0, 1.0]]),
        4: np.array([[2.0, 3.0], [4.0, 2.0]]),
        8: np.array([[1.0, 4.0], [1.0, 2.0]]),
        12: np.array([[9.0, 5.0], [3.0, 3.0]]),
        16: np.array([[1.0, 7.0], [1.0, 6.0]]),
    }
    assert shift_indices(8, DELTAS) == (0, 4, 8, 12, 16)
    np.testing.assert_array_equal(search_scores(scores, 8, (0,)), scores[8])
    np.testing.assert_array_equal(search_scores(scores, 8, DELTAS), [[9.0, 7.0], [4.0, 6.0]])
    np.testing.assert_array_equal(search_scores(scores, 8, DELTAS).argmax(axis=-1), [0, 1])


def test_oracle_shift_selects_on_seen_targets_only():
    from scripts.t02b_latency import select_oracle_shift

    labels = np.array([0, 1, 2, 3])
    seen = np.array([0, 2])
    predictions = {-4: np.array([[0, 0, 2, 0], [0, 0, 0, 0]]),
                   0: np.array([[0, 1, 0, 3], [0, 0, 2, 0]]),
                   4: np.array([[0, 1, 0, 3], [0, 1, 2, 3]])}
    np.testing.assert_array_equal(select_oracle_shift(predictions, labels, seen), [-4, 0])
    for value in predictions.values():
        value[:, [1, 3]] = [1, 3]
    np.testing.assert_array_equal(select_oracle_shift(predictions, labels, seen), [-4, 0])
    predictions[4][0, seen] = seen
    np.testing.assert_array_equal(select_oracle_shift(predictions, labels, seen), [-4, 0])
