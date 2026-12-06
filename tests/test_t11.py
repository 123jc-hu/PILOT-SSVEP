import numpy as np
import pytest

from scripts import t10_window_curve as t10
from scripts.t02f_online_tta import EVERY
from ssvep1 import oaeca, online_checkpoint as stream


@pytest.mark.parametrize("name", t10.DATASETS)
def test_fixed_window_matches_archive(name):
    dataset = t10.load_dataset(name, 0.5)
    train = next(train for _, train, test in dataset.folds if 0 in test)
    prior = t10.fit_prior(dataset, train)
    checkpoint = stream.prepare(0.5, dataset.x[0], dataset.freqs, dataset.phases, prior, t10.NEIGHBORS[name])
    reference = t10.saved_predictions(name, 1)
    if name == "Wearable":
        with np.load(t10.prediction_path(name, 0.5, 1)) as extra:
            np.testing.assert_array_equal(extra["orders"], reference["orders"])
            np.testing.assert_array_equal(extra["y"], reference["y"])
            reference["fuse_teacher"] = extra["fuse_teacher"]
    np.testing.assert_array_equal(dataset.orders, reference["orders"])
    np.testing.assert_array_equal(dataset.y[dataset.orders], reference["y"])
    for method in t10.METHODS:
        actual = []
        for order in dataset.orders:
            model = stream.OnlineCheckpoint(checkpoint, method)
            predicted = []
            for step, index in enumerate(order):
                if step and step % EVERY == 0:
                    model.refresh()
                scores, update = model.score(index)
                predicted.append(scores.argmax())
                model.add(index, 0.5, update)
            actual.append(predicted)
        np.testing.assert_array_equal(actual, reference[method], err_msg=f"{name} S1 {method}")


@pytest.fixture
def synthetic_trials():
    rng = np.random.default_rng(11)
    windows = (0.3, 0.5, 0.7)
    x = [rng.normal(size=(18, 2, 3, round(250 * w))).astype(np.float32) for w in windows]
    freqs, phases = np.arange(9, 15, 0.5), np.arange(12) * np.pi / 2
    prior = rng.normal(size=(2, 3)), rng.normal(size=(2, 900)), rng.normal(size=(2, 3, 900))
    order = rng.permutation(18)
    return rng, windows, x, freqs, phases, prior, order


def test_only_available_trials_enter_buffer(synthetic_trials):
    from scripts import t11_dynamic_stopping as t11

    _, windows, x, f, p, prior, order = synthetic_trials
    checkpoint = stream.prepare(windows[1], x[1], f, p, prior, 5)
    stopped_at = np.tile((0.3, 0.5, 0.7), 6)
    methods = ("on_dual", "oaeca_prior")
    outputs, buffers = t11.replay_checkpoint(checkpoint, order, stopped_at, methods)
    for method in methods:
        np.testing.assert_array_equal(buffers[method], order[stopped_at >= 0.5])
        assert len(outputs[method][0]) == 12

    # 全局第 11 个试次使用前 10 个呈现位置中可得的历史。
    history = order[:10][stopped_at[:10] >= 0.5]
    model = stream.OnlineCheckpoint(checkpoint, "on_dual")
    for index in history:
        model.add(index, 0.5, None)
    model.refresh()
    submitted = model.score(order[10])[0]
    np.testing.assert_equal(outputs["on_dual"][0][6], submitted.argmax())
    np.testing.assert_allclose(outputs["on_dual"][1][6], oaeca.reliability(submitted))
    with pytest.raises(AssertionError):
        model.add(order[0], 0.3, None)
    np.testing.assert_array_equal(model.history, history)


def test_future_noise_does_not_change_earlier_decisions(synthetic_trials):
    from scripts import t11_dynamic_stopping as t11

    rng, windows, x, f, p, prior, order = synthetic_trials
    theta = np.array([0.001, 0.03, 0.09, 0.3])

    def prepared(bands):
        return [stream.prepare(w, a, f, p, prior, 5) for w, a in zip(windows, bands)]

    prefix = 12
    perturbed = [a.copy() for a in x]
    for a in perturbed:
        a[order[prefix:]] = rng.normal(size=a[order[prefix:]].shape)
    checkpoints = prepared(x)
    predictions, stops = t11.simulate(checkpoints, windows, order[None], theta, t11.METHODS)
    noisy_predictions, noisy_stops = t11.simulate(prepared(perturbed), windows, order[None], theta, t11.METHODS)
    np.testing.assert_array_equal(predictions[..., :prefix], noisy_predictions[..., :prefix])
    np.testing.assert_array_equal(stops[..., :prefix], noisy_stops[..., :prefix])
    # 逐试次顺序的独立参考，验证按检查点合并可得性相同的回放。
    for mi, method in enumerate(t11.METHODS):
        for ti, threshold in enumerate(theta):
            models = [stream.OnlineCheckpoint(checkpoint, method) for checkpoint in checkpoints]
            for step, index in enumerate(order):
                if step and step % EVERY == 0:
                    for model in models:
                        model.refresh()
                updates = []
                for wi, model in enumerate(models):
                    scores, update = model.score(index)
                    updates.append(update)
                    if oaeca.reliability(scores) >= threshold or wi == len(windows) - 1:
                        break
                assert predictions[mi, ti, 0, step] == scores.argmax()
                assert stops[mi, ti, 0, step] == windows[wi]
                for model, update in zip(models, updates):
                    model.add(index, windows[wi], update)


def test_theta_only_uses_paired_dataset_and_largest_tie():
    from scripts import t11_dynamic_stopping as t11

    for target, source in (("Benchmark", "BETA"), ("BETA", "Benchmark")):
        grid = np.zeros((3, len(t11.THETA)))
        grid[:, [3, 6]] = 20
        idx, ties = t11.select_theta(target, source, grid)
        assert idx == 6
        np.testing.assert_array_equal(ties, [3, 6])
        with pytest.raises(AssertionError):
            t11.select_theta(target, target, grid)


def test_itr_from_subject_accuracy_and_average_time():
    from scripts import t11_dynamic_stopping as t11

    y = np.array([[0, 1], [1, 0]])
    predicted = np.array([[0, 1], [2, 0]])
    stopped = np.array([[0.3, 0.9], [1.0, 0.4]])
    unused_seen, acc, mean_stop, itr = t11.subject_metrics(predicted, stopped, y, [1], 12)
    assert acc == 0.75
    assert mean_stop == pytest.approx(0.65)
    bits = np.log2(12) + 0.75 * np.log2(0.75) + 0.25 * np.log2(0.25 / 11)
    assert itr == pytest.approx(60 * bits / 1.15)
