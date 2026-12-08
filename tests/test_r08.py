"""在线 TDCA 的逐试次写法与已存预测一致；加入在线 TDCA 后回放仍是因果的。"""

import numpy as np
import pytest

from scripts import r08_stopping_three_hosts as r08
from scripts import t11_dynamic_stopping as t11
from scripts.t02f_online_tta import EVERY
from ssvep1 import oaeca, online_checkpoint as stream
from tests.test_t11 import synthetic_trials  # noqa: F401


@pytest.mark.parametrize("name", ("Benchmark", "Wearable"))
@pytest.mark.parametrize("window", (0.3, 1.0))
def test_all_trials_match_archive(name, window):
    from scripts import t10_window_curve as t10

    ds = t10.load_dataset(name, window)
    prior = t10.fit_prior(ds, next(train for _, train, test in ds.folds if 1 in test))
    ck = stream.prepare(window, ds.x[1], ds.freqs, ds.phases, prior, t10.NEIGHBORS[name], (r08.DATASETS.index(name), 1))
    ref = r08.fixed_window(name, 2, window)
    for seed in (0, 7):
        out, _ = t11.replay_checkpoint(ck, ds.orders[seed], np.ones(len(ds.y)), r08.NEW, seed)
        for m in r08.NEW:
            np.testing.assert_array_equal(out[m][0], ref[m][seed], err_msg=f"{name} {m}")


def test_replay_is_causal(synthetic_trials):  # noqa: F811
    rng, windows, x, f, p, prior, order = synthetic_trials
    theta, methods, prefix = np.array([0.001, 0.03, 0.09, 0.3]), ("otdca", "fuse_otdca"), 12
    noisy = [a.copy() for a in x]
    for a in noisy:
        a[order[prefix:]] = rng.normal(size=a[order[prefix:]].shape)
    cks, noisy_cks = ([stream.prepare(w, a, f, p, prior, 5) for w, a in zip(windows, b)] for b in (x, noisy))
    pred, stop = t11.simulate(cks, windows, order[None], theta, methods)
    pred2, stop2 = t11.simulate(noisy_cks, windows, order[None], theta, methods)
    np.testing.assert_array_equal(pred[..., :prefix], pred2[..., :prefix])
    np.testing.assert_array_equal(stop[..., :prefix], stop2[..., :prefix])
    for mi, method in enumerate(methods):     # 逐试次的独立参考
        for ti, threshold in enumerate(theta):
            models = [stream.OnlineCheckpoint(ck, method) for ck in cks]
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
                assert pred[mi, ti, 0, step] == scores.argmax() and stop[mi, ti, 0, step] == windows[wi]
                for model, update in zip(models, updates):
                    model.add(index, windows[wi], update)
