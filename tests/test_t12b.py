import inspect

import numpy as np

from scripts import t12_stage_b as b
from ssvep1 import classical, data
from ssvep1.fbcca import fbcca_scores


def synthetic(n=12, seed=0):
    rng = np.random.default_rng(seed)
    f, _ = data.stimulus_table()
    return rng.standard_normal((n, 5, 9, 125)), f


def test_cssft_unseen_has_no_transfer_term():
    x, f = synthetic()
    seen = np.setdiff1d(np.arange(40), np.arange(16, 24))
    z = np.random.default_rng(1).standard_normal((40, 5, 9, 125))
    s = b.cssft_scores(x, f, seen, b.cssft_filters(z, f, seen))
    fb = fbcca_scores(x, f)
    unseen = np.arange(16, 24)
    np.testing.assert_allclose(s[:, unseen], np.sign(fb[:, unseen]) * fb[:, unseen] ** 2)
    assert not np.allclose(s[:, seen], np.sign(fb[:, seen]) * fb[:, seen] ** 2)


def test_ottcca_first_trial_equals_ttcca():
    rng = np.random.default_rng(2)
    f, _ = data.stimulus_table()
    wide = rng.standard_normal((5, 9, 125))
    seen = np.setdiff1d(np.arange(40), np.arange(16, 24))
    transferred = rng.standard_normal((len(seen), 9, 125))
    order = np.arange(5)
    pred = b.ottcca_stream(wide, f, seen, transferred, 31, order)
    first = classical.ttcca_scores(wide[:1], f, seen, transferred)[0].argmax()
    assert pred[0] == first
    # 更新后模板变化，后续试次的预测按增量模板计算（因果：只用已解码的试次）
    pred2 = b.ottcca_stream(np.concatenate([wide[:3], rng.standard_normal((2, 9, 125))]), f, seen, transferred, 31, order)
    np.testing.assert_array_equal(pred[:3], pred2[:3])


def test_oracle_kept_out_of_method_files():
    src = inspect.getsource(b.run_online)
    assert 'save(out_file, orders=orders, y=ds.y[orders], unseen=ds.unseen, **pred)' in src
    assert "oracle" not in "".join(line for line in src.splitlines() if line.strip().startswith("keys ="))
