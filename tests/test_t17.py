import inspect

import numpy as np
import pytest

from scripts import t06_ucsd as t06
from scripts import t17_two_routes as t17
from ssvep1 import oacca, oaeca


@pytest.fixture(scope="module")
def ucsd():
    x, y, f, p = t06.load_trials()
    xs = x[0]
    order = t06.presentation_order(0)[:60]
    teacher = np.random.default_rng(0).integers(0, 12, len(order))
    baseline = np.random.default_rng(1).standard_normal((len(order), 12))
    return xs, f, p, order, teacher, baseline


def test_return_labels_keeps_scores(ucsd):
    xs, f, p, order, teacher, baseline = ucsd
    ca, ea = oacca.prepare_trials(xs, f, p), oaeca.prepare_trials(xs, f, p, t06.N_NEIG)
    for kw in ({}, {"teacher": teacher}):
        a = oacca.score_stream(ca, order, **kw)
        b, used, gated = oacca.score_stream(ca, order, return_labels=True, **kw)
        np.testing.assert_array_equal(a, b)
        if kw:
            np.testing.assert_array_equal(used, teacher)  # 接入教师后 OMSCCA 只用教师标签
            assert gated.any()
    for kw in ({}, {"baseline": baseline}):
        a = oaeca.score_stream(ea, order, **kw)
        b, used = oaeca.score_stream(ea, order, return_labels=True, **kw)
        np.testing.assert_array_equal(a, b)
        assert used.min() >= 0 and used.max() < 12


def test_true_labels_not_passed_to_methods():
    src = inspect.getsource(t17.run_job)
    calls = [line for line in src.splitlines() if "score_stream(" in line or "dual_scores(" in line]
    assert calls and not any("y[" in c or "y)" in c or ", y," in c for c in calls)
