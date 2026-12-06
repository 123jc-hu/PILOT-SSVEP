import numpy as np
import pytest

from scripts import t12_stage_a as t12
from ssvep1.online_ls import run_stream


@pytest.fixture(scope="module")
def stream():
    x, y, freqs, phases = t12.load("UCSD", 1)
    order = np.random.default_rng(0).permutation(len(y))[:30]
    return np.ascontiguousarray(x[order][..., :128].transpose(0, 1, 3, 2)), y[order], freqs, phases


@pytest.mark.parametrize("method", t12.METHODS)
def test_causal(stream, method):
    """第 t 个试次的得分只取决于第 1…t 个试次：改动后面的试次不改变前面的得分。"""
    x, y, freqs, phases = stream
    a, _, _ = run_stream(method, x, y, freqs, phases, 256, t12.FB, np.random.default_rng(0))
    x2 = x.copy()
    x2[15:] = np.random.default_rng(1).standard_normal(x2[15:].shape)
    b, _, _ = run_stream(method, x2, y, freqs, phases, 256, t12.FB, np.random.default_rng(0))
    np.testing.assert_array_equal(a[:15], b[:15])
    assert not np.allclose(a[15:], b[15:])


@pytest.mark.parametrize("method", t12.METHODS)
def test_teacher_path(stream, method):
    """把方法自己的预测作为外部伪标签传入，结果与不传完全一致。"""
    x, y, freqs, phases = stream
    a, _, used = run_stream(method, x, y, freqs, phases, 256, t12.FB, np.random.default_rng(0))
    b, _, _ = run_stream(method, x, y, freqs, phases, 256, t12.FB, np.random.default_rng(0), teacher=used)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(used, a.argmax(1))
