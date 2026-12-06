"""eldBETA（Liu 等 2022，Scientific Data）：100 名老年人 × 7 block × 9 目标（JFPM，8–12 Hz）。
原始数据为 figshare 压缩包中的 epoch 文件，放在 ~/datasets_cache/SSVEP_raw/eldbeta/epochs/S{n}.mat。
epoch 与 Benchmark 同格式：250 Hz，刺激从 0.5 s 开始，64 导且通道顺序相同（已核对 S1 的 Channel 表），
所以预处理就是 data.preprocess。
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from . import data

RAW = Path.home() / "datasets_cache/SSVEP_raw/eldbeta/epochs"
CACHE = data.CACHE.parent / "eldbeta_norm5"
N_SUBJECTS, N_TARGETS, BLOCKS = 100, 9, 7
CH_NAMES = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]   # data.CH 对应的通道名
SEEDS = tuple(range(10))


def subject_raw(subject):
    """返回 epoch (63, 64, 1500)（试次 = block × 9 + 条件），以及文件中的频率、相位、通道名。"""
    d = loadmat(RAW / f"S{subject}.mat", squeeze_me=True, struct_as_record=False)["data"]
    x = d.EEG.Epoch.transpose(3, 2, 0, 1).reshape(BLOCKS * N_TARGETS, 64, -1)
    info = d.Suppl_info
    return x, info.Frequency.astype(np.float64), info.Phase.astype(np.float64), [str(c) for c in info.Channel[:, 3]]


def cache_path(tw):
    return CACHE / f"eldbeta_tw{tw}_norm5.npz"


def prepare(tws):
    """每名被试只读一次原始数据，生成缺少的窗长缓存。"""
    todo = [tw for tw in tws if not cache_path(tw).exists()]
    if not todo:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    out, ref = {tw: [] for tw in todo}, None
    for s in range(1, N_SUBJECTS + 1):
        x, f, p, ch = subject_raw(s)
        ref = ref or (f, p)
        assert np.array_equal(f, ref[0]) and np.array_equal(p, ref[1])        # 各被试的条件顺序相同
        assert [ch[i] for i in data.CH] == CH_NAMES
        for tw in todo:
            out[tw].append(data.preprocess(x[:, data.CH], tw))
    for tw in todo:
        tmp = cache_path(tw).with_suffix(".tmp")
        with tmp.open("wb") as fh:
            np.savez(fh, x=np.stack(out[tw]), y=np.tile(np.arange(N_TARGETS), BLOCKS), freqs=ref[0], phases=ref[1])
        tmp.replace(cache_path(tw))


def load(tw):
    """返回 x (100, 63, K, C, T)、y (63,)、freqs、phases（条件顺序，不按频率排序）。"""
    prepare((tw,))
    with np.load(cache_path(tw)) as d:
        return d["x"], d["y"], d["freqs"], d["phases"]


def folds():
    """第 k 折的测试被试为 编号 mod 10 = k 的被试（索引从 0 开始），同 Wearable。"""
    subjects = np.arange(N_SUBJECTS)
    return [(k, subjects[subjects % 10 != k].tolist(), subjects[subjects % 10 == k].tolist()) for k in range(10)]


def presentation_order(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([b * N_TARGETS + rng.permutation(N_TARGETS) for b in range(BLOCKS)])
