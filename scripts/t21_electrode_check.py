"""可穿戴数据电极索引核对（第二轮次要意见 7）：两个电极索引上逐被试的四项指标，并与 Zhu 等（2021）原文对照。

原文数字取自 Europe PMC 全文 PMC7916479（2026-12-05 核对）：
阻抗为 10 block × 8 通道平均，干 261.74 kΩ、湿 19.20 kΩ；
1 s、140 ms 延迟、8 通道：CCA（N_h = 5）干 0.497、湿 0.684；FBCCA（各自最优参数）干 0.53 ± 0.03、湿 0.73 ± 0.02（均值 ± 标准误）；
2 s FBCCA 干 0.73 ± 0.02、湿 0.86 ± 0.02；在线 2 s：干 0.63 ± 0.03、湿 0.83 ± 0.02。
"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import classical, data, wearable
from ssvep1.fbcca import fbcca_scores
from ssvep1.ucsd import stimulus_table

OUT = ROOT / "results/t21"
PAPER = dict(impedance=(261.74, 19.20), cca_1s=(0.497, 0.684), fbcca_1s=(0.53, 0.73), fbcca_2s=(0.73, 0.86))  # (干, 湿)


def subject(i):
    """按文件索引（0, 1）返回该被试的指标；不经过 wearable.ELECTRODES 的映射。"""
    d = loadmat(wearable.RAW / f"S{i:03d}.mat")["data"]
    freqs, _ = stimulus_table()
    y = np.tile(np.arange(12), wearable.N_BLOCKS)
    out = {}
    for idx in (0, 1):
        x = d[:, :, idx][..., np.argsort(wearable.class_index())].transpose(2, 3, 0, 1).reshape(120, 8, -1)
        raw = x - x.mean(-1, keepdims=True)
        fr, psd = signal.welch(raw, fs=data.FS, nperseg=250, axis=-1)
        out[idx] = dict(raw_sd=float(raw.std(-1).mean()), line50=float(psd[..., fr == 50].mean()),
                        cca_1s=float((classical.cca_scores(data.preprocess_broadband(x, 1.0), freqs, 5).argmax(1) == y).mean()))
        for tw in (1.0, 2.0):
            out[idx][f"fbcca_{tw:.0f}s"] = float((fbcca_scores(data.preprocess(x, tw).astype(np.float64), freqs).argmax(1) == y).mean())
    return out


def main():
    imp = loadmat(wearable.RAW / "Impedance.mat")["Impedance"]   # (8 通道, 10 block, 2 电极, 102 被试)
    assert imp.shape == (8, 10, 2, 102)
    with mp.Pool(16) as pool:
        res = pool.map(subject, range(1, wearable.N_SUBJECTS + 1))
    rows = [dict(subject=s + 1, index=idx, impedance=float(imp[:, :, idx, s].mean()), **res[s][idx])
            for s in range(wearable.N_SUBJECTS) for idx in (0, 1)]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "electrode_per_subject.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    keys = ("impedance", "raw_sd", "line50", "cca_1s", "fbcca_1s", "fbcca_2s")
    get = lambda idx, k: np.array([r[k] for r in rows if r["index"] == idx])
    summary = {k: dict(index0_mean=get(0, k).mean(), index1_mean=get(1, k).mean(),
                       index0_median=float(np.median(get(0, k))), index1_median=float(np.median(get(1, k))),
                       index0_higher=int((get(0, k) > get(1, k)).sum()), paper_dry_wet=PAPER.get(k)) for k in keys}
    (OUT / "electrode_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    lines = ["# 可穿戴电极索引核对（102 名被试；索引按文件维度，从 0 起）", "",
             "| 指标 | 索引 0 均值 | 索引 1 均值 | 索引 0 中位数 | 索引 1 中位数 | 索引 0 更高的人数 | 原文 干 / 湿 |", "|---|---|---|---|---|---|---|"]
    for k, v in summary.items():
        paper = "—" if v["paper_dry_wet"] is None else f"{v['paper_dry_wet'][0]} / {v['paper_dry_wet'][1]}"
        lines.append(f"| {k} | {v['index0_mean']:.3g} | {v['index1_mean']:.3g} | {v['index0_median']:.3g} | "
                     f"{v['index1_median']:.3g} | {v['index0_higher']} | {paper} |")
    (OUT / "electrode_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
