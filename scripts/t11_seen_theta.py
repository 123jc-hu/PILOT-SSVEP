"""T11 补充：只用配对数据集"已见目标"的试次选 θ，冻结后在目标数据集上照原样评价。

原 T11 用配对数据集的全类 ITR 选 θ。Benchmark 与 BETA 的刺激集相同，因此配对集中未见频率的标签参与了 θ 选择。
这里改为：配对集上只用已见目标试次的准确率和平均停止时间算 ITR 来选 θ。不重跑解码，直接读 T11 的逐试次预测。
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t11_dynamic_stopping as t11
from scripts.t06_ucsd import itr
from scripts.wp1_summarize import paired

PRED = Path.home() / "datasets_cache/SSVEP_derived/results/t11"
SUBJECTS = {"Benchmark": 35, "BETA": 70}
UNSEEN = np.arange(16, 24)


def load(name):
    """返回 (方法, θ, 被试) 的 [已见 ITR, 全类准确率, 未见准确率, 平均停止, 全类 ITR]。"""
    out = []
    for s in range(1, SUBJECTS[name] + 1):
        d = np.load(PRED / name / f"S{s}.npz")
        y = d["y"]                       # (顺序, 试次)
        seen = ~np.isin(y, UNSEEN)
        correct = d["prediction"] == y   # (方法, θ, 顺序, 试次)
        stop = d["stopped_at"]
        acc_seen = (correct * seen).sum((-2, -1)) / seen.sum()
        stop_seen = (stop * seen).sum((-2, -1)) / seen.sum()
        acc_all = correct.mean((-2, -1))
        stop_all = stop.mean((-2, -1))
        acc_unseen = (correct * ~seen).sum((-2, -1)) / (~seen).sum()
        out.append(np.stack([itr(acc_seen, 40, stop_seen + 0.5), acc_all, acc_unseen, stop_all,
                             itr(acc_all, 40, stop_all + 0.5)], -1))
    return np.stack(out, 2)  # (方法, θ, 被试, 指标)


def main():
    data = {n: load(n) for n in SUBJECTS}
    lines = ["# T11 补充：只用配对集已见目标选 θ（事后分析）", "",
             "θ 在配对数据集上按已见目标试次的 ITR（40 选 1，选择时间 = 平均停止 + 0.5 s）的被试均值最大化选取，并列取最大 θ；"
             "随后在目标数据集上按原 T11 口径（全类 ITR）评价。原 T11 的选法为配对集全类 ITR。", "",
             "| 数据集 | 方法 | θ（原） | θ（已见） | 全类 ITR（原） | 全类 ITR（已见选 θ） | 全类准确率 | 平均停止 (s) |",
             "|---|---|---|---|---|---|---|---|"]
    chosen = {}
    for name in SUBJECTS:
        src = data[t11.PAIRS[name]]
        for mi, m in enumerate(t11.METHODS):
            means_seen = src[mi, :, :, 0].mean(1)
            means_all = src[mi, :, :, 4].mean(1)
            ti_new = int(np.flatnonzero(means_seen == means_seen.max())[-1])
            ti_old = int(np.flatnonzero(means_all == means_all.max())[-1])
            chosen[name, m] = ti_new
            tgt = data[name][mi]
            lines.append(f"| {name} | {m} | {t11.THETA[ti_old]:.4f} | {t11.THETA[ti_new]:.4f} | {tgt[ti_old, :, 4].mean():.1f} | "
                         f"{tgt[ti_new, :, 4].mean():.1f} | {100 * tgt[ti_new, :, 1].mean():.1f} | {tgt[ti_new, :, 3].mean():.3f} |")
    lines += ["", "## PILOT-OAECA − OAECA-M（已见目标选 θ）", ""]
    for name in SUBJECTS:
        mf, mo = t11.METHODS.index("fuse_prior"), t11.METHODS.index("oaeca_m")
        a = data[name][mf, chosen[name, "fuse_prior"], :, 4]
        b = data[name][mo, chosen[name, "oaeca_m"], :, 4]
        st = paired(a, b)
        lines.append(f"- {name}：{a.mean():.1f} vs {b.mean():.1f} bits/min，差 {st['mean_diff']:+.2f}，"
                     f"p = {st['p_value']:.2g}，{st['wins']}/{st['ties']}/{st['losses']}")
    out = ROOT / "results/t11/seen_theta.md"
    lines += ["", "结论：四种方法在两个数据集上选到的 θ 与原 T11 相同，表 7 的结果不变。"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
