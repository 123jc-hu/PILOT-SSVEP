"""论文计算量统计：Benchmark、0.5 s、单线程。每种方法处理一名被试的 240 个试次（种子 0 的呈现顺序），取 3 次重复的中位数。"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts import t07_prior_oaeca as t07
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.t02f_online_tta import presentation_order
from scripts.t05_stage_b import NEIGHBORS
from scripts.t12_stage_b import FB
from ssvep1 import data, oacca, oaeca
from ssvep1.cir import _design, cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from ssvep1.online_ls import run_stream

OUT = ROOT / "results/paper"
REPEATS = 3


def timed(fn):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), out


def main():
    x, y, f, p = data.load(0.5)
    seen = np.setdiff1d(np.arange(40), data.target_split(f, "grid8"))
    fold, train, test = data.folds()[0]
    xs = x[test[0]][presentation_order(0)]
    fb = fbcca_scores(xs.astype(np.float64), f)
    rows = {}

    t_prior, (w, r) = timed(lambda: fit_cir(x, y, train, seen, f, p))
    design = _design(f[seen], p[seen], x.shape[-1])
    t_basis, basis = timed(lambda: lowrank_basis([seen_means(x[s], y, seen) for s in train], w, r, design,
                                                 ridge_factor(design), 3))
    rows["prior_fit_offline"] = dict(seconds=t_prior + t_basis, note="离线，每折一次：fit_cir + 3 维核偏差基（31 名训练被试）")

    n = len(xs)
    rows["fbcca"] = dict(ms_per_trial=1000 * timed(lambda: fbcca_scores(xs.astype(np.float64), f))[0] / n)
    rows["cir"] = dict(ms_per_trial=1000 * timed(lambda: cir_scores(xs, w, r, f, p))[0] / n)
    # 教师的初始伪标签来自 FBCCA，其开销计入教师
    t_dual, dual = timed(lambda: t07.dual_scores(xs, fbcca_scores(xs.astype(np.float64), f), w, r, basis, f, p))
    rows["on_dual"] = dict(ms_per_trial=1000 * t_dual / n, note="含 FBCCA 得分和每 10 个试次一次的适应（摊到每个试次）")
    for size in (120, 230):
        rows[f"on_dual_update_{size}"] = dict(ms_per_update=1000 * timed(
            lambda: t02h.adapt(xs[:size], fb[:size], w, r, basis, f, p, "dual"))[0],
            note=f"缓冲区 {size} 个试次时，一次适应（5 轮伪标签迭代）")
    teacher = dual.argmax(1)
    order = np.arange(n)
    oc = oacca.prepare_trials(xs, f, p)
    rows["oacca"] = dict(ms_per_trial=1000 * timed(lambda: (oacca.prepare_trials(xs, f, p),
                                                            oacca.score_stream(oc, order)))[0] / n)
    rows["oacca_teacher"] = dict(ms_per_trial=1000 * timed(lambda: (oacca.prepare_trials(xs, f, p),
                                                                    oacca.score_stream(oc, order, teacher=teacher)))[0] / n
                                 + rows["on_dual"]["ms_per_trial"], note="含老师 on_dual 的开销")
    oe = oaeca.prepare_trials(xs, f, p, NEIGHBORS["Benchmark"])
    rows["oaeca_m"] = dict(ms_per_trial=1000 * timed(lambda: (oaeca.prepare_trials(xs, f, p, NEIGHBORS["Benchmark"]),
                                                              oaeca.score_stream(oe, order)))[0] / n)
    rows["fuse_prior"] = dict(ms_per_trial=1000 * timed(lambda: (oaeca.prepare_trials(xs, f, p, NEIGHBORS["Benchmark"]),
                                                                 oaeca.score_stream(oe, order, baseline=dual)))[0] / n
                              + rows["on_dual"]["ms_per_trial"], note="含老师 on_dual 的开销；融合本身可忽略")
    stream = np.ascontiguousarray(xs.transpose(0, 1, 3, 2))
    tdca = lambda labels: run_stream("otdca", stream, None, f, p, data.FS, FB, np.random.default_rng(0), teacher=labels)
    rows["otdca"] = dict(ms_per_trial=1000 * timed(lambda: tdca(None))[0] / n)
    rows["fuse_otdca"] = dict(ms_per_trial=1000 * timed(lambda: tdca(teacher))[0] / n + rows["on_dual"]["ms_per_trial"],
                              note="含老师 on_dual 的开销；融合本身可忽略")
    cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    meta = dict(cpu=cpu, threads=1, load_average=os.getloadavg(), window=0.5, dataset="Benchmark",
                trials=n, repeats=REPEATS, subject=test[0] + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# 计算量（{cpu}，单线程，Benchmark，0.5 s，{n} 个试次，{REPEATS} 次重复取中位数；测量时系统负载 {meta['load_average'][0]:.1f}）", "",
             "| 项目 | 耗时 | 说明 |", "|---|---|---|"]
    for k, v in rows.items():
        val = (f"{v['seconds']:.2f} s" if "seconds" in v else f"{v['ms_per_update']:.1f} ms / 次" if "ms_per_update" in v
               else f"{v['ms_per_trial']:.2f} ms / 试次")
        lines.append(f"| {k} | {val} | {v.get('note', '')} |")
    (OUT / "timing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
