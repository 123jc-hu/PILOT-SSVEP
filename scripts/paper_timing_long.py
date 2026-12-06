"""长会话计算量（第二轮次要意见 8）：教师一次重估计的耗时随缓冲区长度的变化。单线程，Benchmark，0.5 s。

缓冲区超过一名被试的 240 个试次时，依次拼接同折其他测试被试的试次；耗时只取决于试次数。
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import t02h_reliable_pseudolabel as t02h
from scripts.paper_timing import timed
from scripts.t02d_latent_cir import lowrank_basis, ridge_factor, seen_means
from scripts.t02f_online_tta import presentation_order
from ssvep1 import data
from ssvep1.cir import _design, fit_cir
from ssvep1.fbcca import fbcca_scores

SIZES = (120, 230, 480, 960)


def main():
    x, y, f, p = data.load(0.5)
    seen = np.setdiff1d(np.arange(40), data.target_split(f, "grid8"))
    _, train, test = data.folds()[0]
    xs = np.concatenate([x[s][presentation_order(0)] for s in test])
    assert len(xs) >= max(SIZES)
    fb = fbcca_scores(xs.astype(np.float64), f)
    w, r = fit_cir(x, y, train, seen, f, p)
    design = _design(f[seen], p[seen], x.shape[-1])
    basis = lowrank_basis([seen_means(x[s], y, seen) for s in train], w, r, design, ridge_factor(design), 3)
    rows = {n: 1000 * timed(lambda: t02h.adapt(xs[:n], fb[:n], w, r, basis, f, p, "dual"))[0] for n in SIZES}
    meta = dict(load_average=os.getloadavg(), threads=1, sizes=SIZES)
    out = ROOT / "results/paper"
    (out / "timing_long.json").write_text(json.dumps(dict(meta=meta, ms_per_update=rows), indent=2))
    print(f"负载 {meta['load_average'][0]:.1f} | " + " | ".join(f"{n} 试次 {v:.0f} ms" for n, v in rows.items()))


if __name__ == "__main__":
    main()
