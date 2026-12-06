"""用已保存的 SCNet 及冻结 CIR 做 T02b 时移扫描。"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.t02_mechanism import MODELS, save_scores, training_split
from scripts.wp1_feasibility import SEED, training_trials
from ssvep1 import data
from ssvep1.cir import cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from ssvep1.models import SCNet, stimulus_harmonics


RESULTS = ROOT / "results/t02b"
SCORES = data.CACHE.parent / "results/t02b/sweep"
GRID = tuple(range(-40, 41, 4))
DELTAS = (-8, -4, 0, 4, 8)
TEST_SHIFTS = (-12, -8, -4, 0, 4, 8, 12)
WINDOW = 0.5


def latency_for(delta):
    return round(data.LATENCY + delta / 1000, 3)


def fit_folds(folds, device):
    x, y, freqs, phases = data.load(WINDOW)
    seen, unseen = training_split(freqs, "grid8")
    fit = {}
    for fold, train, _ in folds:
        _, _, scale = training_trials(x, y, train, seen)
        w, r = fit_cir(x, y, train, seen, freqs, phases)
        model = SCNet().to(device)
        model.load_state_dict(torch.load(MODELS / f"fold{fold}.pt", map_location="cpu", weights_only=True))
        fit[fold] = scale, w, r, model.eval()
    return fit, y, freqs, phases, unseen


def load_shift(delta, y, freqs, phases):
    x, labels, shifted_freqs, shifted_phases = data.load(WINDOW, latency_for(delta))
    assert np.array_equal(labels, y) and np.array_equal(shifted_freqs, freqs) and np.array_equal(shifted_phases, phases)
    return x


@torch.no_grad()
def score_sc_bands(model, x, freqs, phases, device):
    harm = stimulus_harmonics(freqs, phases, x.shape[-1], model.kernel, model.n_harm).to(device)
    totals, bands = [], []
    for i in range(0, len(x), 512):
        total, band = model(torch.as_tensor(x[i:i + 512], device=device), harm, return_bands=True)
        totals.append(total.cpu().numpy())
        bands.append(band.cpu().numpy())
    return np.concatenate(totals), np.concatenate(bands)


def score_fold(x, fit, freqs, phases, device):
    scale, w, r, model = fit
    sc, sc_bands = score_sc_bands(model, x / scale, freqs, phases, device)
    cir, cir_bands = cir_scores(x, w, r, freqs, phases, return_bands=True)
    return dict(sc_ref=sc, cir=cir, fbcca=fbcca_scores(x.astype(np.float64), freqs),
                sc_ref_bands=sc_bands, cir_bands=cir_bands)


def shift_indices(delta_test, offsets):
    return tuple(delta_test + offset for offset in offsets)


def search_scores(scores, delta_test, offsets):
    return np.maximum.reduce([scores[delta] for delta in shift_indices(delta_test, offsets)])


def select_oracle_shift(predictions, labels, seen):
    deltas = np.array(sorted(predictions))
    mask = np.isin(labels, seen)
    counts = np.stack([(predictions[d][:, mask] == labels[mask]).sum(axis=1) for d in deltas])
    optimum = counts == counts.max(axis=0)
    abs_deltas = np.abs(deltas[:, None])
    optimum &= abs_deltas == np.where(optimum, abs_deltas, np.inf).min(axis=0)
    # deltas 按有符号值升序排列，argmax 取最左的并列项。
    return deltas[optimum.argmax(axis=0)]


def main():
    started = time.perf_counter()
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    print(f"T02b | {device_name} | 开始", flush=True)
    folds = data.folds()
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = dict(window=WINDOW, split="grid8", device=device_name, grid_ms=GRID, offsets_ms=DELTAS,
                  test_shifts_ms=TEST_SHIFTS, template_latency=data.LATENCY, models=str(MODELS),
                  oracle_order=["per_method_max_seen_accuracy", "min_absolute_ms", "min_signed_ms"],
                  score_dir=str(SCORES), folds=[dict(fold=n, seed=SEED+n, train=[s+1 for s in tr],
                                                     test=[s+1 for s in te]) for n, tr, te in folds])
    config_path = RESULTS / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    tick = time.perf_counter()
    data.prepare([WINDOW], latencies=[latency_for(d) for d in GRID])
    config["prepare_seconds"] = time.perf_counter() - tick
    print(f"T02b | 缓存准备 {config['prepare_seconds']:.2f}s", flush=True)

    fit, y, freqs, phases, unseen = fit_folds(folds, device)
    for delta in GRID:
        folder = SCORES / str(delta)
        folder.mkdir(parents=True, exist_ok=True)
        x = load_shift(delta, y, freqs, phases)
        for fold, _, test in folds:
            path = folder / f"fold{fold}.npz"
            if path.exists():
                continue
            scores = score_fold(x[test].reshape(-1, *x.shape[2:]), fit[fold], freqs, phases, device)
            save_scores(path, y, test, unseen, **scores)
        print(f"T02b | δ={delta:+d} ms | 完成", flush=True)
    config["elapsed_seconds"] = time.perf_counter() - started
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"T02b | 完成 | {config['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
