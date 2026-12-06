"""按 T02 的固定实验矩阵训练和评估。"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wp1_feasibility import BATCH, EPOCHS, LR, SEED, WEIGHT_DECAY, score_sc, train_sc, training_trials
from ssvep1 import data
from ssvep1.cir import cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from ssvep1.models import SCNet


RESULTS = ROOT / "results/t02"
SCORES = data.CACHE.parent / "results/t02"
MODELS = data.CACHE.parent / "models/t02/sc_ref"
VARIANTS = {
    "sc_ref": {},
    "sc_deep": {"encoder": "deep"},
    "sc_wide": {"n_latent": 32},
    "sc_d1_fixw": {"n_latent": 1, "train_band_weights": False},
    "sc_d1": {"n_latent": 1},
    "sc_stimnl": {"nonlinear_stimulus": True},
}
RUNS = {
    "S0": (("S0", "grid8", ("sc_ref",), (0.5,)),),
    "H1": (("H1", "grid8", ("sc_deep", "sc_wide"), (0.3, 0.5, 0.7, 1.0)),),
    "H1c": (("H1c", "closed", ("sc_deep", "sc_wide"), (0.5,)),),
    "H2": (("H2", "grid8", ("sc_d1_fixw", "sc_d1"), (0.5, 1.0)),),
    "H3": (
        ("H3_grid8", "grid8", ("sc_stimnl",), (0.5, 1.0)),
        ("H3_extrap", "extrap", ("sc_stimnl",), (0.5, 1.0)),
    ),
}
SHIFTS_MS = (-40, -20, -12, 0, 12, 20, 40)


def training_split(freqs, split):
    unseen = np.array([], dtype=int) if split == "closed" else data.target_split(freqs, split)
    return np.setdiff1d(np.arange(40), unseen), unseen


def write_config(log_dir, score_dir, folds, **config):
    log_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)
    config.update(
        score_dir=str(score_dir),
        folds=[{"fold": fold, "seed": SEED + fold, "train": [s + 1 for s in tr], "test": [s + 1 for s in te]}
               for fold, tr, te in folds],
    )
    (log_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def save_scores(path, y, test, unseen, **scores):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez(out, y=np.tile(y, len(test)), subjects=np.repeat(np.array(test) + 1, len(y)), unseen=unseen, **scores)
    tmp.replace(path)


def run_training(condition, split, variants, windows, folds, device, device_name):
    for tw in windows:
        x, y, freqs, phases = data.load(tw)
        seen, unseen = training_split(freqs, split)
        for variant in variants:
            relative = Path(condition) / variant / f"tw{tw}"
            score_dir, log_dir = SCORES / relative, RESULTS / relative
            model_options = {
                "n_bands": 5, "n_ch": 9, "n_latent": 8, "n_harm": 5, "kernel": 90,
                "encoder": "lin", "dropout": 0.25, "train_band_weights": True, "nonlinear_stimulus": False,
                **VARIANTS[variant],
            }
            write_config(log_dir, score_dir, data.folds(), condition=condition, split=split, window=tw,
                         latency=data.LATENCY, device=device_name, variant=variant, model=model_options,
                         seen_classes=seen.tolist(), unseen_classes=unseen.tolist(), unseen_freqs=freqs[unseen].tolist(),
                         epochs=EPOCHS, batch=BATCH, lr=LR, weight_decay=WEIGHT_DECAY, seed=SEED)
            for fold, train, test in folds:
                output = score_dir / f"fold{fold}.npz"
                if output.exists():
                    continue
                x_train, y_train, scale = training_trials(x, y, train, seen)
                start = time.perf_counter()
                model = train_sc(x_train / scale, y_train, seen, freqs, phases, device, SEED + fold,
                                 log_dir / f"fold{fold}_loss.csv", **model_options)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                if variant == "sc_ref":
                    MODELS.mkdir(parents=True, exist_ok=True)
                    checkpoint = MODELS / f"fold{fold}.pt"
                    tmp = checkpoint.with_suffix(".tmp")
                    torch.save(model.state_dict(), tmp)
                    tmp.replace(checkpoint)
                x_test = x[test].reshape(-1, *x.shape[2:])
                scores = score_sc(model, x_test / scale, freqs, phases, device)
                save_scores(output, y, test, unseen, **{variant: scores})
                print(f"{condition} {variant} tw={tw} fold={fold} | 训练 {elapsed:.2f}s", flush=True)


def run_shifts(folds, device, device_name):
    tw = 0.5
    x, y, freqs, phases = data.load(tw)
    seen, unseen = training_split(freqs, "grid8")
    fit = {}
    for fold, train, _ in folds:
        _, _, scale = training_trials(x, y, train, seen)
        fit[fold] = scale, fit_cir(x, y, train, seen, freqs, phases)
    del x
    model = SCNet().to(device)
    for delta in SHIFTS_MS:
        latency = round(data.LATENCY + delta / 1000, 3)
        relative = Path("shift") / str(delta)
        score_dir, log_dir = SCORES / relative, RESULTS / relative
        write_config(log_dir, score_dir, folds, split="grid8", window=tw, delta_ms=delta, latency=latency,
                     template_latency=data.LATENCY, device=device_name, models=str(MODELS),
                     seen_classes=seen.tolist(), unseen_classes=unseen.tolist())
        x_shift, labels, shifted_freqs, shifted_phases = data.load(tw, latency=latency)
        assert np.array_equal(labels, y) and np.array_equal(shifted_freqs, freqs) and np.array_equal(shifted_phases, phases)
        for fold, _, test in folds:
            output = score_dir / f"fold{fold}.npz"
            if output.exists():
                continue
            scale, (w, r) = fit[fold]
            model.load_state_dict(torch.load(MODELS / f"fold{fold}.pt", map_location="cpu", weights_only=True))
            x_test = x_shift[test].reshape(-1, *x_shift.shape[2:])
            save_scores(output, y, test, unseen, sc_ref=score_sc(model, x_test / scale, freqs, phases, device),
                        cir=cir_scores(x_test, w, r, freqs, phases), fbcca=fbcca_scores(x_test.astype(np.float64), freqs))
        del x_shift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", *RUNS, "D1"])
    stage = parser.parse_args().stage
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    folds = data.folds()
    print(f"T02 {stage} | {device_name} | 开始", flush=True)
    if stage == "pilot":
        first = [fold for fold in folds if fold[0] == 1]
        for condition, split, variants, _ in (RUNS["H1"][0], RUNS["H3"][0]):
            run_training(condition, split, variants, (0.5,), first, device, device_name)
    elif stage == "D1":
        run_shifts(folds, device, device_name)
    else:
        for condition, split, variants, windows in RUNS[stage]:
            run_training(condition, split, variants, windows, folds, device, device_name)
    print(f"T02 {stage} | 完成", flush=True)


if __name__ == "__main__":
    main()
