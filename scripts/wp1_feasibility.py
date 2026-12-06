"""T01 v2 的 Benchmark 双留出实验，先跑 closed，再跑 grid8、grid32、extrap。"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssvep1 import data
from ssvep1.cir import cir_scores, fit_cir
from ssvep1.fbcca import fbcca_scores
from ssvep1.models import SCNet, stimulus_harmonics


RESULTS = ROOT / "results/wp1"
SCORES = data.CACHE.parent / "results/wp1"
SEED = 20260926
EPOCHS = 60
BATCH = 128
LR = 3e-3
WEIGHT_DECAY = 1e-2


def training_trials(x, y, train, classes):
    keep = np.flatnonzero(np.isin(y, classes))
    selected = x[np.ix_(train, keep)].reshape(-1, *x.shape[2:])
    labels = np.tile(y[keep], len(train))
    return selected, labels, float(selected.std())


def train_sc(x, y, classes, freqs, phases, device, seed, loss_path, **model_options):
    assert np.array_equal(np.unique(y), classes)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SCNet(**model_options).to(device)
    harm = stimulus_harmonics(freqs[classes], phases[classes], x.shape[-1], model.kernel, model.n_harm).to(device)
    xt = torch.as_tensor(x, device=device)
    yt = torch.as_tensor(np.searchsorted(classes, y), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * int(np.ceil(len(xt) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    with loss_path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch", "loss"])
        for epoch in range(1, EPOCHS + 1):
            perm = torch.randperm(len(xt), generator=generator).to(device)
            total_loss = 0.0
            for idx in perm.split(BATCH):
                loss = F.cross_entropy(model(xt[idx], harm), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total_loss += loss.item() * len(idx)
            writer.writerow([epoch, total_loss / len(xt)])
    return model


@torch.no_grad()
def score_sc(model, x, freqs, phases, device):
    model.eval()
    harm = stimulus_harmonics(freqs, phases, x.shape[-1], model.kernel, model.n_harm).to(device)
    scores = [model(torch.as_tensor(x[i:i + 512], device=device), harm).cpu().numpy() for i in range(0, len(x), 512)]
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["closed", "grid8", "grid32", "extrap"], default="grid8")
    parser.add_argument("--tw", type=float, nargs="+", default=[0.3, 0.5, 0.7, 1.0])
    parser.add_argument("--folds", type=int, nargs="+")
    args = parser.parse_args()

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(device)
    print(f"T01 v2 {args.split} | {device_name} | 开始", flush=True)
    folds = data.folds()
    selected_folds = [fold for fold in folds if args.folds is None or fold[0] in args.folds]
    closed = args.split == "closed"
    for tw in args.tw:
        x, y, freqs, phases = data.load(tw)
        unseen = np.array([], dtype=int) if closed else data.target_split(freqs, args.split)
        seen = np.setdiff1d(np.arange(40), unseen)
        relative = Path(args.split) / f"tw{tw}"
        score_dir = SCORES / relative
        log_dir = RESULTS / relative
        score_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "split": args.split, "tw": tw, "device": device_name, "score_dir": str(score_dir),
            "methods": ["sc_all"] if closed else ["fbcca", "cir", "sc"],
            "seen_classes": seen.tolist(), "unseen_classes": unseen.tolist(), "unseen_freqs": freqs[unseen].tolist(),
            "seed": SEED, "encoder": "lin", "epochs": EPOCHS, "batch": BATCH, "lr": LR,
            "weight_decay": WEIGHT_DECAY, "dropout": 0.25, "latent": 8, "kernel": 90, "n_harm": 5,
            "folds": [{"fold": n, "seed": SEED + n, "train": [s + 1 for s in tr], "test": [s + 1 for s in te]}
                      for n, tr, te in folds],
        }
        (log_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        for fold, train, test in selected_folds:
            name = f"fold{fold}"
            path = score_dir / f"{name}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            x_test = x[test].reshape(-1, *x.shape[2:])
            res = {"y": np.tile(y, len(test)), "subjects": np.repeat(np.array(test) + 1, len(y)), "unseen": unseen}
            trial_scores = {}
            timings = []
            if not closed:
                if args.split == "grid8":
                    tick = time.perf_counter()
                    trial_scores["fbcca"] = fbcca_scores(x_test.astype(np.float64), freqs)
                    timings.append(f"FBCCA {time.perf_counter() - tick:.2f}s")
                else:
                    with np.load(SCORES / "grid8" / f"tw{tw}" / path.name) as grid8:
                        assert np.array_equal(grid8["subjects"], res["subjects"]) and np.array_equal(grid8["y"], res["y"])
                        trial_scores["fbcca"] = grid8["fbcca"]
                tick = time.perf_counter()
                w, r = fit_cir(x, y, train, seen, freqs, phases)
                trial_scores["cir"] = cir_scores(x_test, w, r, freqs, phases)
                timings.append(f"cir {time.perf_counter() - tick:.2f}s")

            x_train, y_train, scale = training_trials(x, y, train, seen)
            tick = time.perf_counter()
            method = "sc_all" if closed else "sc"
            model = train_sc(x_train / scale, y_train, seen, freqs, phases, device, SEED + fold, log_dir / f"{name}_loss.csv")
            torch.cuda.synchronize(device)
            timings.append(f"{method} 训练 {time.perf_counter() - tick:.2f}s")
            trial_scores[method] = score_sc(model, x_test / scale, freqs, phases, device)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.savez(out, **res, **trial_scores)
            tmp.replace(path)

            mask = np.ones(len(y), dtype=bool) if closed else np.isin(y, unseen)
            metric = "acc40_all" if closed else "acc40_unseen"
            acc = []
            for method, scores in trial_scores.items():
                correct = (scores.argmax(1) == res["y"]).reshape(len(test), len(y))
                mean_acc = correct[:, mask].mean(axis=1).mean()
                acc.append(f"{method} {metric}={mean_acc:.4f}")
            print(f"{args.split} tw={tw} fold={fold} | {' · '.join(timings + acc)} | 总计 {time.perf_counter() - start:.2f}s", flush=True)
    print(f"T01 v2 {args.split} | 完成", flush=True)


if __name__ == "__main__":
    main()
