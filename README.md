# PILOT-SSVEP

English | [中文](README.zh-CN.md)

Code and summary results for the manuscript

> **PILOT: Population stimulus priors as plug-in teachers for calibration-free online SSVEP decoding at unseen frequencies**
> Jincheng Hu, Jiaxin Li, Ping Xie, Sha Wang, Mengchen Liu, Guoqian Jiang (Yanshan University)

A new user of an SSVEP brain–computer interface meets frequencies that no previous user has seen, and has only unlabeled trials. PILOT is a plug-in module for existing online methods in this setting:

1. **Population prior (pCIR):** fitted on other users of the same recording setup at seen frequencies, one spatial filter and one impulse response, shared across subjects and stimuli, generate templates for unseen frequencies between the seen ones.
2. **Online adaptation (pCIR-OA):** the prior adapts to the new user from unlabeled trials through a user-specific spatial filter and a low-rank offset of the impulse response.
3. **Teacher:** inside an otherwise unchanged host (OACCA, OAECA-M or online TDCA), the pseudo-labels of pCIR-OA replace the CCA pseudo-labels and its scores are fused with the host's.

All results are offline causal replays on five public datasets (Benchmark, BETA, UCSD, a wearable dataset and eldBETA; 317 subjects).

## Contents

| Path | What it holds |
|---|---|
| `ssvep1/` | Data loading and preprocessing, pCIR, the host methods and the online TDCA family |
| `scripts/` | One script per experiment (see below) and the scripts that make the tables and figures (`paper_*.py`) |
| `tests/` | Tests for the steps that could fail silently: trial–label and frequency–phase correspondence, subject splits, exclusion of test subjects and unseen targets from fitting |
| `results/` | Summary tables of each experiment: per-subject accuracy (`per_subject.csv`), summaries and run settings (`config.json`: split, seeds, unseen targets) |
| `splits/` | The 10-fold subject split of Benchmark and BETA |

Code comments and docstrings are in Chinese; function and variable names are in English. Some docstrings refer to internal task descriptions (`docs/tasks/`) that are not part of this repository.

## Experiments

| ID | Script | Content | Manuscript |
|---|---|---|---|
| T02 | `t02_mechanism.py`, `t02_summarize.py` | Shifting the test window by ±12 ms | Sec. 5.9 |
| T02b | `t02b_latency.py`, `t02b_summarize.py` | Latency-mismatch sweep and per-trial latency search | Sec. 5.9, Supp. S4, Fig. S2 |
| T02f, T02h, T03 | `t02f_online_tta.py`, `t02h_reliable_pseudolabel.py`, `t03_beta_internal.py` | pCIR-OA with and without the prior; pseudo-label chosen between prior and FBCCA | Table 4 |
| T04 | `t04_cross_dataset.py` | Prior fitted on Benchmark, tested on BETA | Sec. 5.9 |
| T05 | `t05_baselines.py`, `t05_stage_b.py`, `t05_stage_c.py` | OACCA and OAECA-M under their original protocols; baselines on Benchmark and BETA | Sec. 4.3, Table 3, Figs. 4, 6 |
| T06 | `t06_ucsd.py` | UCSD dataset | Table 3, Figs. 4, 6 |
| T07, T08 | `t07_prior_oaeca.py`, `t08_teacher_oacca.py` | Teacher inside OAECA-M and OACCA | Table 3, Figs. 2, 4, 6 |
| T09 | `t09_wearable.py` | Wearable dataset, wet and dry recordings | Table 3, Figs. 2, 4, 6 |
| T10 | `t10_window_curve.py` | Window lengths 0.3–1.0 s and ITR | Sec. 5.5, Fig. 5 |
| T11, T15 | `t11_dynamic_stopping.py`, `t11_seen_theta.py`, `t15_wearable_stopping.py` | Causal dynamic stopping; thresholds chosen on seen targets only (`results/t11/seen_theta.md`) | Sec. 4.2, 5.6, Table 6, Fig. S3 |
| T12 | `t12_stage_a.py`, `t12_stage_b.py` | Online msCCA, msTRCA and TDCA under the original protocol and in our protocol; teacher inside online TDCA | Sec. 4.3, Table 3 |
| T13 | `t13_prior_upgrade.py` | Higher-capacity zero-calibration priors | Table 4 |
| T14 | `t14_teacher_search.py` | Per-trial latency search in the teacher | Table 4, Supp. S4 |
| T16 | `t16_supplement.py` | Number of unseen targets, hyperparameters, number of source subjects | Sec. 5.10, Table 7, Fig. 8 |
| T17 | `t17_two_routes.py` | Label replacement × score fusion; accuracy of the pseudo-labels the hosts learn from | Sec. 5.2, 5.3, Table 5, Fig. 3 |
| T20 | `t20_group_a.py`, `t20_group_b.py`, `t20_group_c.py` | Prior fitted on all targets, speed–accuracy curves; imbalanced target use, controlled label accuracy; extrapolation beyond the seen band, prediction from source subjects | Sec. 5.10, Supp. S2, S3, S5 |
| T21 | `t21_electrode_check.py`, `t21_table3_fill.py` | Electrode index of the wearable dataset; training-free methods and tt-CCA on UCSD and the wearable dataset | Supp. S1, Fig. S1, Table 3 |
| E01 | `e01_eldbeta.py` | eldBETA | Table 3, Figs. 2–6, Sec. 5.1–5.7 |
| R02 | `r02_gain_interpolation.py` | pCIR against harmonic interpolation between neighboring seen frequencies | Not reported in the manuscript |
| R03 | `r03_first_presentation.py` | Unseen targets at their first and later presentations; bootstrap intervals | Sec. 5.1, 5.4 |
| | `paper_timing.py`, `paper_timing_long.py` | Computational cost | Sec. 5.11, Table 8 |

`wp1_feasibility.py`, `wp1_summarize.py`, `t02d_latent_cir.py` and `t02e_unlabeled_spatial.py` hold functions that the experiments above import; their own experiments are not reported in the manuscript.

Each script writes its summary tables to `results/<ID>/` and its per-trial predictions to `~/datasets_cache/SSVEP_derived/results/<ID>/`. Several experiments read predictions saved by earlier ones, so run them in the order of their IDs. Several experiments take hours.

## Data

All five datasets are public and are not redistributed here. The code expects them under `~/datasets_cache/SSVEP_raw/`:

| Dataset | Source | Expected files |
|---|---|---|
| Benchmark (Wang et al., 2017) | http://bci.med.tsinghua.edu.cn/download.html | `benchmark/mat/S1.mat` … `S35.mat`, `benchmark/_metadata/Freq_Phase.mat` |
| BETA (Liu et al., 2020) | same site | `beta/mat/S1.mat` … `S70.mat` |
| UCSD (Nakanishi et al., 2015) | https://github.com/mnakanishi/12JFPM_SSVEP, commit `2d4e281` | `12JFPM_SSVEP/data/s1.mat` … `s10.mat` |
| Wearable (Zhu et al., 2021) | https://doi.org/10.6084/m9.figshare.13560281 | `wearable/S001.mat` … `S102.mat` |
| eldBETA (Liu et al., 2022) | https://doi.org/10.6084/m9.figshare.18032669 | `eldbeta/epochs/S1.mat` … `S100.mat`, the epoch files inside `S{n}.tar.gz` |

UCSD trials are resampled from 256 to 250 Hz separately for each window, from the samples up to its end only, so no window contains later data (`ssvep1/ucsd.py`). UCSD windows start 135 ms after stimulus onset, whereas the time axis of the stimulus regressors starts at 140 ms on every dataset; the constant 5 ms offset is the same for source and test subjects and is absorbed by the fitted impulse response.

In the wearable dataset the electrode index documented as wet behaves as the dry recording, and vice versa (Supplementary Section S1); `ssvep1/wearable.py` uses the corrected assignment.

Preprocessed arrays are cached under `~/datasets_cache/SSVEP_derived/`. To use other locations, change `RAW` and `CACHE` at the top of `ssvep1/data.py` and `RAW` in `ssvep1/ucsd.py`, `ssvep1/wearable.py` and `ssvep1/eldbeta.py`.

Subjects are split into ten folds: Benchmark and BETA by `splits/10fold_subjects.csv`, UCSD by leaving one subject out, and the wearable dataset and eldBETA by subject number, with fold *k* testing the subjects whose (number − 1) mod 10 = *k*.

## Reproducing the tables and figures

```bash
pip install -r requirements.txt
python scripts/paper_tables.py                 # Table 3 from T05–T09, written to results/paper/
python scripts/paper_table3_significance.py    # significance marks of Table 3
python scripts/paper_table7_significance.py    # significance marks of Table 7
python scripts/paper_extra_tests.py            # further paired tests reported in Section 5
```

These read only `results/`, except `paper_extra_tests.py`, which also needs the per-trial predictions of T17 and E01. The rows of Table 3 for online msCCA, msTRCA and TDCA come from `results/t12/`, the remaining cells for UCSD and the wearable dataset from `results/t21/`, and the eldBETA column from `results/e01/`.

`scripts/paper_figures.py` writes Figs. 2, 4–6, 8, S1 and S2 to `results/paper/figs/`. Figs. 2, 5, 6, 8, S1 and S2 need only `results/`; to draw one of them alone, for example Fig. 5:

```bash
python -c "from scripts.paper_figures import fig_window_curves; fig_window_curves()"
```

Fig. 4 (learning curves) and Fig. 3 (pseudo-label accuracy, `scripts/paper_interpret.py`) need the per-trial predictions of the experiments. Fig. 7 (`scripts/paper_interpret.py`) and Fig. S3 (speed–accuracy curves, `python scripts/t20_group_a.py summarize`) also need the data.

Tests: `python -m pytest tests` from the repository root. They read the raw data and the preprocessed caches.

## Third-party code

* `ssvep1/online_ls.py` is a Python port of the MATLAB code of online msCCA, msTRCA and TDCA by Wang et al. (https://github.com/pikipity/Online-Adaptation-Framework-of-CA-based-SSVEP-Spatial-Filtering-Methods, commit `b87ac31`), MIT License, Copyright (c) 2026 Ze Wang; see `LICENSE-online-adaptation-framework`.
* `ssvep1/oacca.py` follows the MATLAB implementation of OACCA by Wong et al. (https://github.com/edwin465/SSVEP-OACCA, commit `50892d9`), which is distributed under the GNU General Public License v3.0.

## License

Code: GNU General Public License v3.0 (see `LICENSE`), because `ssvep1/oacca.py` follows GPL-3.0 code. The MIT notice of the code ported in `ssvep1/online_ls.py` is kept in `LICENSE-online-adaptation-framework`. The data belong to their authors and follow their terms.
