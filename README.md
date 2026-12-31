# PILOT-SSVEP

English | [中文](README.zh-CN.md)

Code and summary results for the manuscript

> **PILOT: Calibration-free online SSVEP decoding at unseen frequencies with population stimulus priors**
> Jincheng Hu, Jiaxin Li, Ping Xie, Sha Wang, Mengchen Liu, Guoqian Jiang (Yanshan University)  
> Preprint: bioRxiv, https://doi.org/10.64898/2026.12.07.772147

A new user of an SSVEP brain–computer interface meets frequencies that no previous user has seen, and has only unlabeled trials. PILOT is a plug-in framework for existing online methods in this setting:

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
| T02 | `t02_mechanism.py`, `t02_summarize.py` | Shifting the test window by ±12 ms | Supp. S8 |
| T02b | `t02b_latency.py`, `t02b_summarize.py` | Latency-mismatch sweep and per-trial latency search | Supp. S8, Fig. S4 |
| T02f, T02h, T03 | `t02f_online_tta.py`, `t02h_reliable_pseudolabel.py`, `t03_beta_internal.py` | pCIR-OA with and without the prior, pseudo-label chosen between prior and FBCCA; one presentation order | Basis of R06 |
| T04 | `t04_cross_dataset.py` | Prior fitted on Benchmark, tested on BETA; one presentation order | Basis of R07 |
| T05 | `t05_baselines.py`, `t05_stage_b.py`, `t05_stage_c.py` | OACCA and OAECA-M under their original protocols; baselines on Benchmark and BETA | Supp. S2, Table 3, Figs. 4, S2 |
| T06 | `t06_ucsd.py` | UCSD dataset | Table 3, Figs. 4, S2 |
| T07, T08 | `t07_prior_oaeca.py`, `t08_teacher_oacca.py` | Teacher inside OAECA-M and OACCA | Table 3, Figs. 2, S2 |
| T09 | `t09_wearable.py` | Wearable dataset, wet and dry recordings | Table 3, Figs. 2, 4, S2, Supp. S8 |
| T10 | `t10_window_curve.py` | Window lengths 0.3–1.0 s and ITR | Sec. 5.5, Fig. 5, Supp. S5 |
| T11, T15 | `t11_dynamic_stopping.py`, `t11_seen_theta.py`, `t15_wearable_stopping.py` | Causal dynamic stopping for FBCCA, pCIR and OAECA-M on four datasets; thresholds chosen on seen targets only (`results/t11/seen_theta.md`) | Sec. 4.2, 5.6, Table 6, Supp. S6 |
| T12 | `t12_stage_a.py`, `t12_stage_b.py` | Online msCCA, msTRCA and TDCA under the original protocol and in our protocol; teacher inside online TDCA | Supp. S2, Tables 3, 5, Figs. 3–6 |
| T13 | `t13_prior_upgrade.py` | Higher-capacity zero-calibration priors | Sec. 5.2 |
| T14 | `t14_teacher_search.py` | Per-trial latency search in the teacher | Sec. 5.2, Supp. S8 |
| T16 | `t16_supplement.py` | Number of unseen targets, hyperparameters, number of source subjects | Sec. 5.8, Tables 4, 7, Fig. 7 |
| T17 | `t17_two_routes.py` | Label replacement × score fusion; accuracy of the pseudo-labels the hosts learn from | Sec. 5.3, Table 5, Fig. 3 |
| T20 | `t20_group_a.py`, `t20_group_b.py`, `t20_group_c.py` | Prior fitted on all targets; imbalanced target use, controlled label accuracy; extrapolation beyond the seen band, prediction from source subjects | Sec. 5.8, Supp. S4, S8 |
| T21 | `t21_electrode_check.py`, `t21_table3_fill.py` | Electrode index of the wearable dataset; training-free methods and tt-CCA on UCSD and the wearable dataset | Supp. S1, Fig. S1, Table 3 |
| E01 | `e01_eldbeta.py` | eldBETA | Table 3, Figs. 2–5, S2, Sec. 5.1–5.6 |
| R03 | `r03_first_presentation.py` | Unseen targets at their first and later presentations; bootstrap intervals | Sec. 5.4, Supp. S3 |
| R04 | `r04_closed_set.py` | ott-CCA and CSSFT on UCSD, the wearable dataset and eldBETA | Sec. 5.1, Table 3 |
| R04 | `r04_zero_check.py` | tt-CCA with source templates for all targets and with subsets of candidates | Sec. 5.1, Supp. S2 |
| R05 | `r05_ablation_cells.py` | BETA without the low-rank kernel offset; score fusion alone in online TDCA on eldBETA | Tables 4, 5 |
| R06 | `r06_ablation_ten_orders.py` | Teacher without the prior, without adaptation and without label selection, alone and inside OAECA-M, over ten presentation orders | Sec. 5.2, Table 4 |
| R07 | `r07_cross_dataset_ten_orders.py` | Prior fitted on Benchmark, tested on BETA, over ten presentation orders | Supp. S8 |
| R08 | `r08_stopping_three_hosts.py` | Causal dynamic stopping for three hosts on five datasets | Sec. 5.6, Table 6, Supp. S6, Fig. S3 |
| R09 | `r09_sensitivity_otdca.py` | The settings of T16 with online TDCA as the host | Sec. 5.8, Table 7, Fig. 7 |
| R10 | `r10_label_selection.py` | Accuracy of the labels selected inside the teacher | Supp. S4 |
| | `paper_timing.py`, `paper_timing_long.py` | Computational cost | Sec. 5.9, Supp. S7 |

`wp1_feasibility.py`, `wp1_summarize.py`, `t02d_latent_cir.py` and `t02e_unlabeled_spatial.py` hold functions that the experiments above import; their own experiments are not reported in the manuscript.

Each script writes its summary tables to `results/<ID>/` and its per-trial predictions to `~/datasets_cache/SSVEP_derived/results/<ID>/`. Several experiments read predictions saved by earlier ones, so run the T experiments in the order of their IDs, then E01, then the R experiments. Several experiments take hours.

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

**Optional Benchmark metadata check.** The 40 classes are in keyboard order. For example, zero-based class 1 is 9 Hz and class 8 is 8.2 Hz. Sorting the frequencies would hide a swap between those classes. To check a cache without the raw data, save the [SSTIM transcription of the Wang et al. target table](https://raw.githubusercontent.com/w3c-cg/sstim/90a2675c02ab8a914ab216d1b247f20e508edbe8/static/ontology/instances/protocols/wang-2017-ssvep-40-target-speller.ttl) as `wang.ttl`. Run the following command with the path to your cache. It uses NumPy and requires RDFLib only for this check.

```sh
python scripts/check_benchmark_targets.py path/to/benchmark_tw0.5_norm5.npz wang.ttl
```

The script reads only `freqs` and `phases`. It compares radians modulo a full turn with the reference phases in cycles. Class 0 maps to target 01. This checks the lookup table alone. It cannot verify the order of the EEG trials.

Subjects are split into ten folds: Benchmark and BETA by `splits/10fold_subjects.csv`, UCSD by leaving one subject out, and the wearable dataset and eldBETA by subject number, with fold *k* testing the subjects whose (number − 1) mod 10 = *k*.

## Reproducing the tables and figures

```bash
pip install -r requirements.txt
python scripts/paper_tables.py                 # Table 3 from T05–T09, written to results/paper/
python scripts/paper_table3_significance.py    # significance marks of Table 3
python scripts/paper_result_tables.py          # comparisons in Sec. 5, Tables 4, 5 and 7, Supp. S3 and S5
python scripts/paper_all_pairs.py              # the 180 comparisons with existing methods in Sec. 5.1
python scripts/paper_stopping.py               # comparisons in Sec. 5.6, Supp. S6 and Fig. S3
python scripts/paper_extra_tests.py            # further paired tests reported in Sections 5 and 6 and Supp. S4
```

These read only `results/`, except `paper_result_tables.py`, `paper_stopping.py` and `paper_extra_tests.py`, which also need the per-trial predictions of T12, T17 and E01. The rows of Table 3 for online msCCA, msTRCA and TDCA come from `results/t12/`, those for ott-CCA and CSSFT from `results/t12/` and `results/r04/`, the remaining cells for UCSD and the wearable dataset from `results/t21/`, and the eldBETA column from `results/e01/`. Table 6 and its significance marks come from `results/r08/summary.csv` and `results/r08/comparisons.csv`.

`scripts/paper_figures.py` writes Figs. 2, 4, 5, 7, S1, S2 and S4 to `results/paper/figs/`. Figs. 2, 7, S1, S2 and S4 need only `results/`, and Figs. 4 and 5 also need the per-trial predictions; run `paper_extra_tests.py` and `paper_result_tables.py` before drawing Fig. S2. To draw one figure alone, for example Fig. S2:

```bash
python -c "from scripts.paper_figures import fig_prior_quality; fig_prior_quality()"
```

Fig. 3 (pseudo-label accuracy) and Fig. 6 (templates, spatial filters and gains per target) are drawn by `scripts/paper_interpret.py`; both need the per-trial predictions, and Fig. 6 also needs the data.

Tests: `python -m pytest tests` from the repository root. They read the raw data and the preprocessed caches.

## Citation

```bibtex
@article{hu2026pilot,
  title   = {PILOT: Calibration-free online SSVEP decoding at unseen frequencies with population stimulus priors},
  author  = {Hu, Jincheng and Li, Jiaxin and Xie, Ping and Wang, Sha and Liu, Mengchen and Jiang, Guoqian},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.07.772147}
}
```

## Third-party code

* `ssvep1/online_ls.py` is a Python port of the MATLAB code of online msCCA, msTRCA and TDCA by Wang et al. (https://github.com/pikipity/Online-Adaptation-Framework-of-CA-based-SSVEP-Spatial-Filtering-Methods, commit `b87ac31`), MIT License, Copyright (c) 2026 Ze Wang; see `LICENSE-online-adaptation-framework`.
* `ssvep1/oacca.py` follows the MATLAB implementation of OACCA by Wong et al. (https://github.com/edwin465/SSVEP-OACCA, commit `50892d9`), which is distributed under the GNU General Public License v3.0.

## License

Code: GNU General Public License v3.0 (see `LICENSE`), because `ssvep1/oacca.py` follows GPL-3.0 code. The MIT notice of the code ported in `ssvep1/online_ls.py` is kept in `LICENSE-online-adaptation-framework`. The data belong to their authors and follow their terms.
