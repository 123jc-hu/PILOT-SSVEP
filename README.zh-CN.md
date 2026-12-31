# PILOT-SSVEP

[English](README.md) | 中文

本仓库是以下论文的代码和汇总结果：

> **PILOT: Calibration-free online SSVEP decoding at unseen frequencies with population stimulus priors**
> Jincheng Hu, Jiaxin Li, Ping Xie, Sha Wang, Mengchen Liu, Guoqian Jiang（燕山大学）  
> 预印本：bioRxiv，https://doi.org/10.64898/2026.12.07.772147

SSVEP 脑机接口的新用户会遇到此前所有用户都没见过的频率，而且只有无标签试次。PILOT 是面向这一场景、可接入现有在线方法的即插即用框架：

1. **群体先验（pCIR）：**在同一采集设置的其他用户、已见频率上拟合，由一个跨被试、跨刺激共享的空间滤波器和一个冲激响应生成已见频率之间的未见频率模板。
2. **在线适应（pCIR-OA）：**通过用户自己的空间滤波器和冲激响应的低秩偏移，用无标签试次适应新用户。
3. **教师：**宿主（OACCA、OAECA-M 或在线 TDCA）其余部分不变，用 pCIR-OA 的伪标签替换 CCA 伪标签，并把它的得分与宿主的得分融合。

全部结果为五个公开数据集（Benchmark、BETA、UCSD、一个可穿戴数据集和 eldBETA，共 317 名被试）上的离线因果回放。

## 目录

| 路径 | 内容 |
|---|---|
| `ssvep1/` | 数据读取与预处理、pCIR、各宿主方法和在线 TDCA 系列 |
| `scripts/` | 每个实验一个脚本（见下表），以及生成表和图的脚本（`paper_*.py`） |
| `tests/` | 针对容易悄悄出错的步骤的测试：试次与标签、频率与相位的对应，被试划分，拟合时排除测试被试和未见目标 |
| `results/` | 各实验的汇总表：逐被试准确率（`per_subject.csv`）、汇总和运行设置（`config.json`：划分、随机种子、未见目标） |
| `splits/` | Benchmark 和 BETA 的 10 折被试划分 |

代码注释和文档字符串是中文，函数名和变量名是英文。部分文档字符串提到的内部任务说明（`docs/tasks/`）不在本仓库中。

## 实验

| 编号 | 脚本 | 内容 | 论文位置 |
|---|---|---|---|
| T02 | `t02_mechanism.py`、`t02_summarize.py` | 测试窗平移 ±12 ms | 补充材料 S8 |
| T02b | `t02b_latency.py`、`t02b_summarize.py` | 延迟错配扫描与逐试次延迟搜索 | 补充材料 S8，图 S4 |
| T02f、T02h、T03 | `t02f_online_tta.py`、`t02h_reliable_pseudolabel.py`、`t03_beta_internal.py` | 有无先验的 pCIR-OA，在先验与 FBCCA 之间选择伪标签；一种呈现顺序 | R06 的基础 |
| T04 | `t04_cross_dataset.py` | 在 Benchmark 上拟合先验，在 BETA 上测试；一种呈现顺序 | R07 的基础 |
| T05 | `t05_baselines.py`、`t05_stage_b.py`、`t05_stage_c.py` | OACCA、OAECA-M 在原协议下的复现；Benchmark 和 BETA 上的基线 | 补充材料 S2，表 3，图 4、S2 |
| T06 | `t06_ucsd.py` | UCSD 数据集 | 表 3，图 4、S2 |
| T07、T08 | `t07_prior_oaeca.py`、`t08_teacher_oacca.py` | OAECA-M 和 OACCA 中的教师 | 表 3，图 2、S2 |
| T09 | `t09_wearable.py` | 可穿戴数据集，湿电极和干电极 | 表 3，图 2、4、S2，补充材料 S8 |
| T10 | `t10_window_curve.py` | 窗长 0.3–1.0 s 与 ITR | 第 5.5 节，图 5，补充材料 S5 |
| T11、T15 | `t11_dynamic_stopping.py`、`t11_seen_theta.py`、`t15_wearable_stopping.py` | FBCCA、pCIR 和 OAECA-M 在四个数据集上的因果动态停止；只用已见目标选阈值（`results/t11/seen_theta.md`） | 第 4.2、5.6 节，表 6，补充材料 S6 |
| T12 | `t12_stage_a.py`、`t12_stage_b.py` | 在线 msCCA、msTRCA、TDCA 在原协议和本文协议下的结果；在线 TDCA 中的教师 | 补充材料 S2，表 3、表 5，图 3–6 |
| T13 | `t13_prior_upgrade.py` | 容量更大的零校准先验 | 第 5.2 节 |
| T14 | `t14_teacher_search.py` | 教师中的逐试次延迟搜索 | 第 5.2 节，补充材料 S8 |
| T16 | `t16_supplement.py` | 未见目标数、超参数、源被试数 | 第 5.8 节，表 4、表 7，图 7 |
| T17 | `t17_two_routes.py` | 标签替换 × 得分融合；宿主实际学习所用伪标签的准确率 | 第 5.3 节，表 5，图 3 |
| T20 | `t20_group_a.py`、`t20_group_b.py`、`t20_group_c.py` | 用全部目标拟合的先验；目标使用不均衡、受控标签准确率；超出已见频段的外推、由源被试预测收益 | 第 5.8 节，补充材料 S4、S8 |
| T21 | `t21_electrode_check.py`、`t21_table3_fill.py` | 可穿戴数据集的电极索引；UCSD 和可穿戴数据集上的免训练方法与 tt-CCA | 补充材料 S1，图 S1，表 3 |
| E01 | `e01_eldbeta.py` | eldBETA | 表 3，图 2–5、S2，第 5.1–5.6 节 |
| R03 | `r03_first_presentation.py` | 未见目标首次呈现与之后呈现的准确率；bootstrap 区间 | 第 5.4 节，补充材料 S3 |
| R04 | `r04_closed_set.py` | UCSD、可穿戴数据集和 eldBETA 上的 ott-CCA 与 CSSFT | 第 5.1 节，表 3 |
| R04 | `r04_zero_check.py` | 全部目标都有源模板以及候选目标为子集时的 tt-CCA | 第 5.1 节，补充材料 S2 |
| R05 | `r05_ablation_cells.py` | BETA 上去掉低秩核偏移；eldBETA 上在线 TDCA 只融合得分 | 表 4、表 5 |
| R06 | `r06_ablation_ten_orders.py` | 去掉先验、在线自适应或标签选择的教师，单独使用和接入 OAECA-M，十种呈现顺序 | 第 5.2 节，表 4 |
| R07 | `r07_cross_dataset_ten_orders.py` | 在 Benchmark 上拟合先验，在 BETA 上测试，十种呈现顺序 | 补充材料 S8 |
| R08 | `r08_stopping_three_hosts.py` | 三种宿主在五个数据集上的因果动态停止 | 第 5.6 节，表 6，补充材料 S6，图 S3 |
| R09 | `r09_sensitivity_otdca.py` | 以在线 TDCA 为宿主运行 T16 的各项设置 | 第 5.8 节，表 7，图 7 |
| R10 | `r10_label_selection.py` | 教师内部所选标签的正确率 | 补充材料 S4 |
| | `paper_timing.py`、`paper_timing_long.py` | 计算开销 | 第 5.9 节，补充材料 S7 |

`wp1_feasibility.py`、`wp1_summarize.py`、`t02d_latent_cir.py` 和 `t02e_unlabeled_spatial.py` 中有上述实验调用的函数；这几个脚本自身的实验没有写进论文。

每个脚本把汇总表写到 `results/<编号>/`，把逐试次预测写到 `~/datasets_cache/SSVEP_derived/results/<编号>/`。部分实验读取前面实验保存的预测，因此请先按编号顺序运行 T 系列，再运行 E01，最后运行 R 系列。有些实验需要数小时。

## 数据

五个数据集均为公开数据，本仓库不再分发。代码默认它们位于 `~/datasets_cache/SSVEP_raw/` 下：

| 数据集 | 来源 | 文件位置 |
|---|---|---|
| Benchmark（Wang 等，2017） | http://bci.med.tsinghua.edu.cn/download.html | `benchmark/mat/S1.mat` … `S35.mat`，`benchmark/_metadata/Freq_Phase.mat` |
| BETA（Liu 等，2020） | 同上 | `beta/mat/S1.mat` … `S70.mat` |
| UCSD（Nakanishi 等，2015） | https://github.com/mnakanishi/12JFPM_SSVEP，提交 `2d4e281` | `12JFPM_SSVEP/data/s1.mat` … `s10.mat` |
| 可穿戴数据集（Zhu 等，2021） | https://doi.org/10.6084/m9.figshare.13560281 | `wearable/S001.mat` … `S102.mat` |
| eldBETA（Liu 等，2022） | https://doi.org/10.6084/m9.figshare.18032669 | `eldbeta/epochs/S1.mat` … `S100.mat`，即各 `S{n}.tar.gz` 中的 epoch 文件 |

UCSD 的试次按窗长分别从 256 Hz 重采样到 250 Hz，只用截至窗末的采样点，任何时窗都不含更晚的数据（`ssvep1/ucsd.py`）。UCSD 的时窗从刺激开始后 135 ms 起，而所有数据集上刺激回归量的时间轴都从 140 ms 起；这 5 ms 的固定偏移对源被试和测试被试相同，由拟合的冲激响应吸收。

可穿戴数据集中，文档标注为湿电极的电极索引实际表现为干电极记录，反之亦然（补充材料第 S1 节）；`ssvep1/wearable.py` 使用更正后的对应关系。

预处理后的数组缓存在 `~/datasets_cache/SSVEP_derived/`。如需使用其他位置，修改 `ssvep1/data.py` 开头的 `RAW` 和 `CACHE`，以及 `ssvep1/ucsd.py`、`ssvep1/wearable.py`、`ssvep1/eldbeta.py` 中的 `RAW`。

**可选的 Benchmark 元数据检查。** 40 个类别按键盘顺序排列。从 0 开始计数，第 1 类为 9 Hz，第 8 类为 8.2 Hz。对频率排序会掩盖这两个类别互换的问题。无需原始数据即可核对缓存。请将 [SSTIM 整理的 Wang 等人的目标表](https://raw.githubusercontent.com/w3c-cg/sstim/90a2675c02ab8a914ab216d1b247f20e508edbe8/static/ontology/instances/protocols/wang-2017-ssvep-40-target-speller.ttl) 保存为 `wang.ttl`。将下方路径改为已有缓存的路径并运行命令。脚本使用 NumPy，只有这项检查需要额外安装 RDFLib。

```sh
python scripts/check_benchmark_targets.py path/to/benchmark_tw0.5_norm5.npz wang.ttl
```

脚本只读取 `freqs` 和 `phases`，将弧度换算为周期数后按整周期取模比较。类别 0 对应目标 01。此检查只核对目标表，无法验证脑电试次的顺序。

被试分为 10 折：Benchmark 和 BETA 按 `splits/10fold_subjects.csv`，UCSD 每次留出一名被试，可穿戴数据集和 eldBETA 按被试编号划分，第 *k* 折测试 (编号 − 1) mod 10 = *k* 的被试。

## 复现表和图

```bash
pip install -r requirements.txt
python scripts/paper_tables.py                 # 由 T05–T09 生成表 3，写到 results/paper/
python scripts/paper_table3_significance.py    # 表 3 的显著性标记
python scripts/paper_result_tables.py          # 第 5 节的比较、表 4、5、7，补充材料 S3 和 S5
python scripts/paper_all_pairs.py              # 第 5.1 节中与现有方法的 180 项比较
python scripts/paper_stopping.py               # 第 5.6 节的比较，补充材料 S6 和图 S3
python scripts/paper_extra_tests.py            # 第 5、6 节和补充材料 S4 中的其他配对检验
```

以上脚本只读取 `results/`，只有 `paper_result_tables.py`、`paper_stopping.py` 和 `paper_extra_tests.py` 还需要 T12、T17 和 E01 的逐试次预测。表 3 中在线 msCCA、msTRCA、TDCA 的行来自 `results/t12/`，ott-CCA 和 CSSFT 的行来自 `results/t12/` 和 `results/r04/`，UCSD 和可穿戴数据集上其余的格子来自 `results/t21/`，eldBETA 一列来自 `results/e01/`。表 6 及其显著性标记来自 `results/r08/summary.csv` 和 `results/r08/comparisons.csv`。

`scripts/paper_figures.py` 把图 2、4、5、7、S1、S2 和 S4 写到 `results/paper/figs/`。其中图 2、7、S1、S2、S4 只需要 `results/`，图 4、5 还需要逐试次预测；画图 S2 之前先运行 `paper_extra_tests.py` 和 `paper_result_tables.py`。单独生成某一张图，例如图 S2：

```bash
python -c "from scripts.paper_figures import fig_prior_quality; fig_prior_quality()"
```

图 3（伪标签准确率）和图 6（模板、空间滤波器和逐目标收益）由 `scripts/paper_interpret.py` 生成，都需要逐试次预测，图 6 还需要原始数据。

测试：在仓库根目录运行 `python -m pytest tests`。测试会读取原始数据和预处理缓存。

## 引用

```bibtex
@article{hu2026pilot,
  title   = {PILOT: Calibration-free online SSVEP decoding at unseen frequencies with population stimulus priors},
  author  = {Hu, Jincheng and Li, Jiaxin and Xie, Ping and Wang, Sha and Liu, Mengchen and Jiang, Guoqian},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.07.772147}
}
```

## 第三方代码

* `ssvep1/online_ls.py` 是 Wang 等在线 msCCA、msTRCA、TDCA 的 MATLAB 代码（https://github.com/pikipity/Online-Adaptation-Framework-of-CA-based-SSVEP-Spatial-Filtering-Methods，提交 `b87ac31`）的 Python 移植，原代码为 MIT 许可，Copyright (c) 2026 Ze Wang，见 `LICENSE-online-adaptation-framework`。
* `ssvep1/oacca.py` 按 Wong 等的 OACCA MATLAB 实现（https://github.com/edwin465/SSVEP-OACCA，提交 `50892d9`）编写，原代码采用 GNU General Public License v3.0。

## 许可

代码：GNU General Public License v3.0（见 `LICENSE`），因为 `ssvep1/oacca.py` 依据的原代码采用 GPL-3.0。`ssvep1/online_ls.py` 所移植代码的 MIT 许可声明保留在 `LICENSE-online-adaptation-framework` 中。数据归各自作者所有，遵循其使用条款。
