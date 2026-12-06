"""刺激条件化 SSVEP 解码器（SCNet）。

把识别写成“EEG 与刺激编码的匹配”，不再是固定类别的分类：
- EEG 编码器 f：每个子带各有 D 个跨被试共享的空间滤波器（可选再加一层时域卷积），
  输出 Z ∈ R^{K×D×T}。
- 刺激编码器 g：输入候选目标的刺激谐波 sin/cos(h(2πft+φ))，h=1..H，时间从刺激开始算起；
  经过一层线性时不变卷积（核长 L，覆盖 0–(L-1)/FS 秒的延迟），输出该目标的预测响应
  R ∈ R^{K×D×T}。对正弦输入而言，g 等价于学习一个随频率平滑变化的增益和相位响应，
  所以可以推广到训练时没见过的频率和相位。
- 得分：逐子带、逐潜变量的 Pearson 相关（带符号，因此能利用相位信息），
  按子带权重加权求和后乘以温度。
候选集合可以任意更换：训练时用见过的目标，测试时用全部 40 个。
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import FS, LATENCY

HARMONIC_DELAYS = (0.0,) * 5  # T18：各谐波回归量的延迟 δ_h（s），u_h(τ − δ_h)；只在 T18 的对齐上下文里临时改动


def stimulus_harmonics(freqs, phases, n, kernel, n_harm):
    """返回 (候选数, 2H, n+kernel-1)。第 j 个样本对应刺激后 LATENCY + (j-kernel+1)/FS 秒。

    窗口开始之前的部分按稳态延续正弦计算，没有补零。
    """
    t = LATENCY + (np.arange(n + kernel - 1) - (kernel - 1)) / FS
    out = []
    for f, p in zip(freqs, phases):
        args = [2 * np.pi * f * (t - HARMONIC_DELAYS[h - 1]) + p for h in range(1, n_harm + 1)]
        out.append(np.concatenate([[np.sin(h * a), np.cos(h * a)] for h, a in enumerate(args, 1)]))
    return torch.tensor(np.stack(out), dtype=torch.float32)


def _zn(a):
    a = a - a.mean(-1, keepdim=True)
    return a / (a.norm(dim=-1, keepdim=True) + 1e-6)


class SCNet(nn.Module):
    def __init__(self, n_bands=5, n_ch=9, n_latent=8, n_harm=5, kernel=90, encoder="lin", dropout=0.25,
                 train_band_weights=True, nonlinear_stimulus=False):
        super().__init__()
        self.k, self.d, self.kernel, self.n_harm = n_bands, n_latent, kernel, n_harm
        self.spatial = nn.Parameter(torch.randn(n_bands, n_latent, n_ch) / math.sqrt(n_ch))
        self.encoder = encoder
        kd = n_bands * n_latent
        if encoder == "deep":
            self.temporal = nn.Sequential(
                nn.Conv1d(kd, kd, 15, padding=7, groups=n_bands), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(kd, kd, 1, groups=n_bands))
        self.drop = nn.Dropout(dropout)
        if nonlinear_stimulus:
            self.stim = nn.Sequential(nn.Conv1d(2 * n_harm, 64, kernel), nn.GELU(), nn.Conv1d(64, kd, 1))
        else:
            self.stim = nn.Conv1d(2 * n_harm, kd, kernel, bias=False)
        w = torch.arange(1, n_bands + 1, dtype=torch.float32) ** -1.25 + 0.25
        self.band_w = nn.Parameter(torch.log(torch.expm1(w)), requires_grad=train_band_weights)
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_eeg(self, x):                       # x: (B, K, C, T)
        z = torch.einsum("bkct,kdc->bkdt", self.drop(x), self.spatial)
        if self.encoder == "deep":
            b, k, d, t = z.shape
            z = z + self.temporal(z.reshape(b, k * d, t)).reshape(b, k, d, t)
        return _zn(z)

    def encode_stim(self, harm):                   # harm: (N, 2H, T+L-1)
        r = self.stim(harm)                        # (N, K*D, T)
        return _zn(r.reshape(r.shape[0], self.k, self.d, -1))

    def forward(self, x, harm, return_bands=False):
        rho = torch.einsum("bkdt,nkdt->bnkd", self.encode_eeg(x), self.encode_stim(harm))
        weighted = rho.mean(-1) * F.softplus(self.band_w)
        temperature = self.log_scale.exp()
        total = weighted.sum(-1) * temperature
        if return_bands:
            return total, (weighted * temperature).transpose(1, 2)
        return total
