"""E2 wrist encoder: raw 60 s wrist window -> 256-d embedding. No hand-crafted features on this path.

Input tensors per window (built by data.py):
  eda [B, 2, 240]   4 Hz: log1p(EDA in uS) (absolute level) and EDA / person reference - 1 (relative level)
  bvp [B, 1, 1920]  32 Hz (resampled from 64 Hz), z-scored within the window (amplitude is arbitrary)
  acc [B, 4, 1920]  32 Hz: x, y, z in g and the magnitude
Architecture: one small 1-D CNN per signal, each reduced to 30 time tokens (2 s each), fused per token,
2 transformer layers, attention pooling -> 256-d embedding (LayerNorm). About 0.6M parameters.
Training heads and losses live in research/e2/encoder.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EMB_DIM = 256
N_TOKENS = 30


def conv_block(c_in, c_out, k, stride):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2), nn.BatchNorm1d(c_out), nn.GELU())


class Branch(nn.Module):
    """1-D CNN that maps [B, C, T] to [B, d, N_TOKENS]."""

    def __init__(self, c_in, d, strides):
        super().__init__()
        chans = [c_in, 32, 48, 64, d][: len(strides) + 1]
        chans[-1] = d
        self.net = nn.Sequential(*[conv_block(chans[i], chans[i + 1], 7 if i == 0 else 5, s) for i, s in enumerate(strides)])

    def forward(self, x):
        return F.adaptive_avg_pool1d(self.net(x), N_TOKENS)


class WristEncoder(nn.Module):
    def __init__(self, d=128, emb=EMB_DIM, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.eda = Branch(2, 64, [2, 2, 2])          # 240 -> 30
        self.bvp = Branch(1, 64, [4, 4, 2, 2])       # 1920 -> 30
        self.acc = Branch(4, 32, [4, 4, 2, 2])       # 1920 -> 30
        self.fuse = nn.Linear(64 + 64 + 32, d)
        self.pos = nn.Parameter(torch.zeros(1, N_TOKENS, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.attn = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, emb), nn.LayerNorm(emb))

    def tokens(self, eda, bvp, acc):
        t = torch.cat([self.eda(eda), self.bvp(bvp), self.acc(acc)], 1).transpose(1, 2)  # [B, 30, 160]
        return self.tf(self.fuse(t) + self.pos)

    def forward(self, eda, bvp, acc):
        h = self.tokens(eda, bvp, acc)
        w = torch.softmax(self.attn(h), 1)
        return self.out((w * h).sum(1))


def count_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    enc = WristEncoder()
    e, b, a = torch.randn(8, 2, 240), torch.randn(8, 1, 1920), torch.randn(8, 4, 1920)
    print(enc(e, b, a).shape, f"{count_params(enc) / 1e6:.2f}M params")
