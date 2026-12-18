"""vq-ports: one scaled_dot_product_attention op (q, k, v [1, H, S, D], keys / values [1, H, T, D]) for probing the HTP
attention paths per shape. MB_SP_H, MB_SP_S, MB_SP_T (default S), MB_SP_D."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

H, S, D = (int(os.environ.get(k, d)) for k, d in (("MB_SP_H", 8), ("MB_SP_S", 60), ("MB_SP_D", 32)))
T = int(os.environ.get("MB_SP_T", S))


class P(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


def get_model():
    return P().eval()


def sample(i):
    g = torch.Generator().manual_seed(7 + i)
    return [torch.randn(1, H, S, D, generator=g), torch.randn(1, H, T, D, generator=g), torch.randn(1, H, T, D, generator=g)]


def get_sample_input():
    return sample(0)


def get_calibration_samples(n):
    return [sample(i) for i in range(n)]
