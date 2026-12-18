"""vq-ports: one conv2d (KxK, stride 1, pad K // 2) + activation, for probing the HTP conv16 paths (convk + fused
epilogue). MB_CP_IC, MB_CP_OC, MB_CP_H, MB_CP_W, MB_CP_K (3), MB_CP_ACT (gelu | relu | silu | sigmoid | none)."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IC, OC, H, W, K = (int(os.environ.get(k, d)) for k, d in (("MB_CP_IC", 48), ("MB_CP_OC", 48), ("MB_CP_H", 96), ("MB_CP_W", 176), ("MB_CP_K", 3)))
ACT = os.environ.get("MB_CP_ACT", "gelu")


class P(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.c = nn.Conv2d(IC, OC, K, 1, K // 2)
        self.c.weight.data *= 0.5

    def forward(self, x):
        y = self.c(x)
        return {"gelu": F.gelu, "relu": F.relu, "silu": F.silu, "sigmoid": torch.sigmoid, "none": lambda t: t}[ACT](y)


def get_model():
    return P().eval()


def sample(i):
    return torch.randn(1, IC, H, W, generator=torch.Generator().manual_seed(11 + i))


def get_sample_input():
    return sample(0)


def get_calibration_samples(n):
    return [sample(i) for i in range(n)]
