"""vq-ports: Lite-Mono's stem as a probe (conv 3x3 s2 3 -> C, act, conv 3x3 C -> C, act, conv 3x3 C -> C, act) for the
HTP convk + fused-epilogue bug. MB_CC_C (48), MB_CC_H / MB_CC_W (192 / 352), MB_CC_ACT (gelu | relu), MB_CC_N (convs after the stem, 2)."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

C, H, W, N = (int(os.environ.get(k, d)) for k, d in (("MB_CC_C", 48), ("MB_CC_H", 192), ("MB_CC_W", 352), ("MB_CC_N", 2)))
ACT = os.environ.get("MB_CC_ACT", "gelu")


class P(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(5)
        self.c0 = nn.Conv2d(3, C, 3, 2, 1)
        self.cs = nn.ModuleList([nn.Conv2d(C, C, 3, 1, 1) for _ in range(N)])
        for m in [self.c0, *self.cs]:
            m.weight.data *= 0.6

    def forward(self, x):
        a = F.gelu if ACT == "gelu" else F.relu
        x = a(self.c0(x))
        for c in self.cs:
            x = a(c(x))
        return x


def get_model():
    return P().eval()


def sample(i):
    return torch.rand(1, 3, H, W, generator=torch.Generator().manual_seed(21 + i))


def get_sample_input():
    return sample(0)


def get_calibration_samples(n):
    return [sample(i) for i in range(n)]
