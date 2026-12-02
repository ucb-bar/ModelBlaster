"""vq-lang-gd probe: the new kinds of models/gdino.py (msda encoder / decoder mode, row_gather, topk + index_select) at
small shapes, one op each, for the host reference and the board's per-op --check. MB_GDP_SHAPES=big: the encoder msda
at Grounding DINO's real level grid (20906 queries)."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from modelblaster.models.gdino import MSDA, RowGather, WAttn

BIG = os.environ.get("MB_GDP_SHAPES", "small") == "big"
SHAPES = [(94, 167), (47, 84), (24, 42), (12, 21)] if BIG else [(6, 10), (3, 5), (2, 3), (1, 2)]
NV = sum(h * w for h, w in SHAPES)
NQD = 900 if BIG else 7
H = 8
WA = [(1296, 3, 4), (84, 12, 4)] if BIG else [(6, 3, 2), (3, 2, 1)]     # (windows, heads, classes)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = MSDA(SHAPES, H, 4, 0)
        self.dec = MSDA(SHAPES, H, 4, 1)
        g = torch.Generator().manual_seed(3)
        idx = torch.randint(0, NV, (2 * NV,), generator=g)
        idx[::7] = -1
        idx[10:30] = torch.arange(20)                       # a run (merged descriptor)
        self.rg = RowGather(idx)
        self.wa = nn.ModuleList()
        for nw, hh, nc in WA:
            b = torch.randn(nc, hh, 49, 49, generator=g)
            b[1:, :, :, 40:] -= 100.0
            self.wa.append(WAttn(b, torch.randint(0, nc, (nw,), generator=g), hh, 32))

    def forward(self, value, off, awl, offd, awld, refl, qkv0, qkv1):
        aw = F.softmax(awl.reshape(NV, H, 16), -1).reshape(NV, H * 16)
        y = self.enc(value, off, aw)
        awd = F.softmax(awld.reshape(NQD, H, 16), -1).reshape(NQD, H * 16)
        yd = self.dec(value, offd, awd, torch.sigmoid(refl))
        r = self.rg(value)
        _, i = torch.topk(value[:, 0], 5)
        s = torch.index_select(value, 0, i)
        w0, w1 = self.wa[0](qkv0), self.wa[1](qkv1)
        return torch.cat([y.reshape(-1), yd.reshape(-1), r.reshape(-1), s.reshape(-1), w0.reshape(-1), w1.reshape(-1)]).reshape(1, -1)


def get_model():
    return Probe().eval()


def get_sample_input():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(NV, 256, generator=g), torch.randn(NV, 256, generator=g) * 3, torch.randn(NV, 128, generator=g),
            torch.randn(NQD, 256, generator=g) * 3, torch.randn(NQD, 128, generator=g), torch.randn(NQD, 4, generator=g),
            torch.randn(WA[0][0] * 49, 3 * WA[0][1] * 32, generator=g), torch.randn(WA[1][0] * 49, 3 * WA[1][1] * 32, generator=g)]


def get_calibration_samples(n):
    return [get_sample_input()]
