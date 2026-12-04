"""GateNet c12 at 160x128 (hw-suite P6 unit gatenet_160): the RiskyBird gate detector deployed by racing_int8
(QAT float module of gatenet_c12_160_e50_v2, BN folded, split head). Architecture vendored from the detector agent's
gates/det/model.py (GateNet, c = 12, split_head = True); the module is plain Conv2d / ReLU / nearest x2 upsample / cat.

Weights: MODELBLASTER_GATENET_CKPT (default: the suite-ports export of
/scratch2/dima/riskybird_int8_final/det/qat_pc_v2/qat_float.pt as a state dict). Forward returns the tuple
(heatmap logits (1, 4, 32, 40), PAFs (1, 8, 32, 40)). Input: (1, 1, 128, 160) grayscale in [0, 1].
MODELBLASTER_GATENET_CALIB=<file.npy> (N x 1 x 128 x 160 float32): get_sample_input() returns its first frame.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

_CKPT = "/scratch2/dima/suite_ports/p6nets/models/gatenet_160_qat_sd.pt"


def _cbr(ci, co, s):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1), nn.ReLU(inplace=True))


class GateNet(nn.Module):
    def __init__(self, c: int = 12):
        super().__init__()
        self.split_head = True
        self.e0 = _cbr(1, c, 2)
        self.e1 = nn.Sequential(_cbr(c, 2 * c, 2), _cbr(2 * c, 2 * c, 1))
        self.e2 = nn.Sequential(_cbr(2 * c, 4 * c, 2), _cbr(4 * c, 4 * c, 1))
        self.e3 = nn.Sequential(_cbr(4 * c, 8 * c, 2), _cbr(8 * c, 8 * c, 1), _cbr(8 * c, 8 * c, 1))
        self.up = nn.Upsample(scale_factor=2.0, mode="nearest")
        self.d2 = _cbr(12 * c, 4 * c, 1)
        self.d1 = _cbr(6 * c, 2 * c, 1)
        self.d0 = _cbr(3 * c, c, 1)
        self.head_hm = nn.Conv2d(c, 4, 1)
        self.head_paf = nn.Conv2d(c, 8, 1)

    def forward(self, x):
        x0 = self.e0(x)
        x1 = self.e1(x0)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        y = self.d2(torch.cat([self.up(x3), x2], 1))
        y = self.d1(torch.cat([self.up(y), x1], 1))
        y = self.d0(torch.cat([self.up(y), x0], 1))
        return self.head_hm(y), self.head_paf(y)


def get_model(seed: int = 0):
    m = GateNet(12)
    d = torch.load(os.environ.get("MODELBLASTER_GATENET_CKPT", _CKPT), map_location="cpu", weights_only=False)
    m.load_state_dict(d["state_dict"])
    return m.eval()


def _calib():
    p = os.environ.get("MODELBLASTER_GATENET_CALIB")
    return np.load(p).astype(np.float32) if p else None


def get_sample_input(seed: int = 1):
    c = _calib()
    if c is not None:
        return torch.from_numpy(c[:1].copy())
    return torch.rand(1, 1, 128, 160, generator=torch.Generator().manual_seed(seed))


def get_calibration_samples(n: int):
    c = _calib()
    if c is None:
        return [get_sample_input(i + 1) for i in range(n)]
    idx = np.linspace(0, len(c) - 1, n).round().astype(int)
    return [torch.from_numpy(c[i:i + 1].copy()) for i in idx]


__all__ = ["get_model", "get_sample_input", "get_calibration_samples"]
