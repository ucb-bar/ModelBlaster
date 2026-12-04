"""ViPlanner-lite (k1-lightrung, 2026-12-03) as a ModelBlaster --model: the published ViPlanner (models/viplanner.py,
FoldedDual) with the semantic encoder on a smaller semantic image, no retraining.

Inputs: depth [1, 1, 360, 640] (as viplanner), sem [1, 3, SH, SW] (the ViPlanner colour image resized nearest to
MB_VIPL_SEM_HW, default 180x320, done by the caller), goal [1, 3]. The semantic encoder's feature map (SH/32 x SW/32,
6 x 10 at 180x320) is resized to the decoder's 12 x 20 grid (MB_VIPL_UP: "nearest" (default, an exact 2x repeat at
180x320) or "bilinear", align_corners False). Outputs as viplanner: keypoints [1, 5, 3], fear [1, 1].
MB_VIPL_SEM_HW = 360x640 is the published network. Offline (k1-lightrung x3_eval.py, EVAL-X3, fp32): 180x320 moves
the plan 1.8 cm mean vs the full network on R2 inputs.
Env as models/viplanner.py: MB_VIPL_CKPT (required), MB_VIPL_INPUTS (npz, frames 0..7 calibrate), MB_VIPL_SAMPLE.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from modelblaster.models import viplanner as VP

SH, SW = (int(v) for v in os.environ.get("MB_VIPL_SEM_HW", "180x320").split("x"))
UP = os.environ.get("MB_VIPL_UP", "nearest")
_M = {}


class LiteSem(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, depth, sem, goal):
        xd = self.m.encoder_depth(depth)
        xs = self.m.encoder_sem(sem)
        if tuple(xs.shape[-2:]) != tuple(xd.shape[-2:]):
            if UP == "nearest":
                xs = F.interpolate(xs, size=xd.shape[-2:], mode="nearest")
            else:
                xs = F.interpolate(xs, size=xd.shape[-2:], mode="bilinear", align_corners=False)
        return self.m.decoder(torch.cat((xd, xs), dim=1), goal)


def get_model():
    if "m" not in _M:
        _M["m"] = LiteSem(VP.FoldedDual(VP.reference_model())).eval()
    return _M["m"]


def _lite(x):
    x[1] = F.interpolate(x[1], size=(SH, SW), mode="nearest")
    return x


def get_sample_input():
    return _lite(VP.frame(VP.SAMPLE))


def get_calibration_samples(n):
    return [_lite(VP.frame(i)) for i in range(n)]


def get_int8_mixed_policy():
    return VP.get_int8_mixed_policy()
