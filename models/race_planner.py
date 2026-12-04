"""Racing image planner (hw-suite P6 unit race_planner = drone_race "race_planner"): planner S, 96 x 128 grayscale
image + 24-d state -> (cost (1, 3), traj (1, 180)), checkpoint rl_img_s1_final (the racing_int8 deployable planner).
Architecture vendored from the planner agent's planner/model.py (Planner size S, use_image = True).

Weights: MODELBLASTER_RACE_PLANNER_CKPT (default: the suite-ports state-dict export of
/scratch2/dima/riskybird_rl/eval/ckpts/rl_img_s1_final.pt). Two graph inputs (img, state), packed in that order.
MODELBLASTER_RACE_PLANNER_CALIB=<file.npz> with arrays img (N,1,96,128) and state (N,24): sample = its first record.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

_CKPT = "/scratch2/dima/suite_ports/p6nets/models/race_planner_sd.pt"
STATE_DIM, K, N_WP = 24, 3, 10


class Planner(nn.Module):
    def __init__(self, img_hw=(96, 128)):
        super().__init__()
        ch, extra, fc = (16, 32, 48, 64, 96), (1, 1, 1, 1, 0), 256
        layers, cin = [], 1
        for i, (c, e) in enumerate(zip(ch, extra)):
            ks = 5 if i == 0 else 3
            layers += [nn.Conv2d(cin, c, ks, stride=2, padding=ks // 2), nn.ReLU()]
            for _ in range(e):
                layers += [nn.Conv2d(c, c, 3, stride=1, padding=1), nn.ReLU()]
            cin = c
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, 1, *img_hw)).numel()
        self.img_fc = nn.Sequential(nn.Linear(n_flat, fc), nn.ReLU())
        self.st_fc = nn.Sequential(nn.Linear(STATE_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(fc + 128, fc), nn.ReLU(), nn.Linear(fc, fc), nn.ReLU())
        self.cost_out = nn.Linear(fc, K)
        self.traj_out = nn.Linear(fc, K * 6 * N_WP)

    def forward(self, img, state):
        s = self.st_fc(state)
        x = self.img_fc(torch.flatten(self.conv(img), 1))
        h = self.head(torch.cat([x, s], 1))
        return self.cost_out(h), self.traj_out(h)


def get_model(seed: int = 0):
    d = torch.load(os.environ.get("MODELBLASTER_RACE_PLANNER_CKPT", _CKPT), map_location="cpu", weights_only=False)
    assert d["size"] == "S" and d["use_image"], d.get("size")
    m = Planner(tuple(d["img_hw"]))
    m.load_state_dict(d["state_dict"])
    return m.eval()


def _calib():
    p = os.environ.get("MODELBLASTER_RACE_PLANNER_CALIB")
    return np.load(p) if p else None


def get_sample_input(seed: int = 1):
    c = _calib()
    if c is not None:
        return (torch.from_numpy(c["img"][:1].astype(np.float32)), torch.from_numpy(c["state"][:1].astype(np.float32)))
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(1, 1, 96, 128, generator=g), torch.randn(1, STATE_DIM, generator=g) * 0.5)


def get_calibration_samples(n: int):
    c = _calib()
    if c is None:
        return [get_sample_input(i + 1) for i in range(n)]
    idx = np.linspace(0, len(c["img"]) - 1, n).round().astype(int)
    return [(torch.from_numpy(c["img"][i:i + 1].astype(np.float32)), torch.from_numpy(c["state"][i:i + 1].astype(np.float32)))
            for i in idx]


__all__ = ["get_model", "get_sample_input", "get_calibration_samples"]
