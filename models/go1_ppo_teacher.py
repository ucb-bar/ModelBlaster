"""Go1 PPO teacher for stairs / rubble (k3-rocky, scenario 1): the rsl_rl actor of `tea_free_1250.pt`.

    raw observation [1, 232] -> joint-target action [1, 12]

observation (the "free" variant, no clock; /scratch2/dima/loco_stairs_teacher/code/go1stairs.py, plant_eval.py):
gyro 3, gravity 3, joint pos - default 12, joint vel 12, last action 12 (= 42), command (vx, 0, wz) 3, height scan 187
(17 x 11 rays, trunk z - hit z - 0.30, clipped to [-0.6, 0.8]).

actor: obs normaliser (x - mean) / (std + 1e-2), then Linear 232-512, ELU, 512-256, ELU, 256-128, ELU, 128-12. The
normaliser is folded into the first linear (W0' = W0 / (std + 1e-2), b0' = b0 - W0' mean, float64, stored fp32), so
the graph takes the raw observation and matches plant_eval.TeacherMLP.act up to rounding. policies.Teacher cannot
load this checkpoint (it asserts 45/47 inputs).

env: MB_PPO_CKPT (default the tea_free_1250 path); MB_PPO_OBS, an .npz with `obs` [N, 232] (default the recorded
teacher observations of vq_stairs_port) for get_sample_input / get_calibration_samples. ELU lowers to ewise1 opcode 20:
run interp/ir_fixups.py on the IR before packing."""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

_CKPT = os.environ.get("MB_PPO_CKPT", "/scratch2/dima/loco_stairs_teacher/weights/tea_free_1250.pt")
_OBS = os.environ.get("MB_PPO_OBS", "/scratch2/dima/vq_stairs_port/data/tea_obs.npz")
OBS_DIM, ACT_DIM, HIDDEN = 232, 12, (512, 256, 128)


class PPOTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [OBS_DIM, *HIDDEN, ACT_DIM]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ELU(alpha=1.0))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def actor_state(ckpt: str = _CKPT) -> dict:
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    return {k: v for k, v in sd.items() if not k.startswith("distribution.")}


def get_model(seed: int = 0) -> PPOTeacher:
    sd = actor_state()
    mean = sd["obs_normalizer._mean"].double().reshape(-1)
    std = sd["obs_normalizer._std"].double().reshape(-1)
    w0, b0 = sd["mlp.0.weight"].double(), sd["mlp.0.bias"].double()
    w0f = w0 / (std + 1e-2)[None, :]
    lin = {k: v for k, v in sd.items() if k.startswith("mlp.")}
    lin["mlp.0.weight"] = w0f.float()
    lin["mlp.0.bias"] = (b0 - w0f @ mean).float()
    m = PPOTeacher()
    m.load_state_dict(lin, strict=True)
    m.eval()
    return m


def _obs() -> np.ndarray:
    return np.load(_OBS)["obs"].astype(np.float32)


def get_sample_input(seed: int = 1) -> torch.Tensor:
    """a recorded teacher observation (row 0); seeded N(0, 1) if the recording is missing"""
    if os.path.exists(_OBS):
        return torch.from_numpy(_obs()[:1].copy())
    return torch.randn(1, OBS_DIM, generator=torch.Generator().manual_seed(seed))


def get_calibration_samples(n: int) -> list[torch.Tensor]:
    o = _obs()
    idx = np.linspace(0, len(o) - 1, n).round().astype(int)
    return [torch.from_numpy(o[i:i + 1].copy()) for i in idx]


def get_int8_mixed_policy() -> dict:
    return {"base": "linear", "alpha": 0.5, "keep_fp32": []}
