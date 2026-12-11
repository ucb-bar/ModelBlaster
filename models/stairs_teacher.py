"""Perceptive Go1 stairs teacher (loco-hybrid-stairs: mjlab Go1Stairs-Free PPO actor, iteration 1250) as one
FX-traceable pass, for extract_graph --quant fp32 and the f16 / NEON paths.

  obs [1, 232] raw actor input (gyro 3, projected gravity 3, joint pos - default 12, joint vel 12, last action 12,
  command (vx, 0, wz) 3, height scan 187) -> action [1, 12]

rsl_rl 5.x actor: obs normaliser (x - mean) / (std + 1e-2) (the frozen empirical normaliser of the checkpoint, as the
deployments in loco_stairs_teacher/code/plant_eval.py TeacherMLP and st_dagger.py), then Linear 232-512-256-128-12 with
ELU between the layers. MB_TEA_NORM selects the normaliser's form (numerics differ only by rounding):
  div  (default) explicit subtract and divide, as the deployment;
  mul  subtract, then multiply by 1 / (std + 1e-2) (fp32 reciprocal): an ewise2 mul, which the HTP glue runs (div does not);
  fold folded into the first linear in float64 (W' = W / den per input column, b' = b - W' mean), stored fp32: no
       elementwise ops before the MLP.
Environment: MB_TEA_CKPT (default /scratch2/dima/loco_stairs_teacher/weights/tea_free_1250.pt), MB_TEA_DATA (optional
.npz with `obs` [N, 232] recorded on the plant, for sample inputs; synthetic N(mean, std) otherwise)."""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = os.environ.get("MB_TEA_CKPT", "/scratch2/dima/loco_stairs_teacher/weights/tea_free_1250.pt")
NORM = os.environ.get("MB_TEA_NORM", "div")
DATA = os.environ.get("MB_TEA_DATA", "")


class Teacher(nn.Module):
    def __init__(self, sd):
        super().__init__()
        ks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        self.layers = nn.ModuleList()
        for i in ks:
            w = sd[f"mlp.{i}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(sd[f"mlp.{i}.bias"])
            self.layers.append(lin)
        self.register_buffer("mean", sd["obs_normalizer._mean"].reshape(1, -1).float().clone())
        self.register_buffer("den", (sd["obs_normalizer._std"].reshape(1, -1).float() + 1e-2).clone())
        self.register_buffer("inv", (1.0 / self.den).clone())
        self.norm = NORM
        if NORM == "fold":
            w0 = self.layers[0].weight.data.double() / self.den.double()
            self.layers[0].bias.data.copy_((self.layers[0].bias.data.double() - w0 @ self.mean.double()[0]).float())
            self.layers[0].weight.data.copy_(w0.float())

    def forward(self, obs):
        if self.norm == "fold":
            x = obs
        elif self.norm == "mul":
            x = (obs - self.mean) * self.inv
        else:
            x = (obs - self.mean) / self.den
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < len(self.layers) - 1:
                x = F.elu(x)
        return x


_C = {}


def get_model():
    if "m" not in _C:
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
        _C["m"] = Teacher(sd).eval()
    return _C["m"]


def samples(n: int, offset: int = 0) -> list[torch.Tensor]:
    m = get_model()
    if DATA:
        o = np.load(DATA)["obs"]
        return [torch.from_numpy(o[(offset + 37 * k) % len(o)][None].copy()) for k in range(n)]
    g = torch.Generator().manual_seed(300 + offset)
    return [m.mean + (m.den - 1e-2) * torch.randn(1, m.mean.shape[1], generator=g) for _ in range(n)]


def get_sample_input():
    return samples(1, 5)[0]


def get_calibration_samples(n: int) -> list:
    return samples(n, 11)


def check() -> dict:
    """vs the deployment's arithmetic (plant_eval.TeacherMLP.act): max |action difference| on sample inputs."""
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
    ks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    W = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in ks]
    worst = 0.0
    with torch.no_grad():
        for x0 in samples(16, 3):
            x = (x0 - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
            for i, (w, b) in enumerate(W):
                x = x @ w.T + b
                if i < len(W) - 1:
                    x = F.elu(x)
            worst = max(worst, float((get_model()(x0) - x).abs().max()))
    return {"max_abs_action_diff": worst}


if __name__ == "__main__":
    print(check())
