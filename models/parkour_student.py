"""Vision-parkour depth student (Extreme-Parkour style, Isaaclab_Parkour Go2 student architecture) as ModelBlaster
--models, rebuilt in plain torch from the ONNX exports of the loco-hybrid env agent
(/scratch2/dima/loco_hybrid/sim/parkour_track/student_untrained: depth_encoder.onnx, depth_actor.onnx; RANDOM weights,
compute / porting only). Only the ONNX initializers are read (no code of the GPL repository is used or vendored).

  MB_PK_NET  enc   depth encoder: depth (1, 58, 87) d/2 - 0.5, prop (1, 53), h (1, 512) -> latent_yaw (1, 34), h_out (1, 512)
                   conv 5x5 1->32, maxpool 2, ELU, conv 3x3 32->64, ELU, flatten 62400, FC 128 ELU, FC 32 ELU,
                   cat prop -> MLP 85 -> 128 ELU -> 32, GRU cell 32 -> 512 (PyTorch / ONNX linear_before_reset form),
                   FC 512 -> 34, tanh
             actor depth actor: obs (1, 753), latent (1, 32) -> action (1, 12); history encoder over obs[-530:]
                   (10 x 53: FC 30 ELU, conv1d 4/2 30->20 ELU, conv1d 2 20->10 ELU, FC 30->20 ELU), MLP 114 -> 512 ->
                   256 -> 128 -> 12 (ELU)
  MB_PK_DIR  the ONNX directory (default above)
The GRU is written out as one cell step (gates as linears + sigmoid / tanh) so every backend sees plain kinds."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NET = os.environ.get("MB_PK_NET", "enc")
DIR = os.environ.get("MB_PK_DIR", "/scratch2/dima/loco_hybrid/sim/parkour_track/student_untrained")
_M = {}


def _inits(name):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(os.path.join(DIR, name))
    return {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in m.graph.initializer}


def _lin(w, b):
    l = nn.Linear(w.shape[1], w.shape[0])
    l.weight.data, l.bias.data = w.float().clone(), b.float().clone()
    return l


class Encoder(nn.Module):
    def __init__(self, W):
        super().__init__()
        p = "m.base_backbone.image_compression."
        self.c0 = nn.Conv2d(1, 32, 5); self.c0.weight.data, self.c0.bias.data = W[p + "0.weight"], W[p + "0.bias"]
        self.c3 = nn.Conv2d(32, 64, 3); self.c3.weight.data, self.c3.bias.data = W[p + "3.weight"], W[p + "3.bias"]
        self.pool = nn.MaxPool2d(2, 2)
        self.f6 = _lin(W[p + "6.weight"], W[p + "6.bias"])
        self.f8 = _lin(W[p + "8.weight"], W[p + "8.bias"])
        self.m0 = _lin(W["m.combination_mlp.0.weight"], W["m.combination_mlp.0.bias"])
        self.m2 = _lin(W["m.combination_mlp.2.weight"], W["m.combination_mlp.2.bias"])
        self.o0 = _lin(W["m.output_mlp.0.weight"], W["m.output_mlp.0.bias"])
        # ONNX GRU: W [1, 3H, I], R [1, 3H, H], B [1, 6H] (Wb | Rb), gate order z, r, h
        Wx, Rh, B = W["onnx::GRU_126"][0], W["onnx::GRU_127"][0], W["onnx::GRU_128"][0]
        H = Rh.shape[1]
        self.H = H
        g = lambda t, i: t[i * H:(i + 1) * H]
        self.xz, self.xr, self.xn = (_lin(g(Wx, i), g(B[:3 * H], i)) for i in range(3))
        self.hz, self.hr, self.hn = (_lin(g(Rh, i), g(B[3 * H:], i)) for i in range(3))

    def forward(self, depth, prop, h):
        x = depth.reshape(1, 1, 58, 87)
        x = F.elu(self.pool(self.c0(x)))
        x = F.elu(self.c3(x))
        x = x.reshape(1, 62400)
        x = F.elu(self.f8(F.elu(self.f6(x))))
        x = self.m2(F.elu(self.m0(torch.cat([x, prop], dim=1))))
        z = torch.sigmoid(self.xz(x) + self.hz(h))
        r = torch.sigmoid(self.xr(x) + self.hr(h))
        n = torch.tanh(self.xn(x) + r * self.hn(h))
        h2 = (1.0 - z) * n + z * h
        return torch.tanh(self.o0(h2)), h2


class Actor(nn.Module):
    def __init__(self, W):
        super().__init__()
        p = "m.history_encoder."
        self.he = _lin(W[p + "encoder.0.weight"], W[p + "encoder.0.bias"])
        self.cv0 = nn.Conv1d(30, 20, 4, 2); self.cv0.weight.data, self.cv0.bias.data = W[p + "conv_layers.0.weight"], W[p + "conv_layers.0.bias"]
        self.cv2 = nn.Conv1d(20, 10, 2); self.cv2.weight.data, self.cv2.bias.data = W[p + "conv_layers.2.weight"], W[p + "conv_layers.2.bias"]
        self.hl = _lin(W[p + "linear_output.0.weight"], W[p + "linear_output.0.bias"])
        self.a = nn.ModuleList([_lin(W[f"m.actor_backbone.{i}.weight"], W[f"m.actor_backbone.{i}.bias"]) for i in (0, 2, 4, 6)])

    def forward(self, obs, latent):
        hist = obs[:, 753 - 530:].reshape(10, 53)
        e = F.elu(self.he(hist))                          # (10, 30)
        e = e.t().reshape(1, 30, 10)                      # (1, 30, 10)
        e = F.elu(self.cv2(F.elu(self.cv0(e))))           # (1, 10, 3)
        e = F.elu(self.hl(e.reshape(1, 30)))              # (1, 20)
        x = torch.cat([obs[:, 0:53], latent, obs[:, 185:194], e], dim=1)
        for i, l in enumerate(self.a):
            x = l(x)
            if i < 3:
                x = F.elu(x)
        return x


def get_model():
    if "m" not in _M:
        _M["m"] = (Encoder(_inits("depth_encoder.onnx")) if NET == "enc" else Actor(_inits("depth_actor.onnx"))).eval()
    return _M["m"]


def sample(i):
    """deterministic stand-in inputs (no trained policy / sim data): depth in [-0.5, 0.5] with smooth structure, unit
    Gaussian proprioception / observations, a bounded hidden state, a tanh-range latent"""
    g = torch.Generator().manual_seed(1000 + i)
    if NET == "enc":
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 58), torch.linspace(0, 1, 87), indexing="ij")
        d = (0.4 * torch.sin(6.0 * xx + 3.0 * yy + i) + 0.1 * torch.rand(58, 87, generator=g)).clamp(-0.5, 0.5)
        return [d.reshape(1, 58, 87), torch.randn(1, 53, generator=g), 0.5 * torch.tanh(torch.randn(1, 512, generator=g))]
    return [torch.randn(1, 753, generator=g), torch.tanh(torch.randn(1, 32, generator=g))]


def get_sample_input():
    return sample(0)


def get_calibration_samples(n):
    return [sample(i) for i in range(n)]
