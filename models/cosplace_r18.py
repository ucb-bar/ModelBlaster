"""CosPlace ResNet-18 place-recognition backbone (Berton et al., CVPR 2022; github.com/gmberton/CosPlace, MIT;
release v1.0 ResNet18_512_cosplace.pth, SF-XL street-view training, 512-d descriptor) as a ModelBlaster --model for the
hw-suite H14f P7-fs place unit (FireSim).

FireSim graph: the ResNet-18 trunk (conv1 / bn1 / relu / maxpool / layer1-4, BatchNorm folded by the extractor) on the
ImageNet-normalised RGB at MB_CP_HW (default 180 x 320), output the layer4 map [1, 512, H/32, W/32]. The aggregation
(per-location channel L2 norm, GeM p = learned, FC 512 -> 512, L2 norm: ~0.3 MMAC) runs on the host as the tail, like the
seg head's resize / argmax (the FireSim op set has no pow / GeM); host_tail() is that tail.
Env: MB_CP_CKPT (the release .pth), MB_CP_HW (HxW), MB_CP_BANK (npz with 'calib' [N, 1, 3, H, W] normalised, used by
get_calibration_samples / get_sample_input when MB_CALIB_BANK is unset)."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = os.environ.get("MB_CP_CKPT", "/scratch/dima/hw_suite_fs_nets/dl/cosplace/ResNet18_512_cosplace.pth")
H, W = (int(v) for v in os.environ.get("MB_CP_HW", "180x320").split("x"))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_M = {}


def _load():
    if "sd" not in _M:
        _M["sd"] = torch.load(CKPT, map_location="cpu", weights_only=True)
    return _M["sd"]


def get_model():
    if "bb" not in _M:
        import torchvision.models as tv
        r = tv.resnet18()
        bb = nn.Sequential(*list(r.children())[:-2])
        sd = {k[len("backbone."):]: v for k, v in _load().items() if k.startswith("backbone.")}
        bb.load_state_dict(sd)
        _M["bb"] = bb.eval()
    return _M["bb"]


def host_tail(fmap):
    """CosPlace aggregation on the trunk's layer4 map: L2Norm(dim 1) -> GeM(p) -> flatten -> Linear -> L2Norm"""
    sd = _load()
    p = sd["aggregation.1.p"].float()
    x = F.normalize(fmap, p=2.0, dim=1)
    x = F.avg_pool2d(x.clamp(min=1e-6).pow(p), (x.size(-2), x.size(-1))).pow(1.0 / p).flatten(1)
    x = F.linear(x, sd["aggregation.3.weight"], sd["aggregation.3.bias"])
    return F.normalize(x, p=2.0, dim=1)


def normalise(x):
    return (x - MEAN) / STD


def get_sample_input():
    bank = os.environ.get("MB_CP_BANK")
    if bank:
        return torch.from_numpy(np.load(bank)["calib"][0])
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 3, H, W, generator=g)


def get_calibration_samples(n):
    bank = os.environ.get("MB_CP_BANK")
    if bank:
        return [torch.from_numpy(c) for c in np.load(bank)["calib"][:n]]
    return [get_sample_input()]
