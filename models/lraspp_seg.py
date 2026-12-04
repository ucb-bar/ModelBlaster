"""Fixed-class small segmenter (k1-lightrung2, 2026-12-03) as a ModelBlaster --model: LR-ASPP on MobileNetV3-Large /
-Small without dilation (output stride 32), 7 classes (ViPlanner's sidewalk, terrain, vegetation, person, sky, static +
tall_grass), trained on sim frames (k1-lightrung seg/train_seg.py: case-course support-camera frames with ground-truth
pixel classes + CLIPSeg@352 p4 teacher labels, photoreal-forest frames with teacher labels).
Graph: RGB [1, 3, H, W] in 0..1 -> ImageNet normalisation -> logits [1, 7, ceil(H/8), ceil(W/8)] (the LR-ASPP head's
output; the bilinear upsample to H x W and the argmax stay on the host).
Env: MB_SEG_ARCH (large | small), MB_SEG_CKPT (state dict, required), MB_SEG_HW (default 180x320),
MB_SEG_IMAGES (directory of RGB png / jpg frames; default the EVAL-X3 png crops), resized bilinear to H x W."""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("SEGNET_DIR", "/scratch2/dima/k1_lightrung/seg"))
import seg_net as S  # noqa: E402

ARCH = os.environ.get("MB_SEG_ARCH", "large")
H, W = (int(v) for v in os.environ.get("MB_SEG_HW", "180x320").split("x"))
IMAGES = os.environ.get("MB_SEG_IMAGES", "/scratch2/dima/vq_light_percep/data/x3_png")
_M = {}


def _fold_bn(m):
    """every (Conv2d, BatchNorm2d) pair inside a Sequential -> one Conv2d with bias, BN -> Identity (eval statistics)"""
    n = 0
    for mod in m.modules():
        if not isinstance(mod, torch.nn.Sequential):
            continue
        ks = list(mod._modules.keys())
        for a, b in zip(ks, ks[1:]):
            c, bn = mod._modules[a], mod._modules[b]
            if isinstance(c, torch.nn.Conv2d) and isinstance(bn, torch.nn.BatchNorm2d):
                sc = bn.weight.data.double() / torch.sqrt(bn.running_var.double() + bn.eps)
                b0 = c.bias.data.double() if c.bias is not None else torch.zeros(c.out_channels, dtype=torch.float64)
                c.weight.data = (c.weight.data.double() * sc.view(-1, 1, 1, 1)).float()
                c.bias = torch.nn.Parameter(((b0 - bn.running_mean.double()) * sc + bn.bias.data.double()).float())
                mod._modules[b] = torch.nn.Identity(); n += 1
    return n


class _GAP(torch.nn.Module):
    """global average pool as a matmul with a constant 1/HW column (no adaptive_avg_pool2d kernel in the K3/K1 runtime)"""
    def __init__(self, hw):
        super().__init__()
        self.register_buffer("w", torch.full((hw, 1), 1.0 / hw))

    def forward(self, x):
        n, c = x.shape[0], x.shape[1]
        return torch.matmul(x.flatten(2), self.w).reshape(n, c, 1, 1)


def _static_gap(m):
    sizes = {}
    hooks = [mod.register_forward_hook(lambda mod_, i_, o_: sizes.__setitem__(id(mod_), i_[0].shape[2] * i_[0].shape[3]))
             for mod in m.modules() if isinstance(mod, torch.nn.AdaptiveAvgPool2d)]
    with torch.no_grad():
        m(torch.zeros(1, 3, H, W))
    for h in hooks: h.remove()
    n = 0
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if isinstance(c, torch.nn.AdaptiveAvgPool2d):
                mod._modules[k] = _GAP(sizes[id(c)]); n += 1
    return n


class _R6S(torch.nn.Module):
    """hardsigmoid(z) = relu6(z + 3) / 6 with the + 3 folded into the preceding conv's bias (no hardsigmoid kernel)"""
    def forward(self, x):
        return torch.nn.functional.relu6(x) * (1.0 / 6.0)


def _se_hardsigmoid(m):
    from torchvision.ops.misc import SqueezeExcitation
    n = 0
    for mod in m.modules():
        if isinstance(mod, SqueezeExcitation) and isinstance(mod.scale_activation, torch.nn.Hardsigmoid):
            mod.fc2.bias.data += 3.0; mod.scale_activation = _R6S(); n += 1
    return n


class _HSW(torch.nn.Module):
    """hardswish(x) = x * relu6(x + 3) / 6 (the K1 plan interpreter has no hardswish ewise1 opcode)"""
    def forward(self, x):
        return x * (torch.nn.functional.relu6(x + 3.0) * (1.0 / 6.0))


def _hardswish(m):
    n = 0
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if isinstance(c, torch.nn.Hardswish):
                mod._modules[k] = _HSW(); n += 1
    return n


def get_model():
    if "m" not in _M:
        m = S.SegNet(ARCH, pretrained=False, full_res=False)
        m.load_state_dict(torch.load(os.environ["MB_SEG_CKPT"], map_location="cpu"))
        m.eval(); print("lraspp_seg: batchnorms folded", _fold_bn(m), "global pools as matmul", _static_gap(m),
                    "SE hardsigmoid as relu6 / 6", _se_hardsigmoid(m), "hardswish as x relu6(x+3)/6", _hardswish(m))
        _M["m"] = m.eval()
    return _M["m"]


def frames(n, offset=0):
    from PIL import Image
    import torch.nn.functional as F
    fs = sorted(glob.glob(f"{IMAGES}/*.png") + glob.glob(f"{IMAGES}/*.jpg"))
    out = []
    for f in fs[offset:offset + n]:
        a = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)[None]
        out.append(F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1).contiguous())
    return out


def get_sample_input():
    return frames(1)[0]


def get_calibration_samples(n):
    return frames(n)
