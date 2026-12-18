"""k1-newnets: the two cheap monocular depth rungs of the K1 ViPlanner stack as a ModelBlaster --model.

  MB_NN_NET    fastdepth[C] (C = decoder width, default 512; FastDepth: MobileNetV2 1.0 + NNConv5 decoder 512 + additive skips, the RoSE fastdepth_rb
               configuration = models/fastdepth.py with WIDTH_MULT 1.0, DECODER_CH 512, SKIPS 1) |
               litemono  (Lite-Mono 'lite-mono' encoder + DepthDecoder scale 0, noahzn/Lite-Mono, MIT)
  MB_NN_H, MB_NN_W  input size (FastDepth: multiples of 32; Lite-Mono: multiples of 16)
  MB_NN_CKPT   state dict of /scratch2/dima/k1_newnets/code/nets.py (keys net.* for FastDepth, enc.* / dec.* for
               Lite-Mono): the sim fine-tunes; empty -> the source weights (FastDepth NYU rb224, Lite-Mono KITTI)
  MB_NN_IMAGES directory of RGB frames (camera crops, 360x640) for the sample input and calibration
               (default: the 64 EVAL-X3 frames of vq-light-percep)
The graph is the network only. Input: FastDepth ImageNet-normalised RGB, Lite-Mono RGB in [0, 1] (bilinear,
antialiased resize from the 360x640 camera crop, as code/cache_x3.py). Output [1, 1, H, W]: FastDepth z-depth in metres;
Lite-Mono sigmoid disparity (host: depth = 1 / (0.01 + 9.99 disp)). The host applies the per-frame ground scale.
Lite-Mono's ReflectionPad2d(1) become slices + concatenations (light_percep._refl_cat, vq-ports); every BatchNorm2d
that follows a Conv2d is folded into it (light_percep._fold_bn; exact up to rounding)."""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

NET = os.environ.get("MB_NN_NET", "fastdepth")
H, W = int(os.environ.get("MB_NN_H", 128)), int(os.environ.get("MB_NN_W", 224))
CKPT = os.environ.get("MB_NN_CKPT", "")
IMAGES = os.environ.get("MB_NN_IMAGES", "/scratch2/dima/vq_light_percep/data/x3_png")
CODE = os.environ.get("MB_NN_CODE", "/scratch2/dima/k1_newnets/code")
_M = {}


def _fold_bn_gelu(m):
    """Lite-Mono: Conv(bn_act=True) conv -> BNGELU(bn, gelu) and DilatedConv ddwconv -> bn1: fold the bn into the conv
    (eval statistics, float64)."""
    def fold(c, bn):
        s = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        b = c.bias.double() if c.bias is not None else torch.zeros_like(s)
        c.weight.data = (c.weight.data.double() * s.view(-1, 1, 1, 1)).float()
        c.bias = torch.nn.Parameter(((b - bn.running_mean.double()) * s + bn.bias.double()).float())
    n = 0
    for mod in m.modules():
        c, bg = getattr(mod, "conv", None), getattr(mod, "bn_gelu", None)
        if isinstance(c, torch.nn.Conv2d) and bg is not None and isinstance(getattr(bg, "bn", None), torch.nn.BatchNorm2d):
            fold(c, bg.bn); bg.bn = torch.nn.Identity(); n += 1
        dd, b1 = getattr(mod, "ddwconv", None), getattr(mod, "bn1", None)      # DilatedConv: ddwconv (CDilated.conv) -> bn1
        if dd is not None and isinstance(getattr(dd, "conv", None), torch.nn.Conv2d) and isinstance(b1, torch.nn.BatchNorm2d):
            fold(dd.conv, b1); mod.bn1 = torch.nn.Identity(); n += 1
    return n


def get_model():
    if "m" in _M:
        return _M["m"]
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    import nets
    m = nets.build(NET, ckpt=CKPT or None).eval()
    if NET == "litemono":
        from modelblaster.models.light_percep import _refl_cat, _Lite
        n = _refl_cat(m)
        print("k1nn_depth: litemono reflection pads replaced", n)
        m = _Lite(m.enc, m.dec).eval()
    else:
        m = m.net.eval()
    from modelblaster.models.light_percep import _fold_bn
    nb = _fold_bn_gelu(m)
    print("k1nn_depth: batchnorm folded / left", _fold_bn(m), "bn_gelu folded", nb)   # the int8_mixed path keeps a BN after an int8 linear
    _M["m"] = m
    return m


def frames(n, offset=0):
    from PIL import Image
    fs = sorted(glob.glob(f"{IMAGES}/*.png") + glob.glob(f"{IMAGES}/*.jpg"))
    out = []
    for f in fs[offset:offset + n]:
        a = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)[None]
        x = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)
        if NET.startswith("fastdepth"):
            x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        out.append(x.contiguous())
    return out


def get_sample_input():
    return frames(1)[0]


def get_calibration_samples(n):
    return frames(n)
