"""DINOv2 ViT-S/14 patch features + a WVN-style per-patch traversability head, as a ModelBlaster --model.

Input: image [1, 3, H, W] (ImageNet mean / std normalised; H, W multiples of 14). Outputs (tuple):
  trav  [1, 1, H/14, W/14]   traversability in [0, 1] per patch (sigmoid of a 3-layer MLP on the patch feature)
  feat  [1, C, H/14, W/14]   last-layer patch features (after the final layer norm), the features the head reads
                             (C = 384 for ViT-S, 768 for ViT-B: MB_DTRAV_REPO picks facebook/dinov2-small or -base)

Backbone: facebook/dinov2-small (HF transformers Dinov2Model, Apache-2.0), CLS and register-free. Head: per-patch MLP
384 -> 256 -> 32 -> 1 (ReLU, sigmoid), written as 1x1 convs so it runs on the [1, C, h, w] map. The head weights are a
fixed-seed initialisation unless MB_DTRAV_HEAD points to a state dict (trained in sim, phase D).
Env: MB_DTRAV_H / MB_DTRAV_W (input size, default 224 x 308), MB_DTRAV_IMAGES (directory of jpg / png frames for the
sample and calibration inputs), MB_DTRAV_REPO (HF snapshot directory or repo id), MB_DTRAV_HEAD (state dict .pt)."""
import glob
import os

import numpy as np
import torch
import torch.nn as nn

REPO = os.environ.get("MB_DTRAV_REPO", "facebook/dinov2-small")
H, W = int(os.environ.get("MB_DTRAV_H", 224)), int(os.environ.get("MB_DTRAV_W", 308))
IMAGES = os.environ.get("MB_DTRAV_IMAGES", "")
HEAD = os.environ.get("MB_DTRAV_HEAD", "")
_M = {}


class TravHead(nn.Module):
    def __init__(self, c=384, hidden=(256, 32)):
        super().__init__()
        a, b = hidden
        self.net = nn.Sequential(nn.Conv2d(c, a, 1), nn.ReLU(), nn.Conv2d(a, b, 1), nn.ReLU(), nn.Conv2d(b, 1, 1))

    def forward(self, f):
        return torch.sigmoid(self.net(f))


class DinoTrav(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.b, self.head = backbone, head

    def forward(self, img):
        h, w = img.shape[-2] // 14, img.shape[-1] // 14
        tok = self.b(pixel_values=img).last_hidden_state[:, 1:, :]          # [1, h*w, 384], CLS dropped
        feat = tok.transpose(1, 2).reshape(1, tok.shape[-1], h, w)
        return self.head(feat), feat


def get_model():
    if "m" not in _M:
        from transformers import Dinov2Model
        bb = Dinov2Model.from_pretrained(REPO).eval()
        torch.manual_seed(0)
        head = TravHead(c=bb.config.hidden_size).eval()
        if HEAD:
            head.load_state_dict(torch.load(HEAD, map_location="cpu"))
        _M["m"] = DinoTrav(bb, head).eval()
    return _M["m"]


def frames(n, offset=0):
    from PIL import Image
    if not IMAGES:
        raise RuntimeError("dinov2_trav: set MB_DTRAV_IMAGES to a directory of jpg/png frames")
    fs = sorted(glob.glob(f"{IMAGES}/*.jpg") + glob.glob(f"{IMAGES}/*.png"))
    out = []
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    for f in fs[offset:offset + n]:
        a = np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BICUBIC), np.float32) / 255.0
        out.append(torch.from_numpy(((a - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)))
    return out


def get_sample_input():
    return frames(1, offset=0)[0]


def get_calibration_samples(n):
    return frames(n, offset=0)
