"""YOLOv8 s / m / l for the modelblaster flow (hw-suite P3 ladder rungs yolov8s_320, yolov8m_320; extension yolov8l_320).

Same flat, fx-traceable layout as models/yolov8_nano.py (building blocks and the ultralytics weight-key mapping are
reused from it) at the ultralytics scales (yolov8.yaml):
  s: depth 0.33, width 0.50, max_channels 1024  -> C2f n = 1, 2, 2, 1 (backbone), 1 (neck); head ch (128, 256, 512)
  m: depth 0.67, width 0.75, max_channels 768   -> C2f n = 2, 4, 4, 2, 2;                   head ch (192, 384, 576)
  l: depth 1.00, width 1.00, max_channels 512   -> C2f n = 3, 6, 6, 3, 3;                   head ch (256, 512, 512)
Raw 3-scale head outputs ([64 box | 80 cls] per scale, as the nano wrapper), no DFL / NMS. COCO-80 ultralytics release
weights (v8.2.0 assets), from MODELBLASTER_YOLOV8WD_WEIGHTS_DIR (default /scratch2/dima/hw_suite/wp1/yolo/weights).
C2f cats with more than 4 inputs are nested in groups of 4 (the extractor lowers 2/3/4-input cats; same values).
Input size from MODELBLASTER_YOLOV8N_INPUT (the nano knob, so the calibration / sample-input helpers carry over).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

from modelblaster.models import yolov8_nano as _n
from modelblaster.models.yolov8_nano import _Conv, _Bottleneck, _SPPF, _DetectHead

WDIR = os.environ.get("MODELBLASTER_YOLOV8WD_WEIGHTS_DIR", "/scratch2/dima/hw_suite/wp1/yolo/weights")
SCALES = {  # name: (depth n list [l2, l4, l6, l8, neck], channels [l0, l1, l3, l5, l7])
    "s": ((1, 2, 2, 1, 1), (32, 64, 128, 256, 512)),
    "m": ((2, 4, 4, 2, 2), (48, 96, 192, 384, 576)),
    "l": ((3, 6, 6, 3, 3), (64, 128, 256, 512, 512)),
}


class _C2f(nn.Module):
    """C2f with n bottlenecks, statically unrolled (m0..m{n-1})."""

    def __init__(self, c1: int, c2: int, n: int, shortcut: bool = True):
        super().__init__()
        self.c = c2 // 2
        self.n = n
        self.cv1 = _Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = _Conv((2 + n) * self.c, c2, 1, 1)
        for i in range(n):
            setattr(self, f"m{i}", _Bottleneck(self.c, shortcut))

    def forward(self, x):
        t = self.cv1(x)
        y0, y1 = t.chunk(2, 1)
        ys = [y0, y1]
        y = y1
        for i in range(self.n):
            y = getattr(self, f"m{i}")(y)
            ys.append(y)
        while len(ys) > 4:
            ys = [torch.cat(ys[:4], 1)] + ys[4:]
        return self.cv2(torch.cat(ys, 1))


class YOLOv8WD(nn.Module):
    def __init__(self, scale: str, nc: int = 80):
        super().__init__()
        (n2, n4, n6, n8, nn_), (c0, c1, c3, c5, c7) = SCALES[scale]
        self.l0 = _Conv(3, c0, 3, 2)
        self.l1 = _Conv(c0, c1, 3, 2)
        self.l2 = _C2f(c1, c1, n2, True)
        self.l3 = _Conv(c1, c3, 3, 2)
        self.l4 = _C2f(c3, c3, n4, True)
        self.l5 = _Conv(c3, c5, 3, 2)
        self.l6 = _C2f(c5, c5, n6, True)
        self.l7 = _Conv(c5, c7, 3, 2)
        self.l8 = _C2f(c7, c7, n8, True)
        self.l9 = _SPPF(c7, c7, 5)
        self.l10 = nn.Upsample(scale_factor=2, mode="nearest")
        self.l12 = _C2f(c7 + c5, c5, nn_, False)
        self.l13 = nn.Upsample(scale_factor=2, mode="nearest")
        self.l15 = _C2f(c5 + c3, c3, nn_, False)
        self.l16 = _Conv(c3, c3, 3, 2)
        self.l18 = _C2f(c3 + c5, c5, nn_, False)
        self.l19 = _Conv(c5, c5, 3, 2)
        self.l21 = _C2f(c5 + c7, c7, nn_, False)
        self.detect = _DetectHead(ch=(c3, c5, c7), nc=nc)

    forward = _n.YOLOv8Nano.forward


def build(scale: str, seed: int = 0):
    torch.manual_seed(seed)
    m = YOLOv8WD(scale, nc=80)
    wp = os.path.join(WDIR, f"yolov8{scale}.pt")
    from ultralytics import YOLO  # noqa: PLC0415
    src = YOLO(wp).model.state_dict()
    dst = m.state_dict()
    n, mapped = 0, set()
    for k, v in src.items():
        kd = _n._ultra_to_local_key(k)
        if kd is None or kd not in dst:
            continue
        if dst[kd].shape != v.shape:
            raise RuntimeError(f"shape mismatch {k} -> {kd}: {tuple(v.shape)} vs {tuple(dst[kd].shape)}")
        dst[kd].copy_(v)
        mapped.add(kd)
        n += 1
    missing = [k for k in dst if not k.endswith("num_batches_tracked") and k not in mapped]
    if missing:
        raise RuntimeError(f"yolov8{scale}: {len(missing)} tensors not loaded, e.g. {missing[:5]}")
    m.load_state_dict(dst)
    print(f"yolov8_wd: loaded {n} pretrained tensors from {wp}")
    m.eval()
    return m


get_sample_input = _n.get_sample_input
get_calibration_spec = _n.get_calibration_spec
get_calibration_samples = _n.get_calibration_samples
