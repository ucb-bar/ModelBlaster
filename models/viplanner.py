"""ViPlanner (Roth et al., ICRA 2024; github.com/leggedrobotics/viplanner, BSD-3-Clause) as a ModelBlaster --model.

The published planner (checkpoint model.pt + model.yaml of the README's "Model Download"): DualAutoEncoder with
sem = True, rgb = False, decoder_small = False, img_input_size 360x640, in_channel 16, knodes 5: two ResNet-18-style
encoders without batch norm (PlannerNet, layers [2, 2, 2, 2]) on depth and on the semantic colour image, then the
goal-conditioned decoder (2 convs, 3 + 2 linears). The architecture below is the upstream code (plannernet/
PlannerNet.py and autoencoder.py at 6fcf3c6), copied so the model imports without the viplanner package.

Inputs: depth [1, 1, 360, 640] (metres, values above max_depth 15 m and non-finite set to 0, as the planner's
input_transformer does), sem [1, 3, 360, 640] (ViPlanner colour-space semantic image / 255), goal [1, 3] (goal in
the camera frame, x forward, y left, z = 0). Outputs: keypoints [1, 5, 3] (camera frame, metres), fear [1, 1].

One exact rewrite, numerically a re-association only: the depth encoder's input `x.expand(-1, 3, -1, -1)` feeds
three identical channels to a bias-free 7x7 conv, so the wrapper sums that conv's weights over its input channels
and runs it on the single depth channel (MB_VIPL_FOLD_DEPTH=0 keeps the upstream form).

  MB_VIPL_CKPT    the published model.pt (required)
  MB_VIPL_INPUTS  npz with depth [N,1,360,640], sem [N,3,360,640], goal [N,3] (recorded forest inputs); frames
                  0..7 calibrate, frame MB_VIPL_SAMPLE (default 16) is the golden sample.
"""
import os

import numpy as np
import torch
import torch.nn as nn

CKPT = os.environ.get("MB_VIPL_CKPT", "")
INPUTS = os.environ.get("MB_VIPL_INPUTS", "")
SAMPLE = int(os.environ.get("MB_VIPL_SAMPLE", 16))
FOLD = os.environ.get("MB_VIPL_FOLD_DEPTH", "1") == "1"
_M = {}


def conv3x3(i, o, stride=1):
    return nn.Conv2d(i, o, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = conv3x3(planes, planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + identity)


class PlannerNet(nn.Module):
    def __init__(self, layers=(2, 2, 2, 2), in_ch=3):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.relu = nn.ReLU(inplace=False)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

    def _make_layer(self, planes, blocks, stride=1):
        ds = None
        if stride != 1 or self.inplanes != planes:
            ds = nn.Sequential(nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False))
        layers = [BasicBlock(self.inplanes, planes, stride, ds)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.conv1(x)))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class Decoder(nn.Module):
    def __init__(self, in_channels=1024, goal_channels=16, k=5):
        super().__init__()
        self.k = k
        self.relu = nn.ReLU(inplace=False)
        self.fg = nn.Linear(3, goal_channels)
        self.sigmoid = nn.Sigmoid()
        self.conv1 = nn.Conv2d(in_channels + goal_channels, 512, kernel_size=5, stride=1, padding=1)
        self.conv2 = nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=0)
        self.fc1 = nn.Linear(256 * 128, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, k * 3)
        self.frc1 = nn.Linear(1024, 128)
        self.frc2 = nn.Linear(128, 1)

    def forward(self, x, goal):
        g = self.fg(goal[:, 0:3])
        g = g[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        x = torch.cat((x, g), dim=1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = torch.flatten(x, 1)
        f = self.relu(self.fc1(x))
        x = self.relu(self.fc2(f))
        x = self.fc3(x).reshape(-1, self.k, 3)
        c = self.sigmoid(self.frc2(self.relu(self.frc1(f))))
        return x, c


class DualAutoEncoder(nn.Module):
    """Upstream forward (depth expanded to 3 channels)."""

    def __init__(self):
        super().__init__()
        self.encoder_depth = PlannerNet()
        self.encoder_sem = PlannerNet()
        self.decoder = Decoder()

    def forward(self, depth, sem, goal):
        xd = self.encoder_depth(depth.expand(-1, 3, -1, -1))
        xs = self.encoder_sem(sem)
        return self.decoder(torch.cat((xd, xs), dim=1), goal)


class FoldedDual(nn.Module):
    """The same network with the depth encoder's first conv on one channel (weights summed over the 3 copies)."""

    def __init__(self, ref: DualAutoEncoder):
        super().__init__()
        self.encoder_depth = PlannerNet(in_ch=1)
        sd = {k: v for k, v in ref.encoder_depth.state_dict().items()}
        sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
        self.encoder_depth.load_state_dict(sd)
        self.encoder_sem = ref.encoder_sem
        self.decoder = ref.decoder

    def forward(self, depth, sem, goal):
        xd = self.encoder_depth(depth)
        xs = self.encoder_sem(sem)
        return self.decoder(torch.cat((xd, xs), dim=1), goal)


class SpikeNet(nn.Module):
    """Reduced-resolution functional-check graph (MB_VIPL_SPIKE=HxW, e.g. 96x160): both encoders, the goal
    expand + concat and the decoder's 5x5 conv1 + ReLU with the published weights, flattened. Same op kinds as the
    full planner at a size Spike + pk can run; not a planner (fc1 needs the 12x20 feature map of 360x640)."""

    def __init__(self, m: FoldedDual):
        super().__init__()
        self.m = m

    def forward(self, depth, sem, goal):
        x = torch.cat((self.m.encoder_depth(depth), self.m.encoder_sem(sem)), dim=1)
        d = self.m.decoder
        g = d.fg(goal[:, 0:3])[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        return torch.flatten(d.relu(d.conv1(torch.cat((x, g), dim=1))), 1)


SPIKE = os.environ.get("MB_VIPL_SPIKE", "")


def reference_model() -> DualAutoEncoder:
    """The upstream network with the published weights (the accuracy reference)."""
    if "ref" not in _M:
        if not CKPT:
            raise RuntimeError("viplanner: set MB_VIPL_CKPT to the published model.pt")
        o = torch.load(CKPT, map_location="cpu", weights_only=True)
        sd = o[0] if isinstance(o, (tuple, list)) else o
        m = DualAutoEncoder()
        m.load_state_dict(sd)
        _M["ref"] = m.eval()
    return _M["ref"]


class FSVipl(nn.Module):
    """hw-suite fs-nets FireSim graph (MB_VIPL_FS=1, default on this tree) of FoldedDual: inputs depth [1, 1, 360, 640],
    sem [1, 3, SH, SW] and gmap [1, 16, 12, 20] = the decoder's goal embedding fg(goal) broadcast over the feature grid,
    computed on the host (a 3 -> 16 linear, 48 MACs: the FireSim int8 extractor has no slice / expand of a runtime
    tensor). MB_VIPL_SEM_HW=180x320 is ViPlanner-lite (k1-lightrung viplanner_lite.py: the semantic feature map 6 x 10
    nearest-upsampled 2x to 12 x 20). Outputs: keypoints flat [1, 15] and fear [1, 1] (sigmoid). Exact re-association
    of the published network (lite: as viplanner_lite)."""

    def __init__(self, m: FoldedDual, lite: bool):
        super().__init__()
        self.encoder_depth, self.encoder_sem, d = m.encoder_depth, m.encoder_sem, m.decoder
        self.up = nn.Upsample(scale_factor=2, mode="nearest") if lite else None
        self.conv1, self.conv2, self.fc1, self.fc2, self.fc3, self.frc1, self.frc2 = (
            d.conv1, d.conv2, d.fc1, d.fc2, d.fc3, d.frc1, d.frc2)
        self.r1, self.r2, self.r3, self.r4, self.r5 = nn.ReLU(), nn.ReLU(), nn.ReLU(), nn.ReLU(), nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, depth, sem, gmap):
        xd = self.encoder_depth(depth)
        xs = self.encoder_sem(sem)
        if self.up is not None:
            xs = self.up(xs)
        x = torch.cat((xd, xs, gmap), dim=1)
        x = self.r1(self.conv1(x))
        x = self.r2(self.conv2(x))
        x = torch.flatten(x, 1)
        f = self.r3(self.fc1(x))
        kp = self.fc3(self.r4(self.fc2(f)))
        c = self.sigmoid(self.frc2(self.r5(self.frc1(f))))
        return kp, c


FS = os.environ.get("MB_VIPL_FS", "1") == "1"
SEM_HW = tuple(int(v) for v in os.environ.get("MB_VIPL_SEM_HW", "360x640").split("x"))


def goal_map(goal):
    """host side of the FireSim graph: fg(goal[:, 0:3]) broadcast to [n, 16, 12, 20]"""
    with torch.no_grad():
        g = reference_model().decoder.fg(goal[:, 0:3])
    return g[:, :, None, None].expand(-1, -1, 12, 20).contiguous()


def fs_inputs(depth, sem, goal):
    """(depth, sem, goal) as the FireSim graph's (depth, sem resized nearest to SEM_HW, gmap)"""
    if tuple(sem.shape[-2:]) != SEM_HW:
        sem = torch.nn.functional.interpolate(sem, size=SEM_HW, mode="nearest")
    return [depth, sem, goal_map(goal)]


def get_model():
    ref = reference_model()
    if FS and not SPIKE:
        if "fs" not in _M:
            _M["fs"] = FSVipl(FoldedDual(ref), SEM_HW != (360, 640)).eval()
        return _M["fs"]
    if SPIKE:
        return SpikeNet(FoldedDual(ref)).eval()
    return (FoldedDual(ref) if FOLD else ref).eval()


def _inputs():
    if "x" not in _M:
        if not INPUTS:
            raise RuntimeError("viplanner: set MB_VIPL_INPUTS to the recorded-input npz")
        z = np.load(INPUTS)
        _M["x"] = (z["depth"].astype(np.float32), z["sem"].astype(np.float32), z["goal"].astype(np.float32))
    return _M["x"]


def frame(i):
    d, s, g = _inputs()
    x = [torch.from_numpy(d[i:i + 1]), torch.from_numpy(s[i:i + 1]), torch.from_numpy(g[i:i + 1])]
    if SPIKE:
        hw = tuple(int(v) for v in SPIKE.split("x"))
        x[0] = torch.nn.functional.interpolate(x[0], size=hw, mode="nearest")
        x[1] = torch.nn.functional.interpolate(x[1], size=hw, mode="nearest")
    return x


def get_sample_input():
    return fs_inputs(*frame(SAMPLE)) if FS and not SPIKE else frame(SAMPLE)


def get_calibration_samples(n):
    return [fs_inputs(*frame(i)) if FS and not SPIKE else frame(i) for i in range(n)]


def get_int8_mixed_policy():
    # every conv as an int8 linear (im2col + int8 GEMM), every linear int8. No SmoothQuant migration (alpha 0):
    # on the forest inputs alpha 0.5 (the DA-V2 / CLIPSeg setting) gives 0.6 m mean / 2.95 m max keypoint error,
    # alpha 0 0.02 m / 0.05 m, alpha 0.25 0.013 m / 0.038 m (12 held-out frames).
    return {"base": "linear", "alpha": float(os.environ.get("MB_VIPL_ALPHA", 0.0)), "keep_fp32": [],
            "conv_as_linear": True}
