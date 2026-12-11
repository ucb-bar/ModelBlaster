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


FS = os.environ.get("MB_VIPL_FS", "0") == "1"  # consolidated-2026-12: opt-in (the hw-suite FireSim tree defaulted to 1)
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


EQ = os.environ.get("MB_VIPL_EQ", "0") in ("1", "2", "3")
EQ2 = os.environ.get("MB_VIPL_EQ", "0") in ("2", "3")
EQ3 = os.environ.get("MB_VIPL_EQ", "0") == "3"
S2D = os.environ.get("MB_VIPL_S2D", "0") == "1"
CLE = os.environ.get("MB_VIPL_CLE", "0") == "1"
BC = os.environ.get("MB_VIPL_BC", "0") == "1"
# MB_VIPL_EQ=1 (hw-suite fs-nets, opt-in): two exact fp32 re-parameterisations of the FireSim graph that only change how
# the per-tensor int8 grid falls (host fake-quant screen scripts/vipl_fq.py: the int8 plan error is dominated by the two
# graph inputs' 7-bit grids and by the decoder concat's one shared scale).
#  (a) Zero-point-free 8-bit inputs: depth and sem arrive pre-padded by 3 (the stems' 7x7 padding, value 0) and shifted
#      by -C (C = half their range: depth [0, 15] m -> 7.5, sem [0, 1] -> 0.5), so their symmetric int8 grid spans the
#      whole range with 255 levels (as uint8); the stems run with padding 0 and bias C * sum(w) per output channel.
#      Exact: the padded border holds -C, i.e. original 0.
#  (b) Concat range equalisation: the depth / sem encoder outputs are scaled by A_D / A_S (layer4: block 0 conv2 and
#      downsample weights x A, block 1 conv1 / A and conv2 x A; ReLU is positively homogeneous) and the host goal map by
#      A_G, and the decoder conv1's input-channel slices are divided by the same factors, so the three parts of the
#      concat share one max (calibration maxima on CAL-W, scripts/vipl_eqmax.py).
EQ_C = (7.5, 0.5)
EQ_MAX = (17.881793975830078, 0.20137588679790497, 4.7081298828125)   # CAL-W fp32 |max| of (depth features, sem features, goal map), scripts/vipl_eqmax.py


def _eq_scales():
    mx = EQ_MAX
    r = max(mx)
    return [r / v for v in mx]


class FSViplEq(FSVipl):
    def __init__(self, m: FoldedDual, lite: bool):
        import copy
        m = copy.deepcopy(m)
        super().__init__(m, lite)
        ad, as_, ag = (1.0, 1.0, 1.0) if EQ3 else _eq_scales()
        with torch.no_grad():
            for enc, c, a in ((self.encoder_depth, EQ_C[0], ad), (self.encoder_sem, EQ_C[1], as_)):
                w = enc.conv1.weight
                if S2D:
                    # (c) space-to-depth stem (MB_VIPL_S2D=1): the 7x7 stride-2 conv on the pre-padded input = a 4x4
                    # stride-1 conv on its 2x2 pixel-unshuffle (kernel zero-padded to 8x8; channel = c*4 + ph*2 + pw).
                    # Same input values and weight values (+ zeros) -> the same per-tensor int8 scales and the same
                    # integer accumulators: bit-identical int8 output, 4x the Gemmini array rows per tap (IC 1 / 3 -> 4 / 12).
                    o, ci = w.shape[0], w.shape[1]
                    w8 = torch.nn.functional.pad(w, (0, 1, 0, 1)).reshape(o, ci, 4, 2, 4, 2).permute(0, 1, 3, 5, 2, 4)
                    enc.conv1 = nn.Conv2d(4 * ci, o, kernel_size=4, stride=1, padding=0, bias=True)
                    enc.conv1.weight.copy_(w8.reshape(o, 4 * ci, 4, 4))
                else:
                    enc.conv1 = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=7, stride=2, padding=0, bias=True)
                    enc.conv1.weight.copy_(w)
                enc.conv1.bias.copy_(c * w.sum(dim=(1, 2, 3)))
                b0, b1 = enc.layer4[0], enc.layer4[1]
                b0.conv2.weight.mul_(a)
                b0.downsample[0].weight.mul_(a)
                b1.conv1.weight.div_(a)
                b1.conv2.weight.mul_(a)
            if CLE:
                # (d) cross-layer equalisation (Nagel et al. 2019; MB_VIPL_CLE=1) of every BasicBlock's
                # conv1 -> ReLU -> conv2 pair: hidden channel c of conv1 scaled by 1 / s_c, conv2's input channel c
                # by s_c, s_c = sqrt(r1_c / r2_c) (per-channel weight ranges). Exact in fp32 (ReLU is positively
                # homogeneous); it evens out the per-tensor int8 weight grids.
                for enc in (self.encoder_depth, self.encoder_sem):
                    for li in (1, 2, 3, 4):
                        for blk in getattr(enc, f"layer{li}"):
                            w1, w2 = blk.conv1.weight, blk.conv2.weight
                            r1 = w1.abs().reshape(w1.shape[0], -1).max(1).values
                            r2 = w2.abs().transpose(0, 1).reshape(w2.shape[1], -1).max(1).values
                            sc = torch.sqrt(r1 / r2.clamp(min=1e-12)).clamp(min=1e-6)
                            w1.div_(sc[:, None, None, None])
                            w2.mul_(sc[None, :, None, None])
            if BC:
                self._bias_correct()
            nd = self.encoder_depth.layer4[1].conv2.weight.shape[0]
            ns = self.encoder_sem.layer4[1].conv2.weight.shape[0]
            self.conv1.weight[:, :nd].div_(ad)
            self.conv1.weight[:, nd:nd + ns].div_(as_)
            self.conv1.weight[:, nd + ns:].div_(ag)
        self.ag = ag


def _prep_ds(depth, sem):
    """the encoder inputs of the EQ graph (pre-pad 3, shift -C, optional pixel-unshuffle)"""
    d, s_, _ = fs_inputs(depth, sem, torch.zeros(depth.shape[0], 3))
    def pad(t, c):
        t = torch.nn.functional.pad(t, (3, 3, 3, 3), value=0.0) - c
        return torch.nn.functional.pixel_unshuffle(t, 2) if S2D else t
    return pad(d, EQ_C[0]), pad(s_, EQ_C[1])


def _fs_bias_correct(self):
    """(e) data-driven bias correction (Nagel et al. 2019; MB_VIPL_BC=1): every encoder conv gets the bias
    b -= (Wq - W) * E[x], Wq = the extractor's per-tensor symmetric int8 weight grid (max|W| / 127, round, clip 127),
    E[x] = the per-input-channel mean of the conv's fp32 input over the CAL-W calibration frames (MB_VIPL_INPUTS, all
    frames; the mean of the spatial interior is used for every output pixel). Weight values are unchanged, so the int8
    weights are the same; only the int32 biases move. Means cached in MB_VIPL_BC_CACHE."""
    import hashlib
    convs = [(n, m) for n, m in list(self.encoder_depth.named_modules(prefix="encoder_depth")) +
             list(self.encoder_sem.named_modules(prefix="encoder_sem")) if isinstance(m, nn.Conv2d)]
    key = hashlib.md5(b"".join(m.weight.detach().numpy().tobytes()[:4096] for _, m in convs)).hexdigest()[:12]
    cache = os.environ.get("MB_VIPL_BC_CACHE", "/scratch/dima/hw_suite_fs_nets/ir") + f"/vipl_bc_means_{key}.pt"
    if os.path.exists(cache):
        means = torch.load(cache)
    else:
        acc, hs = {}, []
        for n, m in convs:
            hs.append(m.register_forward_hook(lambda mod, inp, out, n=n: acc.setdefault(n, []).append(
                inp[0].double().mean(dim=(0, 2, 3)))))
        d, s_, _ = _inputs()
        with torch.no_grad():
            for i in range(len(d)):
                xd, xs = _prep_ds(torch.from_numpy(d[i:i + 1]), torch.from_numpy(s_[i:i + 1]))
                self.encoder_depth(xd); self.encoder_sem(xs)
        for h in hs:
            h.remove()
        means = {n: torch.stack(v).mean(0).float() for n, v in acc.items()}
        torch.save(means, cache)
    with torch.no_grad():
        for n, m in convs:
            w = m.weight
            sc = w.abs().max().clamp(min=1e-8) / 127.0
            dw = (torch.clamp(torch.round(w / sc), -127, 127) * sc - w).sum(dim=(2, 3))
            corr = -(dw.double() @ means[n].double()).float()
            if m.bias is None:
                m.bias = nn.Parameter(corr.clone())
            else:
                m.bias.add_(corr)


FSViplEq._bias_correct = _fs_bias_correct


class FSViplEq2(FSViplEq):
    """MB_VIPL_EQ=2: FSViplEq + the goal branch of the decoder conv1 folded into a host-computed fp16 bias map
    G = conv1[:, goal channels](gmap) ([1, 512, 10, 18]; per border class it is an affine function of the goal, 9 classes
    x 512 x 3 MACs, as the q8 htp build's per-border-class bias), graph input 3. The conv1 over the two encoder features
    stays int8 (Gemmini); conv1 + G, its ReLU, conv2 and the MLP head are fp16 islands (get_precision_spec)."""

    def __init__(self, m: FoldedDual, lite: bool):
        super().__init__(m, lite)
        w = self.conv1.weight
        nf = w.shape[1] - 16
        c = nn.Conv2d(nf, w.shape[0], kernel_size=5, stride=1, padding=1, bias=True)
        with torch.no_grad():
            c.weight.copy_(w[:, :nf]); c.bias.copy_(self.conv1.bias)
        self.wg = w[:, nf:].detach().clone()
        self.conv1f = c

    def forward(self, depth, sem, gbias):
        xd = self.encoder_depth(depth)
        xs = self.encoder_sem(sem)
        if self.up is not None:
            xs = self.up(xs)
        x = torch.cat((xd, xs), dim=1)
        x = self.r1(self.conv1f(x) + gbias)
        x = self.r2(self.conv2(x))
        x = torch.flatten(x, 1)
        f = self.r3(self.fc1(x))
        kp = self.fc3(self.r4(self.fc2(f)))
        c = self.sigmoid(self.frc2(self.r5(self.frc1(f))))
        return kp, c


class FSViplEq3(FSViplEq2):
    """MB_VIPL_EQ=3: FSViplEq2 with the decoder conv1 SPLIT by input part instead of the concat equalisation (which
    moved the 90x depth / sem feature-range disparity into conv1's per-tensor int8 weight grid: the sem slice of the
    weights / 88.8 quantised to a few levels): yd = conv1[:, depth](xd) and ys = conv1[:, sem](xs) + b, each int8 with its
    own input and weight scales (Gemmini), then relu(yd + ys + G) in fp16 (the host goal-bias map G as EQ=2). No feature
    scaling (A_D = A_S = A_G = 1). Exact re-association in fp32."""

    def __init__(self, m: FoldedDual, lite: bool):
        super().__init__(m, lite)
        w, b = self.conv1f.weight, self.conv1f.bias
        nd = self.encoder_depth.layer4[1].conv2.weight.shape[0]
        cd = nn.Conv2d(nd, w.shape[0], kernel_size=5, stride=1, padding=1, bias=False)
        cs = nn.Conv2d(w.shape[1] - nd, w.shape[0], kernel_size=5, stride=1, padding=1, bias=True)
        with torch.no_grad():
            cd.weight.copy_(w[:, :nd]); cs.weight.copy_(w[:, nd:]); cs.bias.copy_(b)
        self.conv1d, self.conv1s = cd, cs
        del self.conv1f

    def forward(self, depth, sem, gbias):
        xd = self.encoder_depth(depth)
        xs = self.encoder_sem(sem)
        if self.up is not None:
            xs = self.up(xs)
        x = self.r1(self.conv1d(xd) + self.conv1s(xs) + gbias)
        x = self.r2(self.conv2(x))
        x = torch.flatten(x, 1)
        f = self.r3(self.fc1(x))
        kp = self.fc3(self.r4(self.fc2(f)))
        c = self.sigmoid(self.frc2(self.r5(self.frc1(f))))
        return kp, c


def fs_inputs_eq(depth, sem, goal):
    """host prep of the MB_VIPL_EQ graph: (pad 3 with 0, shift -C) depth / sem, goal map x A_G"""
    d, s, g = fs_inputs(depth, sem, goal)
    def pad(t, c):
        t = torch.nn.functional.pad(t, (3, 3, 3, 3), value=0.0) - c
        return torch.nn.functional.pixel_unshuffle(t, 2) if S2D else t
    if EQ2:
        m = get_model()
        with torch.no_grad():
            gb = torch.nn.functional.conv2d(g * (1.0 if EQ3 else _eq_scales()[2]), m.wg, None, padding=1)
        return [pad(d, EQ_C[0]), pad(s, EQ_C[1]), gb]
    return [pad(d, EQ_C[0]), pad(s, EQ_C[1]), g * _eq_scales()[2]]


def get_model():
    ref = reference_model()
    if FS and not SPIKE:
        if "fs" not in _M:
            _M["fs"] = (FSViplEq3 if EQ3 else FSViplEq2 if EQ2 else FSViplEq if EQ else FSVipl)(FoldedDual(ref), SEM_HW != (360, 640)).eval()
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


def _fsin(*x):
    return fs_inputs_eq(*x) if EQ else fs_inputs(*x)


def get_sample_input():
    return _fsin(*frame(SAMPLE)) if FS and not SPIKE else frame(SAMPLE)


def get_calibration_samples(n):
    return [_fsin(*frame(i)) if FS and not SPIKE else frame(i) for i in range(n)]


def get_int8_mixed_policy():
    # every conv as an int8 linear (im2col + int8 GEMM), every linear int8. No SmoothQuant migration (alpha 0):
    # on the forest inputs alpha 0.5 (the DA-V2 / CLIPSeg setting) gives 0.6 m mean / 2.95 m max keypoint error,
    # alpha 0 0.02 m / 0.05 m, alpha 0.25 0.013 m / 0.038 m (12 held-out frames).
    return {"base": "linear", "alpha": float(os.environ.get("MB_VIPL_ALPHA", 0.0)), "keep_fp32": [],
            "conv_as_linear": True}


def get_precision_spec():
    """hw-suite fs-nets screening (opt-in MB_VIPL_F16): fp16 islands in the decoder head.
    head = fc3 / frc2 / sigmoid (the keypoint / fear outputs leave int8); mlp = every decoder linear (fc1 fc2 fc3 frc1
    frc2) + sigmoid. The convs stay int8 (Gemmini tiled_conv)."""
    if EQ2:
        import torch.fx as fx
        gm = fx.symbolic_trace(get_model())
        if EQ3:
            # the two decoder adds: conv1d + conv1s, then + gbias
            a1 = [n for n in gm.graph.nodes if n.op == "call_function" and getattr(n.target, "__name__", "") == "add"
                  and any(getattr(a, "target", None) == "conv1d" for a in n.args)]
            a2 = [n for n in gm.graph.nodes if n.op == "call_function" and getattr(n.target, "__name__", "") == "add"
                  and any(a is a1[0] for a in n.args)]
            add = [a1[0].name, a2[0].name]
        else:
            add = [n.name for n in gm.graph.nodes if n.op == "call_function" and getattr(n.target, "__name__", "") == "add"
                   and any(getattr(a, "target", None) == "conv1f" for a in n.args)]
            assert len(add) == 1, add
        # the ReLUs fuse into their producers (conv / linear clamp; the add's ReLU is the IR op "<add>.relu")
        mid = [] if os.environ.get("MB_VIPL_EQ2_CONV2", "f16") == "int8" else ["conv2"]
        # + the flatten view between conv2 and fc1 (else the IR round-trips conv2's output through int8 there)
        flat = [n.name for n in gm.graph.nodes if n.op in ("call_function", "call_method")
                and getattr(n.target, "__name__", str(n.target)) == "flatten"]
        return {"fp16_ops": add + mid + flat + ["fc1", "fc2", "fc3", "frc1", "frc2", "sigmoid"]}
    v = os.environ.get("MB_VIPL_F16", "")
    if not v:
        return {}
    names = {"head": ["fc3", "frc2", "sigmoid"], "mlp": ["fc1", "fc2", "fc3", "frc1", "frc2", "sigmoid"]}[v]
    return {"fp16_ops": names}


def get_input_dtypes():
    """MB_VIPL_EQ=2: the host goal-bias map enters as fp16 (it feeds the fp16 add)"""
    return ["i8", "i8", "f16"] if (FS and not SPIKE and EQ2) else ["i8", "i8", "i8"]
