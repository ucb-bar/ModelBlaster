"""Fixed-class small segmenter (k1-lightrung2, 2026-12-03) as a ModelBlaster --model: LR-ASPP on MobileNetV3-Large /
-Small without dilation (output stride 32), 7 classes (ViPlanner's sidewalk, terrain, vegetation, person, sky, static +
tall_grass), trained on sim frames (k1-lightrung seg/train_seg.py: case-course support-camera frames with ground-truth
pixel classes + CLIPSeg@352 p4 teacher labels, photoreal-forest frames with teacher labels).
Graph: RGB [1, 3, H, W] in 0..1 -> ImageNet normalisation -> logits [1, 7, ceil(H/8), ceil(W/8)] (the LR-ASPP head's
output; the bilinear upsample to H x W and the argmax stay on the host).
Env: MB_SEG_ARCH (large | small), MB_SEG_CKPT (state dict, required), MB_SEG_HW (default 180x320),
MB_SEG_IMAGES (directory of RGB png / jpg frames; default the EVAL-X3 png crops), resized bilinear to H x W.
hw-suite fs-nets (FireSim, H14f): copied unchanged from the K1 tree (k1-lightrung ModelBlaster 84ea04df). On this tree the
int8 calibration comes from MB_CALIB_BANK (extract_graph's bank hook); MB_SEG_FP16_OPS=1 adds get_precision_spec (fp16
islands: depthwise convs, hardswish / SE / head elementwise; pointwise convs stay int8)."""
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


def _relu6(x):
    """relu6, or relu(x) - relu(x - 6) with MB_SEG_RELU6=relu2 (int8 path: no relu6 lowering there)"""
    if os.environ.get("MB_SEG_RELU6", "") == "relu2":
        return torch.relu(x) - torch.relu(x - 6.0)
    return torch.nn.functional.relu6(x)


class _R6S(torch.nn.Module):
    """hardsigmoid(z) = relu6(z + 3) / 6 with the + 3 folded into the preceding conv's bias (no hardsigmoid kernel)"""
    def forward(self, x):
        return _relu6(x) * (1.0 / 6.0)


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
        return x * (_relu6(x + 3.0) * (1.0 / 6.0))


def _hardswish(m):
    n = 0
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if isinstance(c, torch.nn.Hardswish):
                mod._modules[k] = _HSW(); n += 1
    return n


class _Interp(torch.nn.Module):
    """bilinear resize (align_corners=False) of [n, c, h, w] -> [n, c, H, W] as one Linear over the flattened spatial
    axis (constant interpolation matrix, rows sum to 1); exact up to fp32 summation order."""
    def __init__(self, hw_in, hw_out):
        super().__init__()
        import torch.nn.functional as F
        (h, w), (H, W) = hw_in, hw_out
        eye = torch.eye(h * w).reshape(h * w, 1, h, w)
        M = F.interpolate(eye, size=(H, W), mode="bilinear", align_corners=False).reshape(h * w, H * W)
        self.lin = torch.nn.Linear(h * w, H * W, bias=False)
        self.lin.weight.data = M.t().contiguous()
        self.hw_out = (H, W)

    def forward(self, x):
        n, c = x.shape[0], x.shape[1]
        return self.lin(x.flatten(2)).reshape(n, c, self.hw_out[0], self.hw_out[1])


def _affine(c, w, b):
    """per-channel y = w x + b as an eval BatchNorm2d (mean 0, var 1 - 2^-24, eps 2^-24: var + eps = 1 exactly in fp32);
    the FireSim int8 extractor has no
    scalar add / mul, but lowers BatchNorm2d to batchnorm2d_s8 (fp16 island: batchnorm2d_f16)"""
    bn = torch.nn.BatchNorm2d(c, eps=2.0 ** -24)
    bn.weight.data.fill_(w); bn.bias.data.fill_(b); bn.running_mean.zero_(); bn.running_var.fill_(1.0 - 2.0 ** -24)
    return bn.eval()


class _HSWfs(torch.nn.Module):
    """hardswish(x) = x * (relu6(x + 3) / 6) with the + 3 and the / 6 as per-channel affines (FireSim graph)"""
    def __init__(self, c):
        super().__init__()
        self.p3, self.r6, self.d6 = _affine(c, 1.0, 3.0), torch.nn.ReLU6(), _affine(c, 1.0 / 6.0, 0.0)

    def forward(self, x):
        return x * self.d6(self.r6(self.p3(x)))


class _R6Sfs(torch.nn.Module):
    """SE hardsigmoid relu6(z + 3) / 6 (+ 3 already in fc2's bias) with the / 6 as a per-channel affine"""
    def __init__(self, c):
        super().__init__()
        self.r6, self.d6 = torch.nn.ReLU6(), _affine(c, 1.0 / 6.0, 0.0)

    def forward(self, x):
        return self.d6(self.r6(x))


class _Bcast(torch.nn.Module):
    """x * s for s [n, c, 1, 1] (channel-gate broadcast; this tree's FX int8 extractor lowers it to mul_c1_s8)"""
    def __init__(self, hw):
        super().__init__()
        self.up = torch.nn.Upsample(size=tuple(hw), mode="nearest")

    def forward(self, x, s):
        return x * s


class _SEfs(torch.nn.Module):
    """torchvision SqueezeExcitation with the broadcast multiply as _Bcast"""
    def __init__(self, se, hw):
        super().__init__()
        self.avgpool, self.fc1, self.activation, self.fc2, self.scale_activation = (
            se.avgpool, se.fc1, se.activation, se.fc2, se.scale_activation)
        self.bc = _Bcast(hw)

    def forward(self, x):
        s = self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))
        return self.bc(x, s)


def _fs_rewrite(m, hw):
    """FireSim forms: hardswish / SE hardsigmoid -> _HSWfs / _R6Sfs (channel counts from a shape probe), global
    AdaptiveAvgPool2d(1) -> AvgPool2d over the static input size (the int8 extractor lowers AvgPool2d, not the adaptive
    form). Exact in fp32 up to rounding."""
    shapes = {}
    hooks = [mod.register_forward_hook(lambda mod_, i_, o_: shapes.__setitem__(id(mod_), tuple(i_[0].shape)))
             for mod in m.modules() if isinstance(mod, (torch.nn.Hardswish, torch.nn.AdaptiveAvgPool2d, _HSW, _R6S))]
    with torch.no_grad():
        m(torch.zeros(1, 3, *hw))
    for h in hooks: h.remove()
    from torchvision.ops.misc import SqueezeExcitation
    se_hw = {}
    hooks = [mod.register_forward_hook(lambda mod_, i_, o_: se_hw.__setitem__(id(mod_), tuple(i_[0].shape[2:])))
             for mod in m.modules() if isinstance(mod, SqueezeExcitation)]
    with torch.no_grad():
        m(torch.zeros(1, 3, *hw))
    for h in hooks: h.remove()
    n = [0, 0, 0, 0]
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if isinstance(c, SqueezeExcitation):
                mod._modules[k] = _SEfs(c, se_hw[id(c)]); n[3] += 1
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if isinstance(c, (torch.nn.Hardswish, _HSW)):
                mod._modules[k] = _HSWfs(shapes[id(c)][1]); n[0] += 1
            elif isinstance(c, _R6S):
                mod._modules[k] = _R6Sfs(shapes[id(c)][1]); n[1] += 1
            elif isinstance(c, torch.nn.AdaptiveAvgPool2d):
                sh = shapes[id(c)]
                mod._modules[k] = torch.nn.AvgPool2d((sh[2], sh[3])); n[2] += 1
    return n


def _strip_identity(m):
    """drop the Identity placeholders the BN fold leaves inside Sequentials (the FireSim int8 extractor rejects them)"""
    for mod in m.modules():
        if isinstance(mod, torch.nn.Sequential):
            for k in [k for k, c in mod._modules.items() if isinstance(c, torch.nn.Identity)]:
                del mod._modules[k]


class FSSeg(torch.nn.Module):
    """hw-suite fs-nets FireSim graph of the same trained network (MB_SEG_FS=1; opt-in on the consolidated branch): the FireSim int8
    extractor takes no get_attr constants, so (1) the ImageNet normalisation runs on the host (graph input = normalised
    RGB), (2) the global pools stay AdaptiveAvgPool2d (FireSim has adaptive_avg_pool2d kernels; no _GAP matmul), (3) the
    LR-ASPP head's bilinear resize is moved behind high_classifier (both linear, bilinear rows sum to 1: exact up to fp32
    order) and written as a Linear over the 6 x 10 -> 23 x 40 spatial axis (7 channels instead of 128)."""
    def __init__(self, m, hw):
        super().__init__()
        self.bb, h = m.bb, m.head
        self.cbr, self.scale, self.low_classifier, self.high_classifier = h.cbr, h.scale, h.low_classifier, h.high_classifier
        with torch.no_grad():
            f = self.bb(torch.zeros(1, 3, *hw))
        self.interp = _Interp(tuple(f["high"].shape[-2:]), tuple(f["low"].shape[-2:]))
        self.bc = _Bcast(tuple(f["high"].shape[-2:]))

    def forward(self, xn):
        f = self.bb(xn)
        low, high = f["low"], f["high"]
        x = self.bc(self.cbr(high), self.scale(high))
        return self.low_classifier(low) + self.interp(self.high_classifier(x))


FS = os.environ.get("MB_SEG_FS", "0") == "1"  # consolidated-2026-12: opt-in (the hw-suite FireSim tree defaulted to 1)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalise(x):
    """host-side ImageNet normalisation of the FireSim graph's input (MB_SEG_FS=1)"""
    return (x - MEAN) / STD


def reference_model():
    """the trained network as trained (fp32 reference: RGB 0..1 in, logits at H/8 out)"""
    if "ref" not in _M:
        m = S.SegNet(ARCH, pretrained=False, full_res=False)
        m.load_state_dict(torch.load(os.environ["MB_SEG_CKPT"], map_location="cpu"))
        _M["ref"] = m.eval()
    return _M["ref"]


def get_model():
    if FS and "fs" not in _M:
        m = S.SegNet(ARCH, pretrained=False, full_res=False)
        m.load_state_dict(torch.load(os.environ["MB_SEG_CKPT"], map_location="cpu"))
        m.eval(); print("lraspp_seg (FireSim graph): batchnorms folded", _fold_bn(m), "SE hardsigmoid as relu6 / 6",
                        _se_hardsigmoid(m), "hardswish as x relu6(x+3)/6", _hardswish(m),
                        "FireSim forms (hswish, hsig, avgpool, SE bcast)", _fs_rewrite(m, (H, W)))
        _strip_identity(m)
        _M["fs"] = FSSeg(m, (H, W)).eval()
    if FS:
        return _M["fs"]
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
    x = frames(1)[0]
    return normalise(x) if FS else x


def get_calibration_samples(n):
    return [normalise(x) for x in frames(n)] if FS else frames(n)


def get_precision_spec():
    """hw-suite fs-nets (H14f) mixed plans. MB_SEG_MIXED=2: every op in fp16 except the global pools and the head resize
    (int8: no _f16 kernel / island simulator), i.e. the K1 fp16 rung's precision on this tree's mixed path.
    MB_SEG_MIXED=1: every depthwise conv and every non-conv op
    (hardswish / SE / LR-ASPP head elementwise, global-pool matmuls, sigmoid) in fp16; regular (pointwise / stem / head)
    convs stay int8 so they can run on Gemmini. Names are the FX node / module names of the traced wrapper. Unset: {}."""
    if os.environ.get("MB_SEG_MIXED", "0") not in ("1", "2"):
        return {}
    import torch.fx as fx
    gm = fx.symbolic_trace(get_model())
    mods = dict(gm.named_modules())
    keep_int8 = os.environ.get("MB_SEG_INT8_KINDS", "conv" if os.environ.get("MB_SEG_MIXED") == "1" else "")
    names = []
    for n in gm.graph.nodes:
        if n.op == "call_module":
            m = mods.get(str(n.target))
            if isinstance(m, torch.nn.Conv2d) and not (m.groups > 1 and m.groups == m.in_channels) and "conv" in keep_int8:
                continue
            if isinstance(m, (torch.nn.AvgPool2d, torch.nn.Linear)) and os.environ.get("MB_SEG_MIXED") == "2" \
                    and os.environ.get("MB_SEG_POOL_F16", "1") == "1":
                names.append(str(n.target))             # global pools -> adaptive_avg_pool2d_f16, head resize -> linear_f16
            if isinstance(m, (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU6, torch.nn.Sigmoid)):
                names.append(str(n.target))             # depthwise convs, hswish / hsig affines + relu6, head sigmoid
            # ReLUs fuse into their conv's clamp (promoted with it); global pools / the head resize stay int8
        elif n.op == "call_function" and getattr(n.target, "__name__", "") == "mul":
            names.append(n.name)                        # hardswish / SE / head gate multiplies
        elif n.op in ("call_function", "call_method") and os.environ.get("MB_SEG_MIXED") == "2" and \
                getattr(n.target, "__name__", str(n.target)) in ("flatten", "reshape"):
            names.append(n.name)                        # the head resize's views (no int8 round trip around them)
        elif n.op == "call_function" and getattr(n.target, "__name__", "") == "add" and \
                os.environ.get("MB_SEG_MIXED") == "2":
            names.append(n.name)                        # residual / head adds (MB_SEG_MIXED=2)
    out = []
    for x in names:
        if x not in out:
            out.append(x)
    return {"fp16_ops": out}


def get_input_dtypes():
    """MB_SEG_MIXED=2: the graph input (normalised RGB) is fp16, as the K1 fp16 rung (no int8 input quantization)"""
    return ["f16"] if os.environ.get("MB_SEG_MIXED") == "2" else ["i8"]
