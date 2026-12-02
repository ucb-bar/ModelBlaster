"""Light perception candidates of the forest_dog ViPlanner loop (vq-light-percep) as ModelBlaster --models. The
wrappers are the host ones of /scratch2/dima/vq_light_percep/code/percep.py (weights from the HF cache and
/scratch2/dima/vq_light_percep/dl); the graph is the network only (preprocessing and the class argmax stay on the host).

  MB_LP_NET   segf_cs (SegFormer-B0 Cityscapes 1024) | segf_ade (SegFormer-B0 ADE20K 512) | bisenet (BiSeNetV2 Cityscapes)
              | midas (MiDaS v2.1 small) | litemono (Lite-Mono 640x192 KITTI)
  MB_LP_H, MB_LP_W  input size
  MB_LP_IMAGES      directory of RGB frames (camera crops) for the sample input
Outputs: segformer logits [1, C, H/4, W/4]; bisenet logits [1, 19, H/8, W/8] (host upsamples); midas inverse depth [1, H, W];
litemono disparity (sigmoid) [1, 1, H, W]."""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LP = "/scratch2/dima/vq_light_percep/code"
NET = os.environ.get("MB_LP_NET", "segf_cs")
H, W = int(os.environ.get("MB_LP_H", 256)), int(os.environ.get("MB_LP_W", 448))
IMAGES = os.environ.get("MB_LP_IMAGES", "/scratch2/dima/vq_light_percep/data/x3_png")
_M = {}


def _sdpa_forward(self, hidden_states, height, width, output_attentions=False):
    """SegformerEfficientSelfAttention.forward with F.scaled_dot_product_attention (same math: softmax(q k^T /
    sqrt(d)) v, dropout off in eval), so the extractor emits its sdpa op (the htp runtime has no plain bmm kind)."""
    b, n, _ = hidden_states.shape
    nh, hd = self.num_attention_heads, self.attention_head_size
    q = self.query(hidden_states).view(b, -1, nh, hd).transpose(1, 2)
    if self.sr_ratio > 1:
        c = hidden_states.shape[2]
        hs = hidden_states.permute(0, 2, 1).reshape(b, c, height, width)
        hs = self.sr(hs).reshape(b, c, -1).permute(0, 2, 1)
        hidden_states = self.layer_norm(hs)
    k = self.key(hidden_states).view(b, -1, nh, hd).transpose(1, 2)
    v = self.value(hidden_states).view(b, -1, nh, hd).transpose(1, 2)
    ctx = F.scaled_dot_product_attention(q, k, v)
    ctx = ctx.permute(0, 2, 1, 3).reshape(b, -1, self.all_head_size)
    return (ctx, None) if output_attentions else (ctx,)


class _Segf(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
        import types
        from transformers.models.segformer.modeling_segformer import SegformerEfficientSelfAttention as A
        for mod in m.modules():
            if isinstance(mod, A):
                mod.forward = types.MethodType(_sdpa_forward, mod)

    def forward(self, x):
        return self.m(pixel_values=x).logits


class _Lite(nn.Module):
    def __init__(self, e, d):
        super().__init__(); self.e, self.d = e, d

    def forward(self, x):
        return self.d(self.e(x))[("disp", 0)]


def _fold_bn(m):
    """Fold every BatchNorm2d that directly follows a Conv2d (ConvBNReLU .conv/.bn pairs and Conv2d, BatchNorm2d pairs in
    Sequentials) into the conv (eval statistics; exact up to rounding); the fp16 htp path has no batchnorm kind."""
    def fold(conv, bn):
        w = conv.weight.data; s = bn.weight.data / torch.sqrt(bn.running_var + bn.eps)
        conv.weight.data = w * s.view(-1, 1, 1, 1)
        b = conv.bias.data if conv.bias is not None else torch.zeros_like(bn.running_mean)
        conv.bias = nn.Parameter((b - bn.running_mean) * s + bn.bias.data)
    n = 0
    for mod in m.modules():
        if isinstance(getattr(mod, "conv", None), nn.Conv2d) and isinstance(getattr(mod, "bn", None), nn.BatchNorm2d):
            fold(mod.conv, mod.bn); mod.bn = nn.Identity(); n += 1
        if isinstance(mod, nn.Sequential):
            ch = list(mod._modules.items())
            for (k0, a), (k1, b) in zip(ch, ch[1:]):
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                    fold(a, b); mod._modules[k1] = nn.Identity(); n += 1
    left = sum(isinstance(x, nn.BatchNorm2d) for x in m.modules())
    return n, left


def _bisenet_rest(m):
    """vq-ports: the two non-conv leftovers of BiSeNetV2 as kinds every backend runs. The CE block's BatchNorm before
    conv_gap (a 1x1 conv on the 1x1 pooled vector) folds into that conv from the input side (W' = W s, b' = b + W t,
    float64); BGA's AvgPool2d(3, 2, 1) (count_include_pad) becomes a depthwise conv with weights 1/9 (sum x / 9 vs
    sum(x / 9): rounding differences only)."""
    ce = m.segment.S5_5
    bn, cv = ce.bn, ce.conv_gap.conv
    s = (bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps))
    t = bn.bias.double() - bn.running_mean.double() * s
    W = cv.weight.data.double()
    b = cv.bias.data.double() if cv.bias is not None else torch.zeros(W.shape[0], dtype=torch.float64)
    cv.bias = nn.Parameter((b + (W[:, :, 0, 0] * t[None, :]).sum(1)).float())
    cv.weight.data = (W * s.view(1, -1, 1, 1)).float()
    ce.bn = nn.Identity()
    seq = m.bga.left2
    for k, mod in list(seq._modules.items()):
        if isinstance(mod, nn.AvgPool2d):
            C = 128
            dw = nn.Conv2d(C, C, mod.kernel_size, mod.stride, mod.padding, groups=C, bias=False)
            dw.weight.data.fill_(1.0 / (dw.kernel_size[0] * dw.kernel_size[1]))
            seq._modules[k] = dw


class _Refl1(nn.Module):
    """vq-ports: ReflectionPad2d(1) as slices + concatenations (x[1], x, x[-2] along W, then along H): the generic
    lowering turns them into strided copies and catn (data movement every backend runs), exactly the same values."""

    def forward(self, x):
        x = torch.cat([x[:, :, :, 1:2], x, x[:, :, :, -2:-1]], dim=3)
        return torch.cat([x[:, :, 1:2, :], x, x[:, :, -2:-1, :]], dim=2)


def _refl_cat(m):
    n = 0
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if isinstance(c, nn.ReflectionPad2d) and tuple(c.padding) == (1, 1, 1, 1):
                mod._modules[k] = _Refl1(); n += 1
    return n


class _PadConv(nn.Module):
    """vq-ports: a TF-'SAME' conv (geffnet Conv2dSameExport, which creates its ZeroPad2d lazily inside forward and so
    breaks the FX tracer) with its pad fixed for the traced input size: symmetric pads fold into the conv's padding,
    asymmetric ones stay an F.pad (the generic lowering's data movement)."""

    def __init__(self, conv, pad):
        super().__init__()
        l, r, t, b = pad
        self.pad = None if (l == r and t == b) else (l, r, t, b)
        self.conv = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                              (t, l) if self.pad is None else 0, conv.dilation, conv.groups, conv.bias is not None)
        self.conv.weight.data = conv.weight.data
        if conv.bias is not None:
            self.conv.bias.data = conv.bias.data

    def forward(self, x):
        if self.pad is None:
            return self.conv(x)
        l, r, t, b = self.pad
        if l == 0 and t == 0 and r <= 1 and b <= 1:        # SAME with stride 2: zeros after the last column / row, as
            n, c, h, w = x.shape                           # concatenations (catn, data movement; F.pad became a gather)
            if r:
                x = torch.cat([x, torch.zeros(n, c, h, r, dtype=x.dtype)], dim=3)
            if b:
                x = torch.cat([x, torch.zeros(n, c, b, x.shape[3], dtype=x.dtype)], dim=2)
            return self.conv(x)
        return self.conv(F.pad(x, self.pad))


def _midas_static_pads(m):
    with torch.no_grad():
        m(torch.zeros(1, 3, H, W))                     # eager pass: every Conv2dSameExport builds its pad for this size
    n = 0
    for mod in m.modules():
        for k, c in list(mod._modules.items()):
            if type(c).__name__ == "Conv2dSameExport" and c.pad is not None:
                mod._modules[k] = _PadConv(c, tuple(int(v) for v in c.pad.padding)); n += 1
    return n


def get_model():
    if "m" in _M:
        return _M["m"]
    if LP not in sys.path:
        sys.path.insert(0, LP)
    import percep as P
    if NET in ("segf_cs", "segf_ade"):
        rid = {"segf_cs": "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
               "segf_ade": "nvidia/segformer-b0-finetuned-ade-512-512"}[NET]
        m = _Segf(P.SegformerHF("cpu", rid, (H, W)).m)
        dh = m.m.decode_head                    # vq-ports: decode head BatchNorm folded into linear_fuse (1x1 conv)
        bn, cv = dh.batch_norm, dh.linear_fuse
        sc = bn.weight.data.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        b0 = cv.bias.data.double() if cv.bias is not None else torch.zeros(cv.weight.shape[0], dtype=torch.float64)
        cv.weight.data = (cv.weight.data.double() * sc.view(-1, 1, 1, 1)).float()
        cv.bias = nn.Parameter(((b0 - bn.running_mean.double()) * sc + bn.bias.data.double()).float())
        dh.batch_norm = nn.Identity()
    elif NET == "bisenet":
        m = P.BiSeNetV2("cpu", (H, W)).m
        m.head.conv_out[2] = nn.Identity()      # the head's x8 bilinear upsample runs on the host (logits at H/8)
        print("bisenet bn folded / left", _fold_bn(m.eval()))
        _bisenet_rest(m)
    elif NET == "midas":
        m = P.MidasSmall("cpu", (H, W)).m
        print("midas same-pad convs made static", _midas_static_pads(m.eval()))
    elif NET == "litemono":
        lm = P.LiteMono("cpu", (H, W)); m = _Lite(lm.enc, lm.dec)
        print("litemono reflection pads replaced", _refl_cat(m))
    _M["m"] = m.eval()
    return _M["m"]


def frames(n, offset=0):
    from PIL import Image
    fs = sorted(glob.glob(f"{IMAGES}/*.png") + glob.glob(f"{IMAGES}/*.jpg"))
    out = []
    for f in fs[offset:offset + n]:
        a = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)[None]
        if NET in ("segf_cs", "segf_ade", "midas"):
            x = F.interpolate(a, size=(H, W), mode="bilinear" if NET != "midas" else "bicubic", align_corners=False)
            x = (x.clamp(0, 1) - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        elif NET == "bisenet":
            x = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
            x = (x - torch.tensor([0.3257, 0.3690, 0.3223]).view(1, 3, 1, 1)) / torch.tensor([0.2112, 0.2148, 0.2115]).view(1, 3, 1, 1)
        else:
            x = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1)
        out.append(x.contiguous())
    return out


def get_sample_input():
    return frames(1)[0]


def get_calibration_samples(n):
    return frames(n)
