"""OmniVLA-edge (NHirose/OmniVLA, MIT; HF NHirose/omnivla-edge) with a 2-D pose goal (modality 4), split into the graphs a
deployment runs and re-stated with plain ops (conv2d with BatchNorm folded, silu, sigmoid, spatial mean (the avg pools),
linear, layer_norm, bmm + softmax, gelu, relu, cat) so it lowers to ModelBlaster's generic fp32 ops. OMNI_PART selects:

  enc   image [1, 3, 96, 96] (ImageNet-normalised on the host) -> token [1, 1024]
        EfficientNet-B0 obs_encoder (extract_features, avg pool) + compress_obs_enc. One call per new frame; the
        deployment keeps a ring of the last 6 tokens (frames 0.3 s apart), so a plan costs one encoder pass.
        TF "same" padding of the stride-2 convs (asymmetric) is a cat with zero rows / columns, then an unpadded conv.
  head  tokens [1, 6, 1024] (oldest first), goal [1, 4] = (x / 0.1, y / 0.1, cos, sin) in the robot frame
        -> raw actions [1, 32] (8 x (dx, dy, c, s)); the host takes the cumsum of dx / dy (x 0.1 m) and normalises c / s.
        local_goal + positional encoding + the 4-layer pre-norm transformer over the 7 unmasked tokens (6 observations
        and the pose goal) + the masked mean (the release's avg_pool_mask for modality 4 is exactly the mean of these 7)
        + the MLP with the modality index (4) appended + action_predictor.

Modality 4 masks the map, goal-image and language tokens (key padding and zero weight in the pool), so their encoders
(EfficientNet-B0 on 9 / 6 channels and the CLIP FiLM branch) do not affect the output and are not part of the graphs.
check() compares the chain with the released module.
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = os.environ.get("OMNI_CKPT", "/scratch2/dima/planner_port/dl/omnivla/omnivla-edge.pth")
SRC = os.environ.get("OMNI_VENDOR", "/scratch2/dima/planner_eval/vendor/omnivla")
PART = os.environ.get("OMNI_PART", "enc")
E, NH, NCTX = 1024, 4, 6
_M = {}


def release():
    """the released module (eval, CPU, fp32), built as the release's inference script does."""
    if "m" not in _M:
        if SRC not in sys.path:
            sys.path.insert(0, SRC)
        from model_omnivla_edge import OmniVLA_edge  # noqa: PLC0415
        m = OmniVLA_edge(context_size=5, len_traj_pred=8, learn_angle=True, obs_encoder="efficientnet-b0",
                         obs_encoding_size=1024, late_fusion=False, mha_num_attention_heads=4,
                         mha_num_attention_layers=4, mha_ff_dim_factor=4)
        m.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=True)
        _M["m"] = m.eval()
    return _M["m"]


# ------------------------------------------------------------------------------------------ EfficientNet-B0
def _fold(conv, bn):
    """conv (no bias) + eval BatchNorm -> nn.Conv2d with bias (padding 0; same-padding handled by _Pad)."""
    w = conv.weight.detach()
    s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    c = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, 0, groups=conv.groups, bias=True)
    c.weight.data.copy_(w * s[:, None, None, None])
    c.bias.data.copy_(bn.bias.detach() - bn.running_mean * s)
    return c


class _Pad(nn.Module):
    """TF-style same padding (Conv2dDynamicSamePadding of efficientnet_pytorch) as cat with zero rows / columns."""

    def __init__(self, C, H, W, k, s):
        super().__init__()
        oh, ow = math.ceil(H / s), math.ceil(W / s)
        ph, pw = max((oh - 1) * s + k - H, 0), max((ow - 1) * s + k - W, 0)
        self.p = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        l, r, t, b = self.p
        self.register_buffer("zl", torch.zeros(1, C, H, l)); self.register_buffer("zr", torch.zeros(1, C, H, r))
        self.register_buffer("zt", torch.zeros(1, C, t, W + l + r)); self.register_buffer("zb", torch.zeros(1, C, b, W + l + r))
        self.out_hw = (oh, ow)

    def forward(self, x):
        l, r, t, b = self.p
        if l or r:
            x = torch.cat([z for z, n in ((self.zl, l), (x, 1), (self.zr, r)) if n], dim=3)
        if t or b:
            x = torch.cat([z for z, n in ((self.zt, t), (x, 1), (self.zb, b)) if n], dim=2)
        return x


class _SConv(nn.Module):
    def __init__(self, conv, bn, C, H, W):
        super().__init__()
        k, s = conv.kernel_size[0], conv.stride[0]
        self.pad = _Pad(C, H, W, k, s)
        self.c = _fold(conv, bn)
        self.out_hw = self.pad.out_hw

    def forward(self, x):
        return self.c(self.pad(x))


NPU_POOL = os.environ.get("OMNI_POOL", "") == "lin"     # opt-in: spatial means and the SE gate broadcast as linears (NPU kinds)


def _smean(x, ones_hw):
    """[1, C, H, W] -> [1, C]: mean over H x W (NPU_POOL: a linear with constant weight 1 / HW, else a reduce)."""
    if NPU_POOL:
        return F.linear(x.flatten(2), ones_hw)[:, :, 0]
    return x.flatten(2).mean(dim=2)


class _MB(nn.Module):
    """MBConvBlock (eval): expand 1x1 + BN + swish, depthwise + BN + swish, squeeze-excite, project 1x1 + BN, skip."""

    def __init__(self, blk, H, W):
        super().__init__()
        a = blk._block_args
        self.expand = a.expand_ratio != 1
        cin = a.input_filters
        cexp = cin * a.expand_ratio
        if self.expand:
            self.e = _fold(blk._expand_conv, blk._bn0)
        self.dw = _SConv(blk._depthwise_conv, blk._bn1, cexp, H, W)
        self.out_hw = self.dw.out_hw
        self.se = blk.has_se
        if self.se:
            r, x = blk._se_reduce, blk._se_expand
            self.se_r = nn.Linear(r.in_channels, r.out_channels); self.se_r.weight.data.copy_(r.weight[:, :, 0, 0]); self.se_r.bias.data.copy_(r.bias)
            self.se_x = nn.Linear(x.in_channels, x.out_channels); self.se_x.weight.data.copy_(x.weight[:, :, 0, 0]); self.se_x.bias.data.copy_(x.bias)
        self.p = _fold(blk._project_conv, blk._bn2)
        self.skip = a.id_skip and a.stride in (1, [1], [1, 1]) and a.input_filters == a.output_filters
        if isinstance(a.stride, (list, tuple)):
            self.skip = a.id_skip and all(s == 1 for s in a.stride) and a.input_filters == a.output_filters
        self.cexp = cexp
        oh, ow = self.out_hw
        self.register_buffer("avg", torch.full((1, oh * ow), 1.0 / (oh * ow)))
        self.register_buffer("bc", torch.ones(oh * ow, 1))
        self.hw = (oh, ow)

    def forward(self, x):
        h = F.silu(self.e(x)) if self.expand else x
        h = F.silu(self.dw(h))
        if self.se:
            s = _smean(h, self.avg)
            s = torch.sigmoid(self.se_x(F.silu(self.se_r(s))))
            if NPU_POOL:       # gate broadcast over H x W as an outer product (K = 1 linear), then a same-shape multiply
                h = h * F.linear(s.reshape(self.cexp, 1), self.bc).reshape(1, self.cexp, *self.hw)
            else:
                h = h * s.reshape(1, self.cexp, 1, 1)
        h = self.p(h)
        return h + x if self.skip else h


class Enc(nn.Module):
    def __init__(self, H=96, W=96):
        super().__init__()
        m = release()
        en = m.obs_encoder
        self.stem = _SConv(en._conv_stem, en._bn0, 3, H, W)
        h, w = self.stem.out_hw
        blocks = []
        for b in en._blocks:
            blocks.append(_MB(b, h, w)); h, w = blocks[-1].out_hw
        self.blocks = nn.ModuleList(blocks)
        self.head = _fold(en._conv_head, en._bn1)
        self.register_buffer("avg", torch.full((1, h * w), 1.0 / (h * w)))
        self.comp = nn.Linear(1280, E)
        self.comp.weight.data.copy_(m.compress_obs_enc.weight); self.comp.bias.data.copy_(m.compress_obs_enc.bias)

    def forward(self, img):
        x = F.silu(self.stem(img))
        for b in self.blocks:
            x = b(x)
        x = F.silu(self.head(x))
        return self.comp(_smean(x, self.avg))


# ------------------------------------------------------------------------------------------ transformer head
def _attn(x, q, k, v, o):
    n = x.shape[0]; d = E // NH
    qh = q(x).reshape(n, NH, d).permute(1, 0, 2)
    kh = k(x).reshape(n, NH, d).permute(1, 2, 0)
    vh = v(x).reshape(n, NH, d).permute(1, 0, 2)
    a = torch.bmm(F.softmax(torch.bmm(qh, kh) * (d ** -0.5), dim=-1), vh)
    return o(a.permute(1, 0, 2).reshape(n, E))


class _Layer(nn.Module):
    """nn.TransformerEncoderLayer(1024, 4, 4096, gelu, norm_first=True)"""

    def __init__(self, L):
        super().__init__()
        W, B = L.self_attn.in_proj_weight.detach(), L.self_attn.in_proj_bias.detach()
        self.q, self.k, self.v = (nn.Linear(E, E) for _ in range(3))
        for j, m in enumerate((self.q, self.k, self.v)):
            m.weight.data.copy_(W[j * E:(j + 1) * E]); m.bias.data.copy_(B[j * E:(j + 1) * E])
        self.o = L.self_attn.out_proj
        self.n1, self.n2, self.l1, self.l2 = L.norm1, L.norm2, L.linear1, L.linear2

    def forward(self, x):
        x = x + _attn(self.n1(x), self.q, self.k, self.v, self.o)
        return x + self.l2(F.gelu(self.l1(self.n2(x))))


class Head(nn.Module):
    def __init__(self, modality=4):
        super().__init__()
        m = release()
        self.goal = m.local_goal[0]
        self.register_buffer("pe", m.decoder.positional_encoding.pos_enc[0, :NCTX + 1].clone())   # [7, 1024]
        self.layers = nn.ModuleList(_Layer(L) for L in m.decoder.sa_decoder.layers)
        ol = m.decoder.output_layers
        # first output layer takes [mean (1024), modality index]: fold the constant modality column into the bias
        self.o0 = nn.Linear(E, ol[0].out_features)
        self.o0.weight.data.copy_(ol[0].weight[:, :E]); self.o0.bias.data.copy_(ol[0].bias + ol[0].weight[:, E] * float(modality))
        self.rest = nn.ModuleList(ol[1:])
        self.act = m.action_predictor[0]

    def forward(self, tokens, goal):
        x = torch.cat([tokens[0], self.goal(goal)], dim=0) + self.pe                  # [7, 1024]
        for L in self.layers:
            x = L(x)
        h = F.relu(self.o0(x.mean(dim=0, keepdim=True)))
        for L in self.rest:
            h = F.relu(L(h))
        return self.act(h)                                                            # [1, 32]


_B = {}


def build(part: str = PART):
    if part not in _B:
        _B[part] = {"enc": Enc, "head": Head}[part]().eval()
    return _B[part]


def sample_inputs(part: str = PART, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    if part == "enc":
        return [torch.randn(1, 3, 96, 96, generator=g)]
    return [torch.randn(1, NCTX, E, generator=g), torch.tensor([[50.0, 10.0, 0.98, 0.2]])]


def get_model():
    return build()


def get_sample_input():
    f = os.environ.get("OMNI_SAMPLE")
    if f:
        import numpy as np  # noqa: PLC0415
        z = np.load(f)
        return [torch.from_numpy(z[k]) for k in sorted(z.files)]
    return sample_inputs()


def post(raw):
    """raw [n, 32] -> waypoints [n, 8, 4]: cumsum x / y (units of 0.1 m), normalised (cos, sin)."""
    a = raw.reshape(raw.shape[0], 8, 4).clone()
    a[:, :, :2] = torch.cumsum(a[:, :, :2], dim=1)
    a[:, :, 2:] = F.normalize(a[:, :, 2:], dim=-1)
    return a


@torch.no_grad()
def check(n=4, seed=0):
    """chain (enc x 6 + head) vs the released forward with modality 4 on random frames; max |diff| of the waypoints."""
    m = release(); g = torch.Generator().manual_seed(seed)
    enc, head = build("enc"), build("head")
    out = []
    for _ in range(n):
        obs = torch.randn(1, 18, 96, 96, generator=g)
        gp = torch.tensor([[float(torch.randint(10, 80, (1,), generator=g)), float(torch.randint(-40, 40, (1,), generator=g)), 0.8, 0.6]])
        black = torch.zeros(1, 3, 96, 96)
        ref, _, _ = m(obs, gp, torch.cat([black, black, obs[:, 15:]], 1), obs[:, 15:], torch.tensor([4]), torch.zeros(1, 512),
                      torch.randn(1, 3, 224, 224, generator=g))
        tok = torch.cat([enc(obs[:, 3 * i:3 * i + 3]) for i in range(NCTX)], 0)[None]
        ours = post(head(tok, gp))
        out.append(float((ours - ref).abs().max()))
    return out


if __name__ == "__main__":
    print("max |diff| per sample:", check())
