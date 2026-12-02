"""Grounding-DINO-tiny (IDEA-Research/grounding-dino-tiny, Apache-2.0) as two FX-traceable graphs for the fp16 flow
(vq-lang-gd). HF transformers 4.57 GroundingDinoForObjectDetection is re-stated with fixed shapes (image 750 x 1333 =
the processor's size for a 640 x 360 camera frame, padded by the host to 752 x 1336 = the Swin patch multiple; T = 16
text tokens) as plain modules:

  text   emb [1, T, 768] (BERT word + position + token-type embeddings, gathered and summed on the host), the
         additive text self-attention mask [1, T, T] (0 / -30000, from generate_masks_with_special_tokens_and_
         transfer_map) -> text features [1, T, 256] (12 BERT layers + text_projection). Runs once per command.
  image  pixels as 4 x 4 patches [1, 188 * 334, 48] (normalised, zero padded right / bottom to 752 x 1336, (c, kh, kw)
         per patch: the Swin patch embedding becomes a linear), text features [1, T, 256], text position
         embedding [1, T, 256] (sine of the phrase position ids, host), text self mask [1, T, T] (additive), text key
         mask [1, T] (additive 0 / -30000 for padded tokens) -> [1, 900, T + 4]: contrastive logits (padded token
         columns are garbage; the host masks them) and boxes (cx, cy, w, h). Runs per frame.

Re-statement choices (all exact up to fp32 rounding unless noted):
  * Swin windows / shifted windows / patch merging / Swin padding as RowGather (one row gather with a constant index,
    -1 = zero row) instead of pad + roll + partition chains; windows ordered by mask class.
  * Swin attention: scale folded into the query weights, relative position bias (+ the shift mask, -100) as one
    additive constant per block.
  * Multi-scale deformable attention as one leaf module (MSDA, kind `msda`): value [Nv, 256], raw sampling offsets
    [Nq, 256], softmaxed attention weights [Nq, 128] (and the decoder's reference boxes [Nq, 4]); the encoder's
    reference points (valid ratios 1) are implied by the query index. Reference = HF's grid_sample path.
  * Bi-attention fusion: HF's max subtraction / +-50000 clamps dropped (softmax is shift invariant; the clamps do not
    bind at these magnitudes); text-to-image softmax over the 20906 image tokens, P V split in K chunks <= 4096.
  * Two-stage top-k (900 of 20906) as a `topk` op + index_select of the proposals; invalid proposals carry 30.0
    instead of +inf (sigmoid gives 1.0 either way; logit(1 - 1e-5) after the clamp is the same).
  * GroupNorm(32, 256) of the input projections in token layout (mean over tokens, then over the 8 channels of a group).
  * Masks: -30000 instead of finfo.min / -inf (softmax weights exactly 0 in fp32 either way).

MB_GD_PART = text | image (default image); MB_GD_FRAME = index of the check frame for the sample input (default 0).
check(): this module vs HF fp32 on the check frames (top-5 scores / boxes per frame).
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RID = "IDEA-Research/grounding-dino-tiny"
HF_HOME = os.environ.get("MB_GD_HF_HOME", "/scratch2/dima/lang_event/hf")
IMG_H, IMG_W = 750, 1333
PAD_H, PAD_W = 752, 1336
T = int(os.environ.get("MB_GD_T", 16))
NEG = -30000.0
_M = {}


# ------------------------------------------------------------------------------------------------ leaf ops
def _rowgather_ref(x, idx):
    """x [A, C], idx [J] (int64, -1 = zero row) -> [J, C]"""
    z = torch.cat([x, x.new_zeros(1, x.shape[1])], 0)
    i = torch.where(idx < 0, torch.full_like(idx, x.shape[0]), idx)
    return z.index_select(0, i)


class RowGather(nn.Module):
    """y[j] = x[idx[j]] (rows of C elements), zero row where idx[j] = -1. IR kind row_gather (constant index)."""
    mb_fx_leaf = True

    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", torch.as_tensor(idx, dtype=torch.int64), persistent=False)

    def forward(self, x):
        return _rowgather_ref(x, self.idx)


def msda_ref(value, off, aw, ref, shapes, heads, points, mode, smx=False):
    """HF MultiScaleDeformableAttention (grid_sample, bilinear, zeros, align_corners False) on 2-D tensors:
    value [Nv, heads*D], off [Nq, heads*L*P*2] (raw linear output), aw [Nq, heads*L*P] (softmaxed), ref [Nq, 2] (enc,
    normalised x, y) or [Nq, 4] (dec, cx cy w h) -> [Nq, heads*D]."""
    L = len(shapes)
    Nq = off.shape[0]
    D = value.shape[1] // heads
    off = off.reshape(Nq, heads, L, points, 2)
    aw = aw.reshape(Nq, heads, L * points)
    if smx:
        aw = F.softmax(aw, dim=-1)
    if mode == 0:
        norm = torch.tensor([[w, h] for h, w in shapes], dtype=off.dtype)
        loc = ref[:, None, None, None, :] + off / norm[None, None, :, None, :]
    else:
        loc = ref[:, None, None, None, :2] + off / points * ref[:, None, None, None, 2:] * 0.5
    grids = 2 * loc - 1
    vals = value.split([h * w for h, w in shapes], 0)
    out = []
    for l, (h, w) in enumerate(shapes):
        v = vals[l].reshape(h * w, heads, D).permute(1, 2, 0).reshape(heads, D, h, w)
        g = grids[:, :, l].transpose(0, 1)                                     # [heads, Nq, P, 2]
        out.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))  # [heads, D, Nq, P]
    s = torch.stack(out, -2).flatten(-2)                                       # [heads, D, Nq, L*P]
    o = (s * aw.permute(1, 0, 2)[:, None]).sum(-1)                             # [heads, D, Nq]
    return o.permute(2, 0, 1).reshape(Nq, heads * D)


def wattn_ref(qkv, bias, cls, heads, d):
    """Swin window attention: qkv [nW*49, 3C] (q pre-scaled), bias [ncls, heads, 49, 49], cls [nW] -> [nW*49, C]"""
    nW = cls.shape[0]
    C = heads * d
    x = qkv.reshape(nW, 49, 3, heads, d)
    q, k, v = x[:, :, 0].permute(0, 2, 1, 3), x[:, :, 1].permute(0, 2, 3, 1), x[:, :, 2].permute(0, 2, 1, 3)
    s = torch.matmul(q, k) + bias[cls]
    return torch.matmul(F.softmax(s, dim=-1), v).permute(0, 2, 1, 3).reshape(nW * 49, C)


class WAttn(nn.Module):
    """Swin window attention core (one op, IR kind wattn): per window the class's additive bias (relative position
    bias + shift mask) per head"""
    mb_fx_leaf = True

    def __init__(self, bias, cls, heads, d):
        super().__init__()
        self.register_buffer("bias", bias.contiguous().clone(), persistent=False)
        self.register_buffer("cls", torch.as_tensor(cls, dtype=torch.int64), persistent=False)
        self.heads, self.d = heads, d

    def forward(self, qkv):
        return wattn_ref(qkv, self.bias, self.cls, self.heads, self.d)


class MSDA(nn.Module):
    """Multi-scale deformable attention core (no projections). IR kind msda. mode 0: encoder (reference points of the
    query's own level grid, valid ratios 1; the query set is the value token set), mode 1: decoder (reference boxes
    [Nq, 4] as a 4th input)."""
    mb_fx_leaf = True

    def __init__(self, shapes, heads=8, points=4, mode=0, smx=False):
        super().__init__()
        self.shapes, self.heads, self.points, self.mode = [tuple(s) for s in shapes], heads, points, mode
        self.smx = smx                      # aw input = logits; the softmax over each (query, head)'s points inside
        if mode == 0:
            refs = []
            for h, w in self.shapes:
                ry, rx = torch.meshgrid(torch.linspace(0.5, h - 0.5, h), torch.linspace(0.5, w - 0.5, w), indexing="ij")
                refs.append(torch.stack([rx.reshape(-1) / w, ry.reshape(-1) / h], -1))
            self.register_buffer("ref", torch.cat(refs, 0), persistent=False)

    def forward(self, value, off, aw, ref=None):
        r = self.ref if self.mode == 0 else ref
        return msda_ref(value, off, aw, r, self.shapes, self.heads, self.points, self.mode, self.smx)


# ------------------------------------------------------------------------------------------------ helpers
def _lin(src: nn.Linear, scale: float = 1.0, perm=None):
    m = nn.Linear(src.in_features, src.out_features, bias=src.bias is not None)
    w = src.weight.detach().clone().double() * scale
    b = src.bias.detach().clone().double() * scale if src.bias is not None else None
    if perm is not None:
        w = w[:, perm]
    m.weight.data = w.float()
    if b is not None:
        m.bias.data = b.float()
    return m


def _ln(src: nn.LayerNorm):
    m = nn.LayerNorm(src.normalized_shape, eps=src.eps)
    m.load_state_dict(src.state_dict())
    return m


def _mlp(src):
    return nn.ModuleList([_lin(l) for l in src.layers])


def _run_mlp(layers, x):
    for i, l in enumerate(layers):
        x = l(x)
        if i < len(layers) - 1:
            x = F.relu(x)
    return x


def mha(q, k, v, heads, Sq, Sk, C=256, mask=None):
    """q [Sq, C] (scale folded), k / v [Sk, C] -> [Sq, C]; mask additive, broadcast to [heads, Sq, Sk]"""
    d = C // heads
    qh = q.reshape(Sq, heads, d).permute(1, 0, 2)
    kh = k.reshape(Sk, heads, d).permute(1, 2, 0)
    vh = v.reshape(Sk, heads, d).permute(1, 0, 2)
    s = torch.bmm(qh, kh)
    if mask is not None:
        s = s + mask
    p = F.softmax(s, dim=-1)
    return torch.bmm(p, vh).permute(1, 0, 2).reshape(Sq, C)


# ------------------------------------------------------------------------------------------------ Swin
def _swin_windows(H, W, ws=7, shift=0):
    """Swin's (padded, rolled) window partition of an H x W token grid as a row index into the [H*W] tokens
    (-1 = padding zero), windows ordered by mask class; returns (index [nW*ws*ws], class mask [nW, ws*ws, ws*ws]
    (0 / -100), window order)."""
    Hp, Wp = -(-H // ws) * ws, -(-W // ws) * ws
    grid = torch.full((Hp, Wp), -1, dtype=torch.int64)
    grid[:H, :W] = torch.arange(H * W).reshape(H, W)
    if shift:
        grid = torch.roll(grid, shifts=(-shift, -shift), dims=(0, 1))
    nh, nw = Hp // ws, Wp // ws
    win = grid.reshape(nh, ws, nw, ws).permute(0, 2, 1, 3).reshape(nh * nw, ws * ws)
    img = torch.zeros(Hp, Wp)
    if shift:
        cnt = 0
        for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
            for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                img[hs, wsl] = cnt
                cnt += 1
    mw = img.reshape(nh, ws, nw, ws).permute(0, 2, 1, 3).reshape(nh * nw, ws * ws)
    am = mw[:, None, :] - mw[:, :, None]
    am = torch.where(am != 0, torch.tensor(-100.0), torch.tensor(0.0))
    # class = (last window row, last window col) for shifted blocks; order windows by class
    cls = torch.zeros(nh * nw, dtype=torch.int64)
    if shift:
        r = torch.arange(nh * nw) // nw
        c = torch.arange(nh * nw) % nw
        cls = (r == nh - 1).long() * 2 + (c == nw - 1).long()
    order = torch.argsort(cls, stable=True)
    return win[order].reshape(-1), am[order], order, (Hp, Wp)


class SwinBlock(nn.Module):
    def __init__(self, hf, H, W, heads, shift):
        super().__init__()
        C = hf.layernorm_before.normalized_shape[0]
        self.C, self.heads, self.d = C, heads, C // heads
        self.ln1, self.ln2 = _ln(hf.layernorm_before), _ln(hf.layernorm_after)
        a = hf.attention.self
        scale = self.d ** -0.5
        qkv = nn.Linear(C, 3 * C)
        qkv.weight.data = torch.cat([a.query.weight * scale, a.key.weight, a.value.weight], 0).detach().clone()
        qkv.bias.data = torch.cat([a.query.bias * scale, a.key.bias, a.value.bias], 0).detach().clone()
        self.qkv = qkv
        self.proj = _lin(hf.attention.output.dense)
        self.fc1, self.fc2 = _lin(hf.intermediate.dense), _lin(hf.output.dense)
        idx, am, order, (Hp, Wp) = _swin_windows(H, W, 7, shift)
        self.nW = am.shape[0]
        rpb = a.relative_position_bias_table[a.relative_position_index.view(-1)].view(49, 49, -1).permute(2, 0, 1)
        bias = rpb.detach()[None] + (am[:, None] if shift else 0.0)          # [nW or 1, heads, 49, 49]
        self.register_buffer("bias", bias.contiguous().clone(), persistent=False)
        self.fused = os.environ.get("MB_GD_WATTN", "1") == "1"
        if self.fused:                                                       # dedupe the per-window masks into classes
            if shift:
                u, cls = torch.unique(am.reshape(self.nW, -1), dim=0, return_inverse=True)
                cb = rpb.detach()[None] + u.reshape(-1, 1, 49, 49)
            else:
                cls, cb = torch.zeros(self.nW, dtype=torch.int64), rpb.detach()[None]
            self.wattn = WAttn(cb, cls, heads, self.d)
        self.part = RowGather(idx)
        # inverse: token t <- window row position of t
        inv = torch.full((H * W,), -1, dtype=torch.int64)
        pos = torch.arange(idx.numel())
        valid = idx >= 0
        inv[idx[valid]] = pos[valid]
        assert (inv >= 0).all()
        self.unpart = RowGather(inv)

    def forward(self, x):
        C, h, d, nW = self.C, self.heads, self.d, self.nW
        xw = self.part(self.ln1(x))                                             # [nW*49, C]
        if self.fused:
            x = x + self.unpart(self.proj(self.wattn(self.qkv(xw))))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        qkv = self.qkv(xw).reshape(nW, 49, 3, h, d)
        q = qkv[:, :, 0].permute(0, 2, 1, 3).reshape(nW * h, 49, d)
        k = qkv[:, :, 1].permute(0, 2, 3, 1).reshape(nW * h, d, 49)
        v = qkv[:, :, 2].permute(0, 2, 1, 3).reshape(nW * h, 49, d)
        s = (torch.bmm(q, k).reshape(nW, h, 49, 49) + self.bias).reshape(nW * h, 49, 49)
        o = torch.bmm(F.softmax(s, dim=-1), v).reshape(nW, h, 49, d).permute(0, 2, 1, 3).reshape(nW * 49, C)
        x = x + self.unpart(self.proj(o))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


def _merge_index(H, W):
    """Swin patch merging (pad to even, x0 = (2i, 2j), x1 = (2i+1, 2j), x2 = (2i, 2j+1), x3 = (2i+1, 2j+1)) as a row
    gather of [H*W, C] tokens into [(H/2)(W/2)*4, C] rows (view as [(H/2)(W/2), 4C])."""
    H2, W2 = (H + 1) // 2, (W + 1) // 2
    out = []
    for i in range(H2):
        for j in range(W2):
            for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
                y, x = 2 * i + di, 2 * j + dj
                out.append(y * W + x if y < H and x < W else -1)
    return torch.tensor(out), (H2, W2)


class Swin(nn.Module):
    def __init__(self, bb):
        super().__init__()
        sw = bb.conv_encoder.model
        pc = sw.embeddings.patch_embeddings.projection
        self.patch = nn.Linear(48, 96)                     # on host-made 4 x 4 patches (c, kh, kw order)
        self.patch.weight.data = pc.weight.detach().reshape(96, 48).clone()
        self.patch.bias.data = pc.bias.detach().clone()
        self.emb_ln = _ln(sw.embeddings.norm)
        H, W = PAD_H // 4, PAD_W // 4
        self.H0, self.W0 = H, W
        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()
        self.outn = nn.ModuleList()
        self.dims = []
        heads = [3, 6, 12, 24]
        for s, st in enumerate(sw.encoder.layers):
            blocks = nn.ModuleList([SwinBlock(b, H, W, heads[s], 0 if i % 2 == 0 else 3) for i, b in enumerate(st.blocks)])
            self.stages.append(blocks)
            self.dims.append((H, W))
            if s >= 1:
                self.outn.append(_ln(sw.hidden_states_norms[f"stage{s + 1}"]))
            if st.downsample is not None:
                idx, (H, W) = _merge_index(H, W)
                m = nn.Module()
                m.gather = RowGather(idx)
                m.norm = _ln(st.downsample.norm)
                m.red = _lin(st.downsample.reduction)
                self.merges.append(m)

    def forward(self, patches):
        x = self.emb_ln(self.patch(patches.reshape(self.H0 * self.W0, 48)))
        feats = []
        for s in range(4):
            for b in self.stages[s]:
                x = b(x)
            if s >= 1:
                feats.append(self.outn[s - 1](x))
            if s < 3:
                m = self.merges[s]
                x = m.red(m.norm(m.gather(x).reshape(-1, 4 * 96 * 2 ** s)))
        return feats


# ------------------------------------------------------------------------------------------------ position embeddings
def sine_pos_2d(h, w, d_model=256, temperature=20.0):
    """GroundingDinoSinePositionEmbedding for an all-valid mask -> [h*w, d_model] (y half, then x half)."""
    npf = d_model // 2
    y = torch.arange(1, h + 1, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(1, w + 1, dtype=torch.float32)[None, :].expand(h, w)
    eps, scale = 1e-6, 2 * math.pi
    y = y / (h + eps) * scale
    x = x / (w + eps) * scale
    dim_t = torch.arange(npf, dtype=torch.float32)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / npf)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), -1).flatten(-2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), -1).flatten(-2)
    return torch.cat((py, px), -1).reshape(h * w, d_model)


def sine_freqs(npf=128, temperature=10000.0):
    """get_sine_pos_embed's per-feature multiplier and phase: feature j = sin(x * mul[j] + ph[j])"""
    dim_t = torch.arange(npf, dtype=torch.float32)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / npf)
    mul = 2 * math.pi / dim_t
    ph = torch.tensor([0.0 if j % 2 == 0 else math.pi / 2 for j in range(npf)])
    return mul, ph


def text_pos_embed(position_ids: torch.Tensor, d_model=256):
    """get_sine_pos_embed(position_ids[..., None], num_pos_feats=d_model, exchange_xy=False) -> [T, d_model] (host)"""
    scale = 2 * math.pi
    dim_t = torch.arange(d_model, dtype=torch.float32)
    dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / d_model)
    x = position_ids.float()[:, None] * scale / dim_t
    return torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), -1).flatten(-2)


# ------------------------------------------------------------------------------------------------ image graph
class FusionLayer(nn.Module):
    def __init__(self, hf, n_img, chunks):
        super().__init__()
        a = hf.attn
        self.lnv, self.lnt = _ln(hf.layer_norm_vision), _ln(hf.layer_norm_text)
        self.vq = _lin(a.vision_proj, a.scale)
        self.tk, self.vv, self.tv = _lin(a.text_proj), _lin(a.values_vision_proj), _lin(a.values_text_proj)
        self.ov, self.ot = _lin(a.out_vision_proj), _lin(a.out_text_proj)
        self.register_buffer("gv", hf.vision_param.detach().clone(), persistent=False)
        self.register_buffer("gt", hf.text_param.detach().clone(), persistent=False)
        self.heads, self.hd = a.num_heads, a.head_dim
        self.n, self.chunks = n_img, chunks
        # MB_GD_FUSE2=1 (default): the bi-attention re-associated around the 16 text tokens (exact up to rounding):
        #   S = v (Wq_h^T k_h^T) + bq_h k_h^T            (no 20906 x 1024 vision query projection)
        #   dv = P [n, h*16] @ Z,  Z_h = (vt_h Wov_h^T)    (no vision value -> out projection chain on 20906 rows)
        #   dt = (P^T_h v) G_h + c,  G_h = Wvv_h^T Wot_h^T (no 20906 x 1024 vision value projection)
        self.fuse2 = os.environ.get("MB_GD_FUSE2", "1") == "1"
        if self.fuse2:
            h, d = self.heads, self.hd
            Wq = self.vq.weight.detach().double().reshape(h, d, 256)              # scale folded
            self.register_buffer("wqT", Wq.permute(0, 2, 1).float().contiguous(), persistent=False)   # [h, 256, d]
            self.register_buffer("bq", self.vq.bias.detach().reshape(h, d, 1).clone(), persistent=False)
            Wov = self.ov.weight.detach().double().reshape(256, h, d).permute(1, 2, 0)   # [h, d, 256] = Wov_h^T
            self.register_buffer("wovT", Wov.float().contiguous(), persistent=False)
            Wvv = self.vv.weight.detach().double().reshape(h, d, 256)              # [h, d(out), 256 in]
            Wot = self.ot.weight.detach().double().reshape(256, h, d).permute(1, 2, 0)    # [h, d, 256] = Wot_h^T
            G = torch.bmm(Wvv.permute(0, 2, 1), Wot)                                # [h, 256, 256] = Wvv_h^T Wot_h^T
            self.register_buffer("G", G.reshape(h * 256, 256).float(), persistent=False)
            cg = torch.einsum("hd,hdo->o", self.vv.bias.detach().double().reshape(h, d), Wot) + self.ot.bias.detach().double()
            self.register_buffer("cg", cg.float().reshape(1, 256), persistent=False)

    def forward(self, v, t, tkey):
        if self.fuse2:
            return self.forward2(v, t, tkey)
        h, d, n = self.heads, self.hd, self.n
        v = self.lnv(v)
        t = self.lnt(t)
        q = self.vq(v).reshape(n, h, d).permute(1, 0, 2)                        # [h, n, d]
        kt = self.tk(t).reshape(T, h, d).permute(1, 2, 0)                     # [h, d, T]
        vt = self.tv(t).reshape(T, h, d).permute(1, 0, 2)                      # [h, T, d]
        vv = self.vv(v).reshape(n, h, d).permute(1, 0, 2)                      # [h, n, d]
        s = torch.bmm(q, kt)                                                   # [h, n, T]
        pv = F.softmax(s + tkey, dim=-1)
        dv = torch.bmm(pv, vt).permute(1, 0, 2).reshape(n, h * d)
        pt = F.softmax(s.transpose(1, 2), dim=-1)                              # [h, T, n]
        dt = None
        for k0, k1 in self.chunks:
            part = torch.bmm(pt[:, :, k0:k1], vv[:, k0:k1])
            dt = part if dt is None else dt + part
        dt = dt.permute(1, 0, 2).reshape(T, h * d)
        return v + self.gv * self.ov(dv), t + self.gt * self.ot(dt)

    def forward2(self, v, t, tkey):
        h, d, n = self.heads, self.hd, self.n
        v = self.lnv(v)
        t = self.lnt(t)
        kT = self.tk(t).reshape(T, h, d).permute(1, 2, 0)                       # [h, d, T]
        M = torch.bmm(self.wqT, kT).permute(1, 0, 2).reshape(256, h * T)       # [256, h T]
        c = torch.bmm(kT.permute(0, 2, 1), self.bq).reshape(1, h * T)          # bq_h . k_h[j]
        mask = tkey.reshape(1, 1, T).expand(1, h, T).reshape(1, h * T)
        s = torch.matmul(v, M) + (c + mask)                                     # [n, h T]
        pv = F.softmax(s.reshape(n * h, T), dim=-1).reshape(n, h * T)
        vt = self.tv(t).reshape(T, h, d).permute(1, 0, 2)                       # [h, T, d]
        Z = torch.bmm(vt, self.wovT).reshape(h * T, 256)                        # [h T, 256]
        dv = torch.matmul(pv, Z) + self.ov.bias
        st = (torch.matmul(v, M) + c).t()                                       # [h T, n] (no text mask: HF masks none here)
        pt = F.softmax(st, dim=-1).reshape(1, h * T, n)
        vb = v.reshape(1, n, 256)
        u = None
        for k0, k1 in self.chunks:
            part = torch.bmm(pt[:, :, k0:k1], vb[:, k0:k1])
            u = part if u is None else u + part
        u = u.reshape(h, T, 256).permute(1, 0, 2).reshape(T, h * 256)
        dt = torch.matmul(u, self.G) + self.cg
        return v + self.gv * dv, t + self.gt * dt


class TextEnhancer(nn.Module):
    def __init__(self, hf):
        super().__init__()
        a = hf.self_attn
        self.heads = a.num_attention_heads
        sc = a.attention_head_size ** -0.5
        self.q, self.k, self.v, self.o = _lin(a.query, sc), _lin(a.key), _lin(a.value), _lin(a.out_proj)
        self.ln1, self.ln2 = _ln(hf.layer_norm_before), _ln(hf.layer_norm_after)
        self.fc1, self.fc2 = _lin(hf.fc1), _lin(hf.fc2)

    def forward(self, t, tpos, tself):
        qk = t + tpos
        t = self.ln1(t + self.o(mha(self.q(qk), self.k(qk), self.v(t), self.heads, T, T, 256, tself)))
        return self.ln2(t + self.fc2(F.relu(self.fc1(t))))


class DeformAttn(nn.Module):
    """GroundingDinoMultiscaleDeformableAttention: projections + MSDA"""

    def __init__(self, hf, shapes, mode):
        super().__init__()
        self.off, self.aw = _lin(hf.sampling_offsets), _lin(hf.attention_weights)
        self.value, self.out = _lin(hf.value_proj), _lin(hf.output_proj)
        self.H, self.LP = hf.n_heads, hf.n_levels * hf.n_points
        self.smx = os.environ.get("MB_GD_MSDASMX", "1") == "1"
        self.core = MSDA(shapes, hf.n_heads, hf.n_points, mode, self.smx)
        self.core.nq = sum(h * w for h, w in shapes) if mode == 0 else 900

    def forward(self, q, mem, ref=None):
        nq = self.core.nq
        aw = self.aw(q)
        if not self.smx:
            aw = F.softmax(aw.reshape(nq, self.H, self.LP), dim=-1).reshape(nq, self.H * self.LP)
        if ref is None:
            o = self.core(self.value(mem), self.off(q), aw)
        else:
            o = self.core(self.value(mem), self.off(q), aw, ref)
        return self.out(o)


class EncLayer(nn.Module):
    def __init__(self, hf, shapes, n_img, chunks):
        super().__init__()
        self.fusion = FusionLayer(hf.fusion_layer, n_img, chunks)
        self.text = TextEnhancer(hf.text_enhancer_layer)
        d = hf.deformable_layer
        self.attn = DeformAttn(d.self_attn, shapes, 0)
        self.ln1, self.ln2 = _ln(d.self_attn_layer_norm), _ln(d.final_layer_norm)
        self.fc1, self.fc2 = _lin(d.fc1), _lin(d.fc2)

    def forward(self, v, t, pos, tpos, tself, tkey):
        v, t = self.fusion(v, t, tkey)
        t = self.text(t, tpos, tself)
        v = self.ln1(v + self.attn(v + pos, v))
        v = self.ln2(v + self.fc2(F.relu(self.fc1(v))))
        return v, t


class DecLayer(nn.Module):
    def __init__(self, hf, shapes):
        super().__init__()
        sa, ca = hf.self_attn, hf.encoder_attn_text
        self.heads = sa.num_attention_heads
        sc = sa.attention_head_size ** -0.5
        # self-attention kept out of the HTP attention fusion (every HMX attention path -- fused bmm chain, sdpa default,
        # sdpa explicit-stride -- returns NaN on decoder layers 3-5 here: 900 queries, 8 heads, D 32): the scores pass
        # through max(s, -60000) (a no-op on these values), so bmm / softmax / bmm run as separate kinds
        self.sq, self.sk, self.sv, self.so = _lin(sa.query, sc), _lin(sa.key), _lin(sa.value), _lin(sa.out_proj)
        self.register_buffer("sfloor", torch.full((1, 1, 900), -60000.0), persistent=False)   # row broadcast (HVX ewise2)
        self.cq, self.ck, self.cv, self.co = _lin(ca.query, sc), _lin(ca.key), _lin(ca.value), _lin(ca.out_proj)
        self.ln1, self.ln2 = _ln(hf.self_attn_layer_norm), _ln(hf.encoder_attn_text_layer_norm)
        self.ln3, self.ln4 = _ln(hf.encoder_attn_layer_norm), _ln(hf.final_layer_norm)
        self.attn = DeformAttn(hf.encoder_attn, shapes, 1)
        self.fc1, self.fc2 = _lin(hf.fc1), _lin(hf.fc2)

    def forward(self, h, qpos, ref, mem, t, tkey):
        qk = h + qpos
        nh = self.heads
        qh = self.sq(qk).reshape(900, nh, 32).permute(1, 0, 2)
        kh = self.sk(qk).reshape(900, nh, 32).permute(1, 2, 0)
        vh = self.sv(h).reshape(900, nh, 32).permute(1, 0, 2)
        sc = torch.maximum(torch.bmm(qh, kh), self.sfloor)
        a = torch.bmm(F.softmax(sc, dim=-1), vh).permute(1, 0, 2).reshape(900, 256)
        h = self.ln1(h + self.so(a))
        h = self.ln2(h + self.co(mha(self.cq(h + qpos), self.ck(t), self.cv(t), self.heads, 900, T, 256, tkey)))
        h = self.ln3(h + self.attn(h + qpos, mem, ref))
        return self.ln4(h + self.fc2(F.relu(self.fc1(h))))


def _logit(p, eps=1e-5):
    p = p.clamp(eps, 1 - eps)
    return torch.log(p / (1 - p))


class GNTok(nn.Module):
    """GroupNorm(32, C) in token layout [n, C]. MB_GD_GNMM=1 (default): the per-channel means over the n tokens as
    matmuls with a constant 1/n row in K chunks <= 4096 (the NPU's fp16 GEMM kinds; fp32 sums inside), the rest as
    row-broadcast elementwise ops; 0: torch reductions (CPU reduce kind)."""

    def __init__(self, gn, n):
        super().__init__()
        self.G, self.eps, self.C, self.n = gn.num_groups, gn.eps, gn.num_channels, n
        self.register_buffer("w", gn.weight.detach().clone(), persistent=False)
        self.register_buffer("b", gn.bias.detach().clone(), persistent=False)
        self.mm = os.environ.get("MB_GD_GNMM", "1") == "1"
        self.chunks = [(k, min(n, k + 4096)) for k in range(0, n, 4096)]
        self.register_buffer("ones", torch.full((1, 4096), 1.0 / n), persistent=False)
        gi = torch.arange(self.C) // (self.C // self.G)
        self.register_buffer("gavg", (gi[:, None] == torch.arange(self.G)[None]).float() / (self.C // self.G), persistent=False)
        self.register_buffer("gexp", (torch.arange(self.G)[:, None] == gi[None]).float(), persistent=False)
        self.register_buffer("epsv", torch.full((1, self.G), float(self.eps)), persistent=False)

    def cmean(self, x):
        if not self.mm:
            return x.mean(0)
        m = None
        for k0, k1 in self.chunks:
            p = torch.matmul(self.ones[:, : k1 - k0], x[k0:k1])
            m = p if m is None else m + p
        return m.reshape(self.C)

    def forward(self, x):
        C = self.C
        g = C // self.G
        if self.mm:                         # group mean and its broadcast back as [1, C] x [C, G] x [G, C] matmuls
            mc = torch.matmul(torch.matmul(self.cmean(x).reshape(1, C), self.gavg), self.gexp).reshape(C)
            d = x - mc
            var = torch.matmul(self.cmean(d * d).reshape(1, C), self.gavg)            # [1, G]
            a = torch.matmul(torch.rsqrt(var + self.epsv), self.gexp).reshape(C) * self.w
            return d * a + self.b
        m = self.cmean(x).reshape(self.G, g).mean(1)                           # [G]
        mc = m[:, None].expand(self.G, g).reshape(C)
        d = x - mc
        var = self.cmean(d * d).reshape(self.G, g).mean(1)
        a = torch.rsqrt(var + self.eps)[:, None].expand(self.G, g).reshape(C) * self.w
        return d * a + self.b


class Image(nn.Module):
    def __init__(self, hf):
        super().__init__()
        m = hf.model
        self.swin = Swin(m.backbone)
        dims = self.swin.dims
        shapes = [dims[1], dims[2], dims[3]]
        shapes.append(((dims[3][0] + 1) // 2, (dims[3][1] + 1) // 2))
        self.shapes = shapes
        self.n = n = sum(h * w for h, w in shapes)
        # input projections: 1x1 conv as linear, the level-3 3x3 s2 conv as im2col row gather + linear
        self.proj = nn.ModuleList()
        self.gns = nn.ModuleList()
        for l in range(3):
            c = m.input_proj_vision[l][0]
            lin = nn.Linear(c.in_channels, 256)
            lin.weight.data = c.weight.detach()[:, :, 0, 0].clone()
            lin.bias.data = c.bias.detach().clone()
            self.proj.append(lin)
            self.gns.append(GNTok(m.input_proj_vision[l][1], shapes[l][0] * shapes[l][1]))
        c3 = m.input_proj_vision[3][0]
        h4, w4 = dims[3]
        h5, w5 = shapes[3]
        idx = []
        for i in range(h5):
            for j in range(w5):
                for kh in range(3):
                    for kw in range(3):
                        y, x = 2 * i - 1 + kh, 2 * j - 1 + kw
                        idx.append(y * w4 + x if 0 <= y < h4 and 0 <= x < w4 else -1)
        self.im2col3 = RowGather(torch.tensor(idx))
        lin3 = nn.Linear(9 * c3.in_channels, 256)
        lin3.weight.data = c3.weight.detach().permute(0, 2, 3, 1).reshape(256, -1).clone()
        lin3.bias.data = c3.bias.detach().clone()
        self.proj.append(lin3)
        self.gns.append(GNTok(m.input_proj_vision[3][1], shapes[3][0] * shapes[3][1]))
        pos = torch.cat([sine_pos_2d(h, w) + m.level_embed[l].detach() for l, (h, w) in enumerate(shapes)], 0)
        self.register_buffer("pos", pos, persistent=False)
        # text-to-image P V split in K chunks <= 4096
        chunks, k0 = [], 0
        while k0 < n:
            chunks.append((k0, min(n, k0 + 4096)))
            k0 += 4096
        self.enc = nn.ModuleList([EncLayer(l, shapes, n, chunks) for l in m.encoder.layers])
        # two-stage
        self.enc_out, self.enc_ln = _lin(m.enc_output), _ln(m.enc_output_norm)
        self.enc_bbox = _mlp(m.encoder_output_bbox_embed)
        props, valid = [], []
        for l, (h, w) in enumerate(shapes):
            gy, gx = torch.meshgrid(torch.linspace(0, h - 1, h), torch.linspace(0, w - 1, w), indexing="ij")
            g = torch.stack([(gx + 0.5) / w, (gy + 0.5) / h], -1).reshape(-1, 2)
            wh = torch.ones_like(g) * 0.05 * (2.0 ** l)
            props.append(torch.cat([g, wh], -1))
        props = torch.cat(props, 0)
        ok = ((props > 0.01) & (props < 0.99)).all(-1, keepdim=True)
        lp = torch.log(props / (1 - props))
        lp = torch.where(ok, lp, torch.tensor(30.0))
        self.register_buffer("props", lp, persistent=False)
        self.register_buffer("pvalid", ok.float(), persistent=False)
        self.vmask = RowGather(torch.where(ok[:, 0], torch.arange(ok.shape[0]), torch.tensor(-1)))   # UDMA, not a CPU broadcast
        self.register_buffer("query", m.query_position_embeddings.weight.detach().clone(), persistent=False)
        self.dec = nn.ModuleList([DecLayer(l, shapes) for l in m.decoder.layers])
        self.dec_ln = _ln(m.decoder.layer_norm)
        self.ref_head = _mlp(m.decoder.reference_points_head)
        self.bbox = _mlp(hf.bbox_embed[0])
        mul, ph = sine_freqs(128)
        fr = torch.zeros(4, 512)
        for c in range(4):
            fr[c, 128 * c:128 * (c + 1)] = mul
        self.register_buffer("sfreq", fr, persistent=False)
        self.register_buffer("sph512", ph.repeat(4).reshape(1, 512), persistent=False)
        w0 = self.ref_head[0].weight.data                  # features (x, y, w, h) instead of HF's (y, x, w, h)
        self.ref_head[0].weight.data = torch.cat([w0[:, 128:256], w0[:, 0:128], w0[:, 256:]], 1).clone()
        self.nq = m.config.num_queries
        lim = math.log((1 - 1e-5) / 1e-5)
        self.register_buffer("lpos", torch.full((1, 4), lim), persistent=False)
        self.register_buffer("lneg", torch.full((1, 4), -lim), persistent=False)

    def qpos(self, ref):
        """reference_points_head(get_sine_pos_embed(ref [nq, 4], 128)): ref [nq, 4] @ block-diagonal frequencies [4, 512]
        + phase, sin; HF's (y, x, w, h) feature order is folded into the first head layer's columns"""
        e = torch.sin(torch.matmul(ref, self.sfreq) + self.sph512)
        return _run_mlp(self.ref_head, e)

    def forward(self, pix, tfeat, tpos, tself, tkey):
        f = self.swin(pix)
        lv = []
        for l in range(3):
            lv.append(self.gns[l](self.proj[l](f[l])))
        x3 = self.im2col3(f[2]).reshape(-1, 9 * 768)
        lv.append(self.gns[3](self.proj[3](x3)))
        v = torch.cat(lv, 0)                                                    # [n, 256]
        t = tfeat.reshape(T, 256)
        tp, ts, tk = tpos.reshape(T, 256), tself.reshape(T, T), tkey.reshape(1, T)
        for layer in self.enc:
            v, t = layer(v, t, self.pos, tp, ts, tk)
        oq = self.enc_ln(self.enc_out(self.vmask(v)))                          # invalid proposals: zero rows
        tt = t.permute(1, 0).reshape(256, T)
        cls = torch.matmul(oq, tt) + tk                                         # [n, T]
        best = cls.max(-1)[0]
        _, idx = torch.topk(best, self.nq)
        coord = _run_mlp(self.enc_bbox, oq) + self.props                        # [n, 4]
        u = torch.index_select(coord, 0, idx)
        h = self.query
        for i, layer in enumerate(self.dec):
            # logit(clamp(sigmoid(u), 1e-5, 1 - 1e-5)) = clamp(u, -L, L), L = logit(1 - 1e-5): kept as the
            # pre-sigmoid value instead of log / divide / clamp kinds (equal up to fp32 rounding)
            uc = torch.minimum(torch.maximum(u, self.lneg), self.lpos)
            ref = torch.sigmoid(u)
            h = layer(h, self.qpos(ref), ref, v, t, tk)
            if i < len(self.dec) - 1:
                u = _run_mlp(self.bbox, h) + uc
        hn = self.dec_ln(h)
        logits = torch.matmul(hn, tt)
        boxes = torch.sigmoid(_run_mlp(self.bbox, hn) + uc)
        return torch.cat([logits, boxes], 1).reshape(1, self.nq, T + 4)


# ------------------------------------------------------------------------------------------------ text graph
class BertLayer(nn.Module):
    def __init__(self, hf):
        super().__init__()
        a = hf.attention.self
        self.heads = a.num_attention_heads
        sc = a.attention_head_size ** -0.5
        self.q, self.k, self.v = _lin(a.query, sc), _lin(a.key), _lin(a.value)
        self.o, self.ln1 = _lin(hf.attention.output.dense), _ln(hf.attention.output.LayerNorm)
        self.fc1, self.fc2, self.ln2 = _lin(hf.intermediate.dense), _lin(hf.output.dense), _ln(hf.output.LayerNorm)

    def forward(self, x, mask):
        x = self.ln1(x + self.o(mha(self.q(x), self.k(x), self.v(x), self.heads, T, T, 768, mask)))
        return self.ln2(x + self.fc2(F.gelu(self.fc1(x))))


class Text(nn.Module):
    def __init__(self, hf):
        super().__init__()
        b = hf.model.text_backbone
        self.ln = _ln(b.embeddings.LayerNorm)
        self.layers = nn.ModuleList([BertLayer(l) for l in b.encoder.layer])
        self.proj = _lin(hf.model.text_projection)

    def forward(self, emb, mask):
        x = self.ln(emb.reshape(T, 768))
        m = mask.reshape(T, T)
        for l in self.layers:
            x = l(x, m)
        return self.proj(x).reshape(1, T, 256)


# ------------------------------------------------------------------------------------------------ host side
def hf_model():
    if "hf" not in _M:
        os.environ.setdefault("HF_HOME", HF_HOME)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        cd = os.path.join(HF_HOME, "hub")
        _M["proc"] = AutoProcessor.from_pretrained(RID, cache_dir=cd)
        _M["hf"] = AutoModelForZeroShotObjectDetection.from_pretrained(RID, cache_dir=cd).eval()
    return _M["hf"], _M["proc"]


def text_inputs(input_ids, token_type_ids, attention_mask):
    """host: BERT embeddings sum, masks and text position embedding from the tokenizer output (padded to T)"""
    from transformers.models.grounding_dino.modeling_grounding_dino import \
        generate_masks_with_special_tokens_and_transfer_map
    hf, _ = hf_model()
    selfm, pid = generate_masks_with_special_tokens_and_transfer_map(input_ids)
    e = hf.model.text_backbone.embeddings
    emb = e.word_embeddings(input_ids) + e.position_embeddings(pid) + e.token_type_embeddings(token_type_ids)
    tself = torch.where(selfm, 0.0, NEG).float()                              # [1, T, T]
    tkey = torch.where(attention_mask.bool(), 0.0, NEG).float()               # [1, T]
    tpos = text_pos_embed(pid[0]).reshape(1, T, 256)
    return emb.detach(), tself, tkey, tpos


def check_frames(n=None, extra=None):
    """the check frames of gdino_check2.py: (rgb 360 x 640, phrase); extra (MB_GD_EXTRA, default 0): that many more
    frames, the first row of each new phrase in frames_v512h1.jsonl, h2, ... (other phrases than the 4 check frames')"""
    import cv2
    fs = sorted(glob.glob("/scratch2/dima/lang_event/data/frames_v512h*.jsonl"))
    rows = [json.loads(l) for l in open(fs[0])][:12:3]
    extra = int(os.environ.get("MB_GD_EXTRA", 0)) if extra is None else extra
    seen = {r["target_desc"] for r in rows}
    for f in fs[1:]:
        for r in (json.loads(l) for l in open(f)):
            if len(rows) >= 4 + extra:
                break
            if r["target_desc"] not in seen:
                seen.add(r["target_desc"])
                rows.append(r)
    out = []
    for r in rows[:n]:
        im = cv2.imread(r["jpg"])[..., ::-1]
        out.append((np.ascontiguousarray(cv2.resize(im, (640, 360))), r["target_desc"] + "."))
    return out


def prepare(img, phrase):
    """processor -> (hf inputs dict, text-graph inputs, image-graph pixel input)"""
    from PIL import Image as PI
    hf, proc = hf_model()
    x = proc(images=PI.fromarray(img), text=phrase, return_tensors="pt")
    n = x["input_ids"].shape[1]
    for k in ("input_ids", "token_type_ids", "attention_mask"):
        x[k] = torch.cat([x[k], torch.zeros((1, T - n), dtype=x[k].dtype)], 1)
    pv = x["pixel_values"]
    assert tuple(pv.shape[-2:]) == (IMG_H, IMG_W), pv.shape
    pix = F.pad(pv, (0, PAD_W - IMG_W, 0, PAD_H - IMG_H))
    pix = pix.reshape(3, PAD_H // 4, 4, PAD_W // 4, 4).permute(1, 3, 0, 2, 4).reshape(1, (PAD_H // 4) * (PAD_W // 4), 48)
    emb, tself, tkey, tpos = text_inputs(x["input_ids"], x["token_type_ids"], x["attention_mask"])
    return x, n, (emb, tself), (pix, tpos, tself, tkey)


def _part():
    return os.environ.get("MB_GD_PART", "image")


def get_model():
    key = "m_" + _part()
    if key not in _M:
        hf, _ = hf_model()
        with torch.no_grad():
            _M[key] = (Text(hf) if _part() == "text" else Image(hf)).eval()
    return _M[key]


def get_sample_input():
    img, phrase = check_frames()[int(os.environ.get("MB_GD_FRAME", 0))]
    _, _, ti, ii = prepare(img, phrase)
    if _part() == "text":
        return list(ti)
    with torch.no_grad():
        tf = _M.get("m_text") or Text(hf_model()[0]).eval()
        _M["m_text"] = tf
        tfeat = tf(*ti)
    pix, tpos, tself, tkey = ii
    return [pix, tfeat, tpos, tself, tkey]


def get_calibration_samples(n):
    return [get_sample_input()]


def postprocess(out, n):
    """[1, 900, T + 4] -> top-5 (scores, boxes) as gdino_check2.py: sigmoid, max over the n real tokens"""
    o = out.reshape(-1, T + 4).float()
    sc = o[:, :n].sigmoid().max(-1).values
    i = torch.argsort(-sc)[:5]
    return sc[i], o[i, T:], sc, o[:, T:]


def check(nframes=None, out_json=None):
    """this re-statement (fp32) vs HF fp32 on the check frames"""
    hf, _ = hf_model()
    os.environ["MB_GD_PART"] = "text"
    tm = get_model()
    os.environ["MB_GD_PART"] = "image"
    im = get_model()
    res = []
    for img, phrase in check_frames(nframes):
        x, n, ti, ii = prepare(img, phrase)
        with torch.no_grad():
            o = hf(**{k: x[k] for k in ("pixel_values", "pixel_mask", "input_ids", "token_type_ids", "attention_mask")})
            tf = tm(*ti)
            pix, tpos, tself, tkey = ii
            y = im(pix, tf, tpos, tself, tkey)
        sh = o.logits[0, :, :n].sigmoid().max(-1).values
        bh = o.pred_boxes[0]
        s5, b5, _, _ = postprocess(y, n)
        ih = torch.argsort(-sh)[:5]
        res.append(dict(phrase=phrase, n=n, top5_hf=sh[ih].tolist(), top5_ours=s5.tolist(),
                        **match(sh[ih], bh[ih], s5, b5),
                        logits_max_abs=float((o.logits[0, :, :n] - y[0, :, :n]).abs().max()),
                        boxes_all_max_abs=float((bh - y[0, :, T:]).abs().max())))
        print(res[-1], flush=True)
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)
    return res


def match(s_ref, b_ref, s, b):
    """per reference top-5 detection: the closest of our top-5 boxes (L-inf), its score difference"""
    errs, sd = [], []
    for i in range(len(s_ref)):
        e = (b - b_ref[i]).abs().max(-1).values
        j = int(e.argmin())
        errs.append(float(e[j]))
        sd.append(abs(float(s[j] - s_ref[i])))
    return dict(top5_box_err=errs, top5_score_diff=sd, top1_box_err=float((b[0] - b_ref[0]).abs().max()),
                top1_score_diff=abs(float(s[0] - s_ref[0])))


if __name__ == "__main__":
    import sys
    check(int(sys.argv[1]) if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)


def get_int8_mixed_policy():
    """W8A8 (per-row dynamic int8 activations, SmoothQuant alpha, per-channel int8 weights) for the linears; kept in
    the float (fp16) kinds: the sampling-offset / attention-weight projections of the deformable attention (sub-pixel
    positions), the box heads and the query-position head (MB_GD_KEEP adds fnmatch patterns, comma separated)."""
    keep = ["*_off", "*_aw", "*bbox*", "*ref_head*"]
    keep += [p for p in os.environ.get("MB_GD_KEEP", "").split(",") if p]
    return {"base": "linear", "alpha": float(os.environ.get("MB_GD_ALPHA", 0.5)), "keep_fp32": keep}
