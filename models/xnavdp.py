"""X-NavDP (InternRobotics/NavDP baselines/x-navdp, checkpoint x-navdp_posttrain.ckpt, Go2 embodiment) split into the
graphs a deployment runs, each re-stated with plain ops (linear / layer_norm / bmm + softmax chains / sdpa / gelu /
relu / conv) so it lowers to ModelBlaster's generic fp32 ops. XNAV_PART selects the graph:

  rgb        image [1, 3, 224, 224] (normalised on the host) -> tokens [1, 256, 384]       DINOv2 ViT-S/14 (rgb_model)
  dep        depth [1, 1, 224, 224] (metres, 0 outside 0.1-5 m) -> tokens [1, 256, 384]   ViT-S/14 (depth_model; the
             release feeds the depth replicated to 3 channels: the patch conv's 3 input channels are summed)
  fuse       tokens [1, 2304, 384] (8 RGB token sets, oldest first, then the depth tokens), goal [1, 3]
             -> cond [1, 131, 384]: the denoiser memory without its time token (goal x 3 + 128 fused tokens, with
             cond_pos_embed rows 1..131 added). Former layer 1's self-attention block acts on the constant query
             and is folded into a constant.
  step_base  x [S, 24, 3], temb [1, 384] (sinusoid of the timestep, host), cond [1, 131, 384] -> eps [S, 24, 3]
             (decoder, used for t >= 6)
  step_ft    same signature, the embodiment decoder (decoder_ft, t < 6) with the Go2 embedding folded
             (memory token, target delta, output FiLM folded into layernorm_ft)
  critic     path [S, 24, 3] (smoothed cumulative path), cond [1, 131, 384] -> q [1, S] (mean of the two Q heads)

The memory is shared by the S samples: cross-attention runs all S x 24 query rows against one key / value set (the
release repeats the memory S times), so the memory K / V cost is paid once per step. The DDPM update, the B-spline
smoothing and the ranking stay on the host. XNAV_S (default 8) sets S. check() compares every graph with the
released module (code/xnav_ref.py).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = os.environ.get("XNAV_CKPT", "/scratch2/dima/planner_port/dl/xnavdp/x-navdp_posttrain.ckpt")
PART = os.environ.get("XNAV_PART", "step_ft")
S_DEF = int(os.environ.get("XNAV_S", 8))
EMB = int(os.environ.get("XNAV_EMB", 2))            # 0 dingo, 1 unitree_g1, 2 unitree_go2
E, H, T, NM = 384, 8, 24, 131
_SD = {}


def sd():
    if "sd" not in _SD:
        _SD["sd"] = torch.load(CKPT, map_location="cpu")
    return _SD["sd"]


def _lin(prefix, s):
    m = nn.Linear(s[prefix + ".weight"].shape[1], s[prefix + ".weight"].shape[0])
    m.weight.data.copy_(s[prefix + ".weight"])
    m.bias.data.copy_(s[prefix + ".bias"])
    return m


def _ln(prefix, s, eps=1e-5):
    m = nn.LayerNorm(s[prefix + ".weight"].shape[0], eps=eps)
    m.weight.data.copy_(s[prefix + ".weight"])
    m.bias.data.copy_(s[prefix + ".bias"])
    return m


def _split_in_proj(prefix, s):
    W, B = s[prefix + ".in_proj_weight"], s[prefix + ".in_proj_bias"]
    out = []
    for j in range(3):
        m = nn.Linear(E, E)
        m.weight.data.copy_(W[j * E:(j + 1) * E])
        m.bias.data.copy_(B[j * E:(j + 1) * E])
        out.append(m)
    return out + [_lin(prefix + ".out_proj", s)]


# ------------------------------------------------------------------------------------------ ViT-S/14 (DINOv2)
class Block(nn.Module):
    def __init__(self, p, s):
        super().__init__()
        self.n1, self.n2 = _ln(p + ".norm1", s, 1e-6), _ln(p + ".norm2", s, 1e-6)
        self.qkv = _lin(p + ".attn.qkv", s)
        self.proj, self.fc2 = _lin(p + ".attn.proj", s), _lin(p + ".mlp.fc2", s)
        self.fc1 = _lin(p + ".mlp.fc1", s)
        g1, g2 = s[p + ".ls1.gamma"], s[p + ".ls2.gamma"]          # LayerScale folded into the output linears
        self.proj.weight.data.mul_(g1[:, None]); self.proj.bias.data.mul_(g1)
        self.fc2.weight.data.mul_(g2[:, None]); self.fc2.bias.data.mul_(g2)

    def forward(self, x):                                           # x [1, N, 384]
        N = x.shape[1]
        q, k, v = self.qkv(self.n1(x)).reshape(1, N, 3, 6, 64).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(1, N, E)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


def pos224(pe):
    """DinoVisionTransformer.interpolate_pos_encoding(x, 224, 224) of the release (bicubic, offset 0.1)."""
    pe = pe.float()
    cls, patch = pe[:, :1], pe[:, 1:]
    n = int(math.sqrt(patch.shape[1]))
    w0 = 16 + 0.1
    p = F.interpolate(patch.reshape(1, n, n, E).permute(0, 3, 1, 2), scale_factor=(w0 / n, w0 / n), mode="bicubic",
                      antialias=False)
    return torch.cat((cls, p.permute(0, 2, 3, 1).reshape(1, -1, E)), dim=1)


class ViT(nn.Module):
    def __init__(self, p, s, depth_in=False):
        super().__init__()
        w = s[p + ".patch_embed.proj.weight"]
        if depth_in:
            w = w.sum(dim=1, keepdim=True)
        self.patch = nn.Conv2d(w.shape[1], E, 14, 14)
        self.patch.weight.data.copy_(w)
        self.patch.bias.data.copy_(s[p + ".patch_embed.proj.bias"])
        pos = pos224(s[p + ".pos_embed"])
        self.register_buffer("cls_pos", (s[p + ".cls_token"][0] + pos[0, :1]).clone())   # [1, 384]
        self.register_buffer("pos", pos[0, 1:].clone())                                   # [256, 384]
        self.blocks = nn.ModuleList(Block(f"{p}.blocks.{i}", s) for i in range(12))
        self.norm = _ln(p + ".norm", s, 1e-6)

    def forward(self, img):
        t = self.patch(img).flatten(2).transpose(1, 2) + self.pos          # [1, 256, 384]
        x = torch.cat([self.cls_pos[None], t], dim=1)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)[:, 1:]


# ------------------------------------------------------------------------------------------ attention helpers
def _mha(q, k, v, mask=None):
    """q [M, E] (rows of one or more samples sharing k / v), k / v [T, E] -> [M, E]."""
    M, Tk = q.shape[0], k.shape[0]
    d = E // H
    qh = q.reshape(M, H, d).permute(1, 0, 2)
    kh = k.reshape(Tk, H, d).permute(1, 2, 0)
    vh = v.reshape(Tk, H, d).permute(1, 0, 2)
    s = torch.bmm(qh, kh) * (d ** -0.5)
    if mask is not None:
        s = s + mask
    return torch.bmm(F.softmax(s, dim=-1), vh).permute(1, 0, 2).reshape(M, E)


def _mha_self(q, k, v, S, mask=None):
    """per-sample self-attention: q / k / v [S * 24, E] -> [S * 24, E]; batch = S x heads."""
    d = E // H
    qh = q.reshape(S, T, H, d).permute(0, 2, 1, 3).reshape(S * H, T, d)
    kh = k.reshape(S, T, H, d).permute(0, 2, 3, 1).reshape(S * H, d, T)
    vh = v.reshape(S, T, H, d).permute(0, 2, 1, 3).reshape(S * H, T, d)
    s = torch.bmm(qh, kh) * (d ** -0.5)
    if mask is not None:
        s = s + mask
    o = torch.bmm(F.softmax(s, dim=-1), vh)
    return o.reshape(S, H, T, d).permute(0, 2, 1, 3).reshape(S * T, E)


SA_BD = os.environ.get("XNAV_SA", "") == "bd"      # opt-in: per-sample self-attention as ONE block-diagonal masked attention


def _mha_bd(q, k, v, mask):
    """self-attention of all S x 24 rows at once with a block-diagonal mask (off-sample -inf, causal inside for the
    denoiser): q / k / v [S * 24, E] -> [S * 24, E]; batch = heads (8) instead of S x heads. Same result in exact
    arithmetic (masked scores contribute exp(-inf) = 0); bigger, HMX-friendly matmuls."""
    M = q.shape[0]; d = E // H
    qh = q.reshape(M, H, d).permute(1, 0, 2)
    kh = k.reshape(M, H, d).permute(1, 2, 0)
    vh = v.reshape(M, H, d).permute(1, 0, 2)
    s = torch.bmm(qh, kh) * (d ** -0.5) + mask
    return torch.bmm(F.softmax(s, dim=-1), vh).permute(1, 0, 2).reshape(M, E)


def _bd_mask(S, causal):
    blk = torch.full((T, T), float("-inf")).triu(1) if causal else torch.zeros(T, T)
    m = torch.full((S * T, S * T), float("-inf"))
    for i in range(S):
        m[i * T:(i + 1) * T, i * T:(i + 1) * T] = blk
    return m


class DecLayer(nn.Module):
    """nn.TransformerDecoderLayer(384, 8, 1536, gelu, norm_first=True) of the release."""

    def __init__(self, p, s):
        super().__init__()
        self.sa_q, self.sa_k, self.sa_v, self.sa_o = _split_in_proj(p + ".self_attn", s)
        self.ca_q, self.ca_k, self.ca_v, self.ca_o = _split_in_proj(p + ".multihead_attn", s)
        self.l1, self.l2 = _lin(p + ".linear1", s), _lin(p + ".linear2", s)
        self.n1, self.n2, self.n3 = _ln(p + ".norm1", s), _ln(p + ".norm2", s), _ln(p + ".norm3", s)

    def forward(self, x, mem, S, tmask):
        h = self.n1(x)
        if SA_BD:
            x = x + self.sa_o(_mha_bd(self.sa_q(h), self.sa_k(h), self.sa_v(h), tmask))
        else:
            x = x + self.sa_o(_mha_self(self.sa_q(h), self.sa_k(h), self.sa_v(h), S, tmask))
        h = self.n2(x)
        x = x + self.ca_o(_mha(self.ca_q(h), self.ca_k(mem), self.ca_v(mem)))
        h = self.n3(x)
        return x + self.l2(F.gelu(self.l1(h)))


def _emb_consts(s):
    """Go2 embedding e, target delta embody_tgt_delta(e) and the output FiLM (1 + dgamma, dbeta)."""
    e = s["embodiment_embedding.weight"][EMB]
    d = F.linear(F.gelu(F.linear(e, s["embody_tgt_delta.0.weight"], s["embody_tgt_delta.0.bias"])),
                 s["embody_tgt_delta.2.weight"], s["embody_tgt_delta.2.bias"])
    f = F.linear(e, s["embody_out_film.weight"], s["embody_out_film.bias"])
    return e, d, 1.0 + f[:E], f[E:]


def _film_ln(ln, g, b):
    ln.weight.data.copy_(ln.weight.data * g)
    ln.bias.data.copy_(ln.bias.data * g + b)
    return ln


class Step(nn.Module):
    def __init__(self, ft: bool, S: int):
        super().__init__()
        s = sd()
        self.S, self.ft = S, ft
        dec = "decoder_ft" if ft else "decoder"
        self.inp = _lin("input_embed_ft" if ft else "input_embed", s)
        self.layers = nn.ModuleList(DecLayer(f"{dec}.layers.{i}", s) for i in range(16))
        self.ln = _ln("layernorm_ft" if ft else "layernorm", s)
        self.head = _lin("action_head_ft" if ft else "action_head", s)
        pos = s["out_pos_embed.position_embedding.weight"][:T].clone()
        if ft:
            e, d, g, b = _emb_consts(s)
            pos = pos + d
            _film_ln(self.ln, g, b)
            self.register_buffer("etok", e[None].clone())
        self.register_buffer("pos", pos)                                              # [24, 384]
        self.register_buffer("pos0", s["cond_pos_embed.position_embedding.weight"][:1].clone())
        self.register_buffer("tmask", _bd_mask(S, True) if SA_BD else torch.full((T, T), float("-inf")).triu(1))  # causal (release tgt_mask)

    def forward(self, x, temb, cond):
        S = self.S
        parts = [temb + self.pos0, cond[0]] + ([self.etok] if self.ft else [])
        mem = torch.cat(parts, dim=0)                                                 # [132 | 133, 384]
        h = (self.inp(x) + self.pos).reshape(S * T, E)
        for L in self.layers:
            h = L(h, mem, S, self.tmask)
        return self.head(self.ln(h)).reshape(S, T, 3)


class Critic(nn.Module):
    def __init__(self, S: int):
        super().__init__()
        s = sd()
        self.S = S
        self.inp = _lin("input_embed_q", s)
        self.layers = nn.ModuleList(DecLayer(f"decoder_q.layers.{i}", s) for i in range(16))
        e, d, g, b = _emb_consts(s)
        self.ln = _film_ln(_ln("layernorm_q", s), g, b)
        self.register_buffer("pos", s["out_pos_embed.position_embedding.weight"][:T].clone() + d)
        self.register_buffer("etok", e[None].clone())
        self.bdm = _bd_mask(S, False) if SA_BD else None
        if SA_BD:
            self.register_buffer("bdmask", self.bdm)
        self.p0, self.p2 = _lin("q_pool_mlp.0", s), _lin("q_pool_mlp.2", s)
        self.q = nn.Linear(E, 1)
        self.q.weight.data.copy_((s["q1_heads.weight"] + s["q2_heads.weight"]) / 2)
        self.q.bias.data.copy_((s["q1_heads.bias"] + s["q2_heads.bias"]) / 2)

    def forward(self, path, cond):
        S = self.S
        mem = torch.cat([cond[0], self.etok], dim=0)                                  # token 0 (masked) dropped
        h = (self.inp(path) + self.pos).reshape(S * T, E)
        for L in self.layers:
            h = L(h, mem, S, self.bdmask if SA_BD else None)
        h = self.ln(h).reshape(S, T * E)
        return self.q(self.p2(F.gelu(self.p0(h)))).reshape(1, S)


class Fuse(nn.Module):
    """former_net (2 x nn.TransformerDecoderLayer(384, 8), post-norm, relu, 2048) + project_layer + the goal rows."""

    def __init__(self):
        super().__init__()
        s = sd()
        p = "rgbd_encoder.former_net.layers"
        self.ly = []
        for i in range(2):
            q, k, v, o = _split_in_proj(f"{p}.{i}.multihead_attn", s)
            mods = dict(ca_q=q, ca_k=k, ca_v=v, ca_o=o, l1=_lin(f"{p}.{i}.linear1", s), l2=_lin(f"{p}.{i}.linear2", s),
                        n2=_ln(f"{p}.{i}.norm2", s), n3=_ln(f"{p}.{i}.norm3", s))
            for n, m in mods.items():
                self.add_module(f"L{i}_{n}", m)
        self.proj = _lin("rgbd_encoder.project_layer", s)
        self.goal = _lin("point_encoder", s)
        self.register_buffer("pe", s["rgbd_encoder.former_pe.position_embedding.weight"].clone())   # [2304, 384]
        cp = s["cond_pos_embed.position_embedding.weight"]
        self.register_buffer("gpos", cp[1:4].clone())
        self.register_buffer("rpos", cp[4:132].clone())
        # layer-0 / layer-1 self-attention on the query: layer 0 sees the constant query (folded here, fp32);
        # layer 1's self-attention depends on the memory and stays in the graph
        with torch.no_grad():
            q0 = s["rgbd_encoder.former_query.position_embedding.weight"]
            sq, sk, sv, so = _split_in_proj(f"{p}.0.self_attn", s)
            n1 = _ln(f"{p}.0.norm1", s)
            self.register_buffer("x0", n1(q0 + so(_mha(sq(q0), sk(q0), sv(q0)))).clone())
        q, k, v, o = _split_in_proj(f"{p}.1.self_attn", s)
        for n, m in dict(sa_q=q, sa_k=k, sa_v=v, sa_o=o, n1=_ln(f"{p}.1.norm1", s)).items():
            self.add_module(f"L1_{n}", m)

    def _ca_ff(self, i, x, mem):
        g = lambda n: getattr(self, f"L{i}_{n}")
        x = g("n2")(x + g("ca_o")(_mha(g("ca_q")(x), g("ca_k")(mem), g("ca_v")(mem))))
        return g("n3")(x + g("l2")(F.relu(g("l1")(x))))

    def forward(self, tokens, goal):
        mem = tokens[0] + self.pe                                                    # [2304, 384]
        x = self._ca_ff(0, self.x0, mem)
        x = self.L1_n1(x + self.L1_sa_o(_mha(self.L1_sa_q(x), self.L1_sa_k(x), self.L1_sa_v(x))))
        x = self._ca_ff(1, x, mem)
        r = self.proj(x) + self.rpos                                                  # [128, 384]
        g = self.goal(goal) + self.gpos                                               # [3, 384]
        return torch.cat([g, r], dim=0)[None]


_MODELS = {}


def build(part: str = PART, S: int = S_DEF):
    key = (part, S)
    if key not in _MODELS:
        s = sd()
        m = {"rgb": lambda: ViT("rgbd_encoder.rgb_model", s), "dep": lambda: ViT("rgbd_encoder.depth_model", s, True),
             "fuse": Fuse, "step_base": lambda: Step(False, S), "step_ft": lambda: Step(True, S),
             "critic": lambda: Critic(S)}[part]()
        _MODELS[key] = m.eval()
    return _MODELS[key]


def sample_inputs(part: str = PART, S: int = S_DEF, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    if part == "rgb":
        return [torch.randn(1, 3, 224, 224, generator=g)]
    if part == "dep":
        return [torch.rand(1, 1, 224, 224, generator=g) * 4.9 + 0.1]
    if part == "fuse":
        return [torch.randn(1, 2304, E, generator=g), torch.randn(1, 3, generator=g) * 3]
    if part in ("step_base", "step_ft"):
        t = 3 if part == "step_ft" else 8
        half = E // 2
        e = torch.exp(torch.arange(half) * -(math.log(10000) / (half - 1)))
        te = torch.cat(((t * e).sin(), (t * e).cos()))[None]
        return [torch.randn(S, T, 3, generator=g), te, torch.randn(1, NM, E, generator=g)]
    return [torch.cumsum(torch.randn(S, T, 3, generator=g) * 0.1, 1), torch.randn(1, NM, E, generator=g)]


def get_model():
    return build()


def get_sample_input():
    """recorded inputs of the golden set when XNAV_SAMPLE (an .npz of this part's inputs) is set, else synthetic"""
    f = os.environ.get("XNAV_SAMPLE")
    if f:
        import numpy as np  # noqa: PLC0415
        z = np.load(f)
        return [torch.from_numpy(z[k]) for k in sorted(z.files)]
    return sample_inputs()
