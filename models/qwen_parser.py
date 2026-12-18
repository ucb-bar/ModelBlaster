"""Qwen2.5-1.5B-Instruct (Apache-2.0) as fixed-shape FX-traceable decoder blocks with an external KV cache, for the
language-event intent parser (lang-event spec /scratch2/dima/lang_event/onnx/qwen2.5-1.5b_parser_spec.json).

The 28 decoder layers are cut into groups of N consecutive layers (one plan each: a 1.5B model does not fit one DSP
arena); every group graph has the same interface, so one T-row shape serves the prefix prefill (in T-token chunks),
the utterance prefill and the greedy decode (1 real row):

  block   x [1, T, 1536] (hidden rows in),
          kv [2N, S, 256] (the group's cache: layer l rows 2l = K after RoPE, 2l+1 = V; S slots, filled ones
                           unmasked by the bias),
          cos, sin [T, 1, 64] (RoPE tables of the T rows' positions; theta 1e6, halves layout),
          bias [T, S + T] (additive 0 / -inf: cache slots in use + causal over the T new rows)
          -> x' [1, T, 1536], kv_new [2N, T, 256] (the T rows' K / V; the host writes the real rows into its cache)
  head    x [1, 1, 1536] -> logits [1, 151936] (final RMSNorm + the tied lm_head)

The token embedding gather, the cache bookkeeping, the tables / bias and the argmax stay on the host (QwenRunner
below is that host loop in torch: the fp32 reference of the deployed driver and the calibration source).

Env for extract_graph (--model qwen_parser): MB_QWEN_PART block | head; MB_QWEN_GROUP g (layers g*N .. g*N+N-1);
MB_QWEN_N (7); MB_QWEN_T (32); MB_QWEN_S (512); MB_QWEN_REAL=1 loads the checkpoint (MB_QWEN_DIR), else seeded random
weights of the real shapes (MB_QWEN_LAYERS_TOTAL shrinks the model for tests).
--quant int8: linears W8A8 (per-channel int8 weights, per-row dynamic int8 activations, SmoothQuant alpha
MB_QWEN_ALPHA, default 0.65), calibrated on the parser's own prompts (get_calibration_samples).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

QDIR = os.environ.get("MB_QWEN_DIR", "/scratch2/dima/vq_ports/ext_qwen/Qwen2.5-1.5B-Instruct")
SPEC = os.environ.get("MB_QWEN_SPEC", "/scratch2/dima/lang_event/onnx/qwen2.5-1.5b_parser_spec.json")
NEG = float("-inf")


@dataclass(frozen=True)
class Cfg:
    hidden: int = 1536
    inter: int = 8960
    heads: int = 12
    kv_heads: int = 2
    head_dim: int = 128
    layers: int = 28
    vocab: int = 151936
    eps: float = 1e-6
    theta: float = 1e6
    n: int = 7                  # layers per group graph
    T: int = 32                 # rows per call
    S: int = 512                # cache slots

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        v = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(v + self.eps))


def rope_tables(pos: torch.Tensor, c: Cfg):
    """cos / sin [L, 1, D/2] for integer positions pos [L] (Qwen2RotaryEmbedding, halves layout)."""
    inv = 1.0 / (c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.int64).float() / c.head_dim))
    r = pos.float()[:, None] * inv[None, :]
    return torch.cos(r)[:, None, :], torch.sin(r)[:, None, :]


def apply_rope(x, cos, sin, d_half):
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def gqa_attention(q, k, v, c: Cfg, bias):
    """q [1, T, H, D]; k, v [L, kv*D]; bias [T, L] -> [1, T, H*D] (the g query heads of a KV head as GEMM rows)."""
    T, L, g, H, KV, D = q.shape[1], k.shape[0], c.heads // c.kv_heads, c.heads, c.kv_heads, c.head_dim
    qh = q.reshape(T, KV, g, D).permute(1, 2, 0, 3).reshape(KV, g * T, D)
    kh = k.reshape(L, KV, D).permute(1, 2, 0)                      # [KV, D, L]
    vh = v.reshape(L, KV, D).permute(1, 0, 2)                      # [KV, L, D]
    s = torch.bmm(qh * (D ** -0.5), kh)          # scale on q first: the raw q k^T exceeds the fp16 range in layer 0
    s = (s.reshape(KV, g, T, L) + bias).reshape(KV, g * T, L)
    p = F.softmax(s, dim=-1)
    o = torch.bmm(p, vh)
    return o.reshape(KV, g, T, D).permute(2, 0, 1, 3).reshape(1, T, H * D)


class Layer(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        d = c.hidden
        self.input_layernorm = RMSNorm(d, c.eps)
        self.post_attention_layernorm = RMSNorm(d, c.eps)
        self.q_proj = nn.Linear(d, c.heads * c.head_dim)
        self.k_proj = nn.Linear(d, c.kv_dim)
        self.v_proj = nn.Linear(d, c.kv_dim)
        self.o_proj = nn.Linear(c.heads * c.head_dim, d, bias=False)
        self.gate_proj = nn.Linear(d, c.inter, bias=False)
        self.up_proj = nn.Linear(d, c.inter, bias=False)
        self.down_proj = nn.Linear(c.inter, d, bias=False)


class Block(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.n))

    def forward(self, x, kv, cos, sin, bias):
        c = self.c
        T, S, dh = c.T, c.S, c.head_dim // 2
        new = []
        for i, L in enumerate(self.layers):
            h = L.input_layernorm(x)
            q = apply_rope(L.q_proj(h).reshape(1, T, c.heads, c.head_dim), cos, sin, dh)
            k = apply_rope(L.k_proj(h).reshape(1, T, c.kv_heads, c.head_dim), cos, sin, dh).reshape(T, c.kv_dim)
            v = L.v_proj(h).reshape(T, c.kv_dim)
            new += [k, v]
            ka = torch.cat([kv[2 * i], k], dim=0)                   # [S + T, 256]
            va = torch.cat([kv[2 * i + 1], v], dim=0)
            x = x + L.o_proj(gqa_attention(q, ka, va, c, bias))
            h = L.post_attention_layernorm(x)
            x = x + L.down_proj(F.silu(L.gate_proj(h)) * L.up_proj(h))
        return x, torch.stack(new, dim=0)                           # [1, T, d], [2N, T, 256]


HEAD_CHUNKS = int(os.environ.get("MB_QWEN_HEAD_CHUNKS", 4))


class Head(nn.Module):
    """final norm + lm_head; the 151936-row head as HEAD_CHUNKS column blocks (the htp int8 linear keeps per-column
    bias banks and scales of the whole N in VTCM: 6 MB at N = 151936, too close to the 8 MB)"""

    def __init__(self, c: Cfg):
        super().__init__()
        self.norm = RMSNorm(c.hidden, c.eps)
        self.lm_head = nn.Linear(c.hidden, c.vocab, bias=False)
        self.chunks = nn.ModuleList(nn.Linear(c.hidden, c.vocab // HEAD_CHUNKS, bias=False) for _ in range(HEAD_CHUNKS))

    def split(self):
        n = self.lm_head.weight.shape[0] // HEAD_CHUNKS
        with torch.no_grad():
            for i, ch in enumerate(self.chunks):
                ch.weight.copy_(self.lm_head.weight[i * n:(i + 1) * n])

    def forward(self, x):
        if HEAD_CHUNKS == 1:
            return self.lm_head(self.norm(x)).reshape(1, -1)
        # one norm per block: each block linear reads its own tensor (the htp fused-quantize linears gave NaN lanes
        # when several linears shared one quantized input: vq-lang board check, 2026-12-02)
        if os.environ.get("MB_QWEN_HEAD_CAT", "0") == "1":
            return torch.cat([ch(self.norm(x)) for ch in self.chunks], dim=-1).reshape(1, -1)
        # separate outputs (the host argmax runs over the blocks in order): the htp linears that wrote into the
        # concat buffer gave NaN lanes in every block but the last
        return tuple(ch(self.norm(x)).reshape(1, -1) for ch in self.chunks)


# ---------------------------------------------------------------- host loop (fp32 reference of the deployed driver)
class QwenRunner:
    """Groups + head + the host side: embedding gather, cache, tables, bias, chunked prefill, greedy decode."""

    def __init__(self, c: Cfg, blocks, head, embed):
        self.c, self.blocks, self.head, self.embed = c, blocks, head, embed
        self.want = None                    # record only this group (int) / "head" (None: all)
        self.reset()

    def reset(self):
        c = self.c
        self.kv = [torch.zeros(2 * c.n, c.S, c.kv_dim) for _ in self.blocks]
        self.pos = 0
        self.record = None                  # list -> per-group block inputs of every call (calibration)

    def snapshot(self):
        return [k.clone() for k in self.kv], self.pos

    def restore(self, snap):
        self.kv, self.pos = [k.clone() for k in snap[0]], snap[1]

    def call_inputs(self, ids):
        """Block inputs (x, cos, sin, bias) for <= T new tokens at positions pos.. (pad rows repeat the last token)."""
        c = self.c
        n = len(ids)
        assert 1 <= n <= c.T and self.pos + n <= c.S, (n, self.pos)
        idp = list(ids) + [ids[-1]] * (c.T - n)
        x = self.embed[torch.tensor(idp)].reshape(1, c.T, c.hidden).float()
        pos = torch.arange(self.pos, self.pos + c.T)
        cos, sin = rope_tables(pos, c)
        bias = torch.full((c.T, c.S + c.T), NEG)
        bias[:, :self.pos] = 0.0
        bias[:, c.S:] = torch.triu(torch.full((c.T, c.T), NEG), diagonal=1)
        return x, cos, sin, bias, n

    @torch.no_grad()
    def step(self, ids, run_block=None, run_head=None):
        """Feed ids (<= T tokens) -> logits of the last one; appends their K / V to the cache."""
        x, cos, sin, bias, n = self.call_inputs(ids)
        for g, B in enumerate(self.blocks):
            if self.record is not None and self.want in (None, g):
                self.record.append((g, [x.clone(), self.kv[g].clone(), cos, sin, bias]))
            x, kvn = (run_block or (lambda g, *a: self.blocks[g](*a)))(g, x, self.kv[g], cos, sin, bias)
            self.kv[g][:, self.pos:self.pos + n] = kvn[:, :n]
        self.pos += n
        last = x[:, n - 1:n]
        if self.record is not None and self.want in (None, "head"):
            self.record.append(("head", [last.clone()]))
        lg = (run_head or self.head)(last)
        return torch.cat(lg, dim=-1) if isinstance(lg, tuple) else lg

    @torch.no_grad()
    def prefill(self, ids, **kw):
        lg = None
        for i in range(0, len(ids), self.c.T):
            lg = self.step(ids[i:i + self.c.T], **kw)
        return lg

    @torch.no_grad()
    def generate(self, ids, max_new=20, stop=lambda t: False, **kw):
        lg = self.prefill(ids, **kw)
        out = []
        for _ in range(max_new):
            t = int(lg[0].argmax())
            out.append(t)
            if stop(t) or len(out) == max_new:
                break
            lg = self.step([t], **kw)
        return out


# ---------------------------------------------------------------- build
def env_cfg() -> Cfg:
    c = Cfg(n=int(os.environ.get("MB_QWEN_N", 7)), T=int(os.environ.get("MB_QWEN_T", 32)), S=int(os.environ.get("MB_QWEN_S", 512)))
    if os.environ.get("MB_QWEN_SIZE", "1.5b") == "0.5b":   # k1-lightchain: Qwen2.5-0.5B-Instruct dims (its config.json)
        c = replace(c, hidden=896, inter=4864, heads=14, kv_heads=2, head_dim=64, layers=24)
    if os.environ.get("MB_QWEN_LAYERS_TOTAL"):
        c = replace(c, layers=int(os.environ["MB_QWEN_LAYERS_TOTAL"]))
    return c


def build(c: Cfg, real: bool, seed: int = 0):
    torch.manual_seed(seed)
    ng = c.layers // c.n
    assert ng * c.n == c.layers, (c.layers, c.n)
    blocks = [Block(c).eval() for _ in range(ng)]
    head = Head(c).eval()
    if real:
        from safetensors.torch import load_file
        sd = load_file(os.path.join(QDIR, "model.safetensors"))
        sd = {k: v.float() for k, v in sd.items()}
        for li in range(c.layers):
            L = blocks[li // c.n].layers[li % c.n]
            p = f"model.layers.{li}."
            for nm in ("input_layernorm", "post_attention_layernorm"):
                getattr(L, nm).weight.data.copy_(sd[p + nm + ".weight"])
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(L, nm).weight.data.copy_(sd[p + "self_attn." + nm + ".weight"])
                if getattr(L, nm).bias is not None:
                    getattr(L, nm).bias.data.copy_(sd[p + "self_attn." + nm + ".bias"])
            for nm in ("gate_proj", "up_proj", "down_proj"):
                getattr(L, nm).weight.data.copy_(sd[p + "mlp." + nm + ".weight"])
        head.norm.weight.data.copy_(sd["model.norm.weight"])
        embed = sd["model.embed_tokens.weight"]
        head.lm_head.weight.data.copy_(sd.get("lm_head.weight", embed))
        head.split()
    else:
        with torch.no_grad():
            for m in [m for b in blocks for m in b.modules()] + list(head.modules()):
                if isinstance(m, nn.Linear):
                    m.weight.mul_(0.5)
        embed = torch.randn(c.vocab, c.hidden) * 0.02
    return QwenRunner(c, blocks, head, embed)


_C: dict = {}


def runner() -> QwenRunner:
    if "r" not in _C:
        _C["r"] = build(env_cfg(), bool(os.environ.get("MB_QWEN_REAL")))
    return _C["r"]


def _part():
    return os.environ.get("MB_QWEN_PART", "block")


def _group():
    return int(os.environ.get("MB_QWEN_GROUP", 0))


def get_model():
    r = runner()
    return r.head if _part() == "head" else r.blocks[_group()]


# ---------------------------------------------------------------- prompts
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QDIR)


def prompt_ids(T, text):
    spec = json.load(open(SPEC))
    msgs = [dict(m) for m in spec["messages_prefix"]] + [{"role": "user", "content": text}]
    return T.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")[0].tolist(), spec["prefix_tokens"]


def calib_texts(k):
    import glob
    out = []
    for f in sorted(glob.glob("/scratch/dima/smolvla_forest_lang_bulk/flroot/cache/lang_v1/episodes/train_*.json")):
        out += [e["instruction"] for e in json.load(open(f))["episodes"]]
    step = max(1, len(out) // max(k, 1))
    return out[::step][:k]


def _records(k):
    """Block / head inputs of the fp32 runner over: the prefix prefill chunks, then for k train utterances the
    utterance prefill + the greedy decode (stop at EOS / newline), each from the prefix cache."""
    if ("rec", k) in _C:
        return _C[("rec", k)]
    r, T = runner(), tokenizer()
    r.want = "head" if _part() == "head" else _group()
    ids0, P = prompt_ids(T, "Go to the red tent.")
    r.reset(); r.record = []
    r.prefill(ids0[:P])
    snap = r.snapshot()
    recs = list(r.record)
    stop = lambda t: t in (151645, 151643) or "\n" in T.decode([t])
    for text in calib_texts(k):
        ids, _ = prompt_ids(T, text)
        r.restore(snap); r.record = []
        r.generate(ids[P:], stop=stop)
        recs += r.record
    r.record = None
    _C[("rec", k)] = recs
    return recs


def get_sample_input():
    """The golden: the utterance prefill of 'Go to the red tent.' after the prefix (real weights), else seeded."""
    c, part = env_cfg(), _part()
    if os.environ.get("MB_QWEN_REAL"):
        recs = _records(int(os.environ.get("MB_QWEN_GOLDEN_K", 1)))
        P_chunks = math.ceil(json.load(open(SPEC))["prefix_tokens"] / c.T)
        want = "head" if part == "head" else _group()
        hits = [v for g, v in recs if g == want]
        return hits[P_chunks] if part != "head" else hits[P_chunks]
    g = torch.Generator().manual_seed(1)
    if part == "head":
        return torch.randn(1, 1, c.hidden, generator=g)
    r = runner()
    x, cos, sin, bias, _ = r.call_inputs(list(range(100, 100 + c.T // 2)))
    return [torch.randn(1, c.T, c.hidden, generator=g), torch.randn(2 * c.n, c.S, c.kv_dim, generator=g), cos, sin, bias]


def get_calibration_samples(n):
    """n = number of train utterances (each: prefill + decode calls); plus the prefix chunks."""
    want = "head" if _part() == "head" else _group()
    return [v for g, v in _records(n) if g == want]


ALPHA = float(os.environ.get("MB_QWEN_ALPHA", 0.65))


def get_int8_mixed_policy():
    env = os.environ.get("MB_QWEN_INT8")
    if env:
        return env
    pol = {"base": "linear", "alpha": ALPHA, "keep_fp32": []}
    if _part() == "head":
        pol["merge_max_rows"] = 0          # keep the head's column blocks separate linears
    return pol
