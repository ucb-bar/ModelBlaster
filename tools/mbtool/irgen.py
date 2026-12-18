"""Synthetic single-op (or few-op) models compiled through the real ModelBlaster path.

A case is a family name plus parameters. It becomes a KernelBench-style torch file (class Model, get_inputs), which
goes through pipeline/extract_graph.py --bench-file, then harness_k3ir/f16_ir.py and pack_ir.py exactly like a real
port, for one numerics variant:

  fp32   extract fp32 -> f16_ir fused -> pack            (the runtime's fp32 kinds)
  fp16   ... fused -> f16_ir f16 -> pack                 (binary16 storage, fp32 math: the _f16 contract)
  w8a8   extract int8 --int8-mixed (linears / convs as dynamic per-row int8 GEMMs, fp32 islands) -> pack
  mixed  ... w8a8 IR -> f16_ir f16 -> pack               (int8 GEMMs, fp16 elsewhere)

The IR directory keeps io.npz (packed input, fp32 torch golden output) so every compiled case carries its own
reference. Used by the fuzz tests, the coverage probes and mb_port (op-list queries)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from . import env

W8A8_POLICY = {"base": "linear", "alpha": 0.5, "keep_fp32": [], "conv_as_linear": True}
VARIANTS = ("fp32", "fp16", "w8a8", "mixed")
CACHE_VERSION = 2

_HDR = '''import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _g(i=0):
    return torch.Generator().manual_seed({seed} + i)


def get_init_inputs():
    return []
'''

# family -> (parameter defaults, model body, inputs). Bodies use the parameters as format fields.
FAMILIES = {
    "conv2d": ({"N": 1, "IC": 8, "OC": 8, "H": 16, "W": 16, "k": 3, "s": 1, "p": 1, "d": 1, "g": 1, "bias": 1,
                "act": "none"},
               '''class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.c = nn.Conv2d({IC}, {OC}, {k}, stride={s}, padding={p}, dilation={d}, groups={g}, bias=bool({bias}))
    def forward(self, x):
        return _act(self.c(x), "{act}")
''', "[torch.randn({N}, {IC}, {H}, {W}, generator=_g())]"),
    "conv2d_chain": ({"C": 48, "H": 24, "W": 44, "n": 2, "act": "gelu"},
                     '''class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.c = nn.ModuleList(nn.Conv2d({C}, {C}, 3, padding=1) for _ in range({n}))
    def forward(self, x):
        for c in self.c:
            x = _act(c(x), "{act}")
        return x
''', "[torch.randn(1, {C}, {H}, {W}, generator=_g())]"),
    "conv1d": ({"C": 16, "OC": 16, "T": 64, "k": 3, "s": 1, "p": 1, "act": "none"},
               '''class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.c = nn.Conv1d({C}, {OC}, {k}, stride={s}, padding={p})
    def forward(self, x):
        return _act(self.c(x), "{act}")
''', "[torch.randn(1, {C}, {T}, generator=_g())]"),
    "linear": ({"B": 1, "M": 16, "K": 64, "N": 48, "bias": 1, "act": "none", "scale": 1.0},
               '''class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.l = nn.Linear({K}, {N}, bias=bool({bias}))
    def forward(self, x):
        return _act(self.l(x), "{act}")
''', "[{scale} * torch.randn({B}, {M}, {K}, generator=_g())]"),
    "linear_shared": ({"M": 8, "K": 64, "N": 96, "n": 4, "cat": 0},
                      '''class Model(nn.Module):
    """n linears reading one input (one quantized activation shared by several int8 GEMMs); cat = 1 writes them
    into one concatenated output (outputs as views of a concat buffer), else n separate outputs"""
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.l = nn.ModuleList(nn.Linear({K}, {N}, bias=False) for _ in range({n}))
        self.n = nn.LayerNorm({K})
    def forward(self, x):
        h = self.n(x)
        ys = [l(h) for l in self.l]
        return torch.cat(ys, dim=-1) if {cat} else tuple(ys)
''', "[torch.randn(1, {M}, {K}, generator=_g())]"),
    "sdpa": ({"H": 4, "S": 32, "T": 32, "D": 32, "mask": "none"},
             '''class Model(nn.Module):
    def forward(self, q, k, v):
        if "{mask}" == "none":
            return F.scaled_dot_product_attention(q, k, v)
        if "{mask}" == "chain":       # explicit 4-D q k^T -> softmax -> p v on the graph inputs
            return torch.softmax((q @ k.transpose(-1, -2)) * (1.0 / math.sqrt({D})), dim=-1) @ v
        # additive mask (the right half of the keys masked out), attention written out per head as 3-D bmm: the
        # form the plan runtimes compile (a masked F.scaled_dot_product_attention is refused by the extractor)
        m = torch.zeros({S}, {T})
        if "{mask}" == "rows":        # whole query rows masked (invalid proposals): softmax over equal -60000 scores
            m[{S} // 2:, :] = -60000.0
        else:
            m[:, {T} // 2:] = -60000.0 if "{mask}" == "big" else float("-inf")
        q3, k3, v3 = q.reshape({H}, {S}, {D}), k.reshape({H}, {T}, {D}), v.reshape({H}, {T}, {D})
        s = torch.bmm(q3, k3.transpose(1, 2)) * (1.0 / math.sqrt({D})) + m
        return torch.bmm(torch.softmax(s, dim=-1), v3).reshape(1, {H}, {S}, {D})
''', "[torch.randn(1, {H}, {S}, {D}, generator=_g(0)), torch.randn(1, {H}, {T}, {D}, generator=_g(1)), "
     "torch.randn(1, {H}, {T}, {D}, generator=_g(2))]"),
    "attn_block": ({"S": 48, "Dm": 128, "H": 4, "chain": 0},
                   '''class Model(nn.Module):
    """pre-norm self-attention block (q / k / v / o linears, sdpa, residual): a decode-like graph"""
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.n = nn.LayerNorm({Dm})
        self.qkv = nn.ModuleList(nn.Linear({Dm}, {Dm}) for _ in range(3))
        self.o = nn.Linear({Dm}, {Dm})
    def forward(self, x):
        h = self.n(x)
        q, k, v = (l(h).reshape(1, {S}, {H}, {Dm} // {H}).transpose(1, 2) for l in self.qkv)
        if {chain}:      # explicit q k^T -> softmax -> p v chain (the runtimes' attention-fusion input)
            a = torch.softmax((q @ k.transpose(-1, -2)) * ({H} / {Dm}) ** 0.5, dim=-1) @ v
        else:
            a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(1, {S}, {Dm})
        return x + self.o(a)
''', "[torch.randn(1, {S}, {Dm}, generator=_g())]"),
    "cat": ({"n": 3, "C": 1, "H": 8, "W": 8, "dim": 1},
            '''class Model(nn.Module):
    def forward(self, {args}):
        return torch.cat([{scaled}], dim={dim})
''', "[torch.randn(1, {C}, {H}, {W}, generator=_g(i)) for i in range({n})]"),
    "pad": ({"C": 4, "H": 12, "W": 12, "p": 1, "mode": "reflect"},
            '''class Model(nn.Module):
    def forward(self, x):
        return F.pad(x * 2.0, ({p}, {p}, {p}, {p}), mode="{mode}")
''', "[torch.randn(1, {C}, {H}, {W}, generator=_g())]"),
    "norm": ({"M": 16, "K": 96, "kind": "layer_norm"},
             '''class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed({seed})
        self.n = nn.LayerNorm({K})
        with torch.no_grad():
            self.n.weight.uniform_(0.5, 1.5); self.n.bias.uniform_(-0.5, 0.5)
    def forward(self, x):
        return self.n(x) if "{kind}" == "layer_norm" else torch.softmax(x, dim=-1)
''', "[torch.randn(1, {M}, {K}, generator=_g())]"),
    "pool": ({"C": 8, "H": 16, "W": 16, "kind": "max", "k": 2},
             '''class Model(nn.Module):
    def forward(self, x):
        if "{kind}" == "max":
            return F.max_pool2d(x, {k})
        return F.interpolate(x, scale_factor={k}, mode="nearest")
''', "[torch.randn(1, {C}, {H}, {W}, generator=_g())]"),
}

_ACT = '''

def _act(y, a):
    return {"none": lambda t: t, "relu": F.relu, "gelu": F.gelu, "silu": F.silu, "sigmoid": torch.sigmoid,
            "tanh": torch.tanh}[a](y)
'''


def case_id(family: str, params: dict) -> str:
    p = dict(FAMILIES[family][0])
    p.update(params)
    keys = "_".join(f"{k}{v}" for k, v in sorted(p.items()) if v != FAMILIES[family][0].get(k))
    return f"{family}{'_' + keys if keys else ''}".replace(".", "p").replace("-", "m")


def bench_source(family: str, params: dict, seed: int = 0) -> str:
    defaults, body, inputs = FAMILIES[family]
    p = dict(defaults)
    p.update(params)
    p["seed"] = seed
    if family == "cat":
        names = [f"x{i}" for i in range(int(p["n"]))]
        p["args"] = ", ".join(names)
        p["scaled"] = ", ".join(f"{a} * 1.5" for a in names)
    return (_HDR.format(seed=seed) + _ACT + "\n\n" + body.format(**p) + "\n\ndef get_inputs():\n    return "
            + inputs.format(**p) + "\n")


def _run(cmd, log, extra_env=None):
    with open(log, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env.child_env(extra_env))
    return r.returncode


def compile_bench(bench: str, out: str, variant: str, log: str | None = None, policy: dict | None = None,
                  extra_env: dict | None = None) -> dict:
    """bench file -> out/{ir_*, pk.*} for one numerics variant. Returns {"ok", "prefix", "ir", "stage", "error"}."""
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    log = log or str(o / "compile.log")
    tmp = o / "tmp"
    tmp.mkdir(exist_ok=True)
    ex = {"TMPDIR": str(tmp), **(extra_env or {})}
    eg = env.ROOT / "pipeline" / "extract_graph.py"
    f16 = env.K3IR / "f16_ir.py"
    pk = env.K3IR / "pack_ir.py"
    py = env.PY
    src_arg = ["--model", bench[6:]] if bench.startswith("model:") else ["--bench-file", bench]
    if variant not in VARIANTS:
        raise ValueError(variant)
    # the fp32 extract always runs: its io.npz output is the fp32 torch golden of the sample input
    if _run([py, eg, *src_arg, "--quant", "fp32", "--out-dir", o / "ir_fp32"], log, ex):
        return {"ok": False, "stage": "extract", "error": _tail(log)}
    if variant in ("fp32", "fp16"):
        if _run([py, f16, "fused", o / "ir_fp32", o / "ir_fused"], log, ex):
            return {"ok": False, "stage": "fused", "error": _tail(log)}
        src = o / "ir_fused"
        if variant == "fp16":
            if _run([py, f16, "f16", src, o / "ir_f16"], log, ex):
                return {"ok": False, "stage": "f16", "error": _tail(log)}
            src = o / "ir_f16"
    else:
        pol = [] if (bench.startswith("model:") and policy is None) else ["--int8-mixed", json.dumps(policy or W8A8_POLICY)]
        if _run([py, eg, *src_arg, "--quant", "int8", *pol, "--out-dir", o / "ir_w8a8"], log, ex):
            return {"ok": False, "stage": "extract_int8", "error": _tail(log)}
        src = o / "ir_w8a8"
        if variant == "mixed":
            if _run([py, f16, "f16", src, o / "ir_mixed"], log, ex):
                return {"ok": False, "stage": "f16", "error": _tail(log)}
            src = o / "ir_mixed"
    prefix = o / f"pk_{variant}"
    if _run([py, pk, src, prefix], log, ex):
        return {"ok": False, "stage": "pack", "error": _tail(log)}
    io = np.load(src / "io.npz")
    np.asarray(io["input"], np.float32).tofile(str(o / "in.bin"))
    return {"ok": True, "prefix": str(prefix), "ir": str(src), "input": str(o / "in.bin"),
            "golden": golden_of(o), "walk": np.asarray(io["output"], np.float64).ravel()}


def golden_of(d) -> np.ndarray:
    """fp32 torch output of the sample input (the fp32 extract's io.npz)"""
    return np.asarray(np.load(Path(d) / "ir_fp32" / "io.npz")["output"], np.float64).ravel()


def compile_case(family: str, params: dict, variant: str, root: str, seed: int = 0) -> dict:
    cid = case_id(family, params)
    src = bench_source(family, params, seed)
    h = hashlib.sha1((src + variant + str(CACHE_VERSION)).encode()).hexdigest()[:10]
    d = Path(root) / f"{cid}__{variant}__{h}"
    d.mkdir(parents=True, exist_ok=True)
    b = d / "bench.py"
    b.write_text(src)
    done = d / "done.json"
    if done.exists():                       # cache: same source + variant
        r = json.loads(done.read_text())
        if r.get("ok"):
            r["golden"] = golden_of(d)
            r["walk"] = np.load(Path(r["ir"]) / "io.npz")["output"].astype(np.float64).ravel()
        return r
    r = compile_bench(str(b), str(d), variant)
    r.update({"case": cid, "family": family, "params": params, "variant": variant, "dir": str(d)})
    done.write_text(json.dumps({k: v for k, v in r.items() if k not in ("golden", "walk")}))
    return r


def _tail(log, n=1500):
    try:
        return Path(log).read_text()[-n:]
    except OSError:
        return ""
