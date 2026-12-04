"""CPU model of the plan-interpreter direct-conv candidates (kern_dconv.c, --dc 8 / --dc 16) for task-metric evaluation.

walk(ir, inputs, mode) is f16_ir.walk with every eligible conv chain (the chains k3_dc_plan takes:
im2col NHWC binary16, KH x KW > 1, stride 1 / 2, quantize_rows_s8 with unit column factors, linear_dq_s8 with a
binary16 output) computed with the candidate's numerics instead of im2col + per-patch int8:
  mode 8  : each input pixel quantised once with the reference quantiser (s_p = absmax / 127, round half away,
            clamp +-127); f = sum over taps (kh, kw) of fma(s_p, acc_tap, f) in fp32; y = f * w_scale + bias (fp32)
  mode 16 : binary16 activations (subnormals read as 0, as the IME does) times the int8 weight integers, fp32
            accumulation rounded once per 8-channel slab step in the kernel's order ((kh, slab, kw) for KW 3,
            else (tap, slab)); y = C * w_scale + bias.
fp32 fma / exact slab sums are evaluated in float64 (exact except in rare double-rounding cases); the C kernels are
held byte-exact to their own scalar reference by --dc-check, this model is for accuracy only.

    python dc_walk.py IR_DIR MODE      (prints the chains it takes and the golden-input error vs the IR's walk)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu_eval" / "harness"))
import f16_ir  # noqa: E402
from modelblaster.pipeline import int8_mixed as M  # noqa: E402


def chains(ir, mode: int = 8, one_by_one: bool = True, nchw_ok: bool = True) -> dict:
    """linear op index -> (im2col op, quantize op, linear op) for every chain the C plan takes (mode 16 also takes
    the 1 x 1 convs unless one_by_one is False, as --dc-1x1)"""
    T, ops, W = ir.graph["tensors"], ir.ops, ir.weights
    out = {}
    for i in range(len(ops) - 2):
        im, qo, li = ops[i], ops[i + 1], ops[i + 2]
        if f16_ir.base_kind(im["op"]) != "im2col" or qo["op"] != "quantize_rows_s8" or li["op"] != "linear_dq_s8":
            continue
        sh = im["shape"]
        nchw = sh.get("layout") != "nhwc"     # (k1-vipl) NCHW im2col ((ic, kh, kw) columns): stems with IC <= 4
        if (nchw and (sh["IC"] > 4 or not nchw_ok)) or (sh["KH"] * sh["KW"] < 2 and not (mode == 16 and one_by_one)) or sh["KH"] > 7 or sh["KW"] > 7:
            continue
        if sh["SH"] != sh["SW"] or sh["SH"] not in (1, 2) or sh["DH"] != 1 or sh["DW"] != 1:
            continue
        if qo["inputs"][0] != im["outputs"][0] or li["inputs"][:2] != qo["outputs"][:2]:
            continue
        if T[im["inputs"][0]].get("dtype") != "f16" or T[li["outputs"][0]].get("dtype") != "f16":
            continue
        if li["shape"]["N"] % 8:
            continue
        if len(qo["inputs"]) > 1:
            ck = T[qo["inputs"][1]].get("const")
            if not ck or not np.all(np.asarray(W[ck]) == 1.0):
                continue
        out[i + 2] = (im, qo, li)
    return out


def _round_half_away(v: torch.Tensor) -> torch.Tensor:
    return torch.sign(v) * torch.floor(v.abs().double() + 0.5).to(v.dtype)


def _taps(x: torch.Tensor, sh: dict) -> torch.Tensor:
    """[IH*IW, IC] -> [KH*KW, OH*OW, IC] (zero padding)"""
    IH, IW, KH, KW, S, PH, PW = (sh[k] for k in ("IH", "IW", "KH", "KW", "SH", "PH", "PW"))
    IC = x.shape[-1]
    OH, OW = sh["OH"], sh["OW"]
    xp = torch.nn.functional.pad(x.reshape(IH, IW, IC), (0, 0, PW, PW, PH, PH))
    t = []
    for kh in range(KH):
        for kw in range(KW):
            t.append(xp[kh:kh + S * (OH - 1) + 1:S, kw:kw + S * (OW - 1) + 1:S, :].reshape(OH * OW, IC))
    return torch.stack(t)


def conv(ir, im: dict, li: dict, x: torch.Tensor, mode: int) -> torch.Tensor:
    sh = im["shape"]
    IC, KH, KW = sh["IC"], sh["KH"], sh["KW"]
    N = li["shape"]["N"]
    w = torch.from_numpy(np.asarray(ir.weights[li["weight"]], np.int8).astype(np.float64))
    if sh.get("layout") != "nhwc":                                # (k1-vipl) (ic, kh, kw) columns, NCHW source
        w = w.reshape(N, IC, KH * KW).transpose(1, 2).contiguous()
        x = x.reshape(IC, sh["IH"] * sh["IW"]).T.contiguous()
    else:
        w = w.reshape(N, KH * KW, IC)
    ws = torch.from_numpy(np.asarray(ir.weights[li["w_scale"]], np.float32))
    b = torch.from_numpy(np.asarray(ir.weights[li["bias"]], np.float32)) if li.get("bias") else torch.zeros(N)
    x = x.reshape(sh["IH"] * sh["IW"], IC).float()
    if mode == 8:
        a = x.abs().amax(1)
        s = torch.where(a > 0, a / torch.tensor(127.0), torch.ones_like(a))
        inv = torch.tensor(1.0) / s
        q = _round_half_away(x * inv[:, None]).clamp(-127, 127).double()
        qt = _taps(q, sh)                                          # [T, M, IC]
        st = _taps(s[:, None], sh)[..., 0].double()               # [T, M] (0 on the border)
        f = torch.zeros(qt.shape[1], N, dtype=torch.float32)
        for t in range(KH * KW):
            acc = qt[t] @ w[:, t, :].T                             # exact int
            f = (st[t][:, None] * acc + f.double()).float()        # fma in fp32 (float64 product exact)
    else:
        xd = torch.where(x.abs() < 2.0 ** -14, torch.zeros_like(x), x).double()
        xt = _taps(xd, sh)
        cs, nsl = 8, (IC + 7) // 8
        f = torch.zeros(xt.shape[1], N, dtype=torch.float32)
        steps = ([(kh * KW + kw, sl) for kh in range(KH) for sl in range(nsl) for kw in range(KW)] if KW == 3 else
                 [(t, sl) for t in range(KH * KW) for sl in range(nsl)])
        for t, sl in steps:
            c0, c1 = sl * cs, min(IC, sl * cs + cs)
            f = (f.double() + xt[t][:, c0:c1] @ w[:, t, c0:c1].T).float()
    y = f * ws[None, :]
    return y + b[None, :]


def walk(ir, inputs: dict, mode: int, record=None, keep=None, nchw_ok: bool = True, only=None, ops=None,
         one_by_one: bool = True) -> dict:
    """f16_ir.walk with the dc chains replaced (mode 0: f16_ir.walk itself). only: keep the chains in this set (K1 /
    VENTUNO line); ops: only the chains whose linear op index is in this set take the dc numerics (k3-mixcheck: a
    per-group mix, unknown indices refused; None = every chain); one_by_one False = --dc-1x1 0.
    consolidated (MERGE_LOG M3): both lines' parameters, each default unchanged."""
    if mode == 0 or (ops is not None and not ops):
        return f16_ir.walk(ir, inputs, record=record, keep=keep)
    ch = chains(ir, mode, one_by_one, nchw_ok=nchw_ok)
    if only is not None:
        ch = {k: v for k, v in ch.items() if k in only}
    if ops is not None:
        ops = set(ops)
        bad = ops - set(ch)
        if bad:
            raise ValueError(f"not dc chains: {sorted(bad)}")
        ch = {k: v for k, v in ch.items() if k in ops}
    skip = {i - 2 for i in ch} | {i - 1 for i in ch}
    wt = M._walk_torch()
    T = ir.graph["tensors"]
    env = {k: (v if torch.is_tensor(v) else torch.from_numpy(np.asarray(v))).float().reshape(ir.tshape(k))
           for k, v in inputs.items()}
    env.update(ir.const_tensors("cpu"))
    keep = set(keep or ()) | set(ir.output_names())
    with torch.no_grad():
        for k, op in enumerate(ir.ops):
            if k in skip:
                continue
            if k in ch:
                im, _, li = ch[k]
                outs = [conv(ir, im, li, env[im["inputs"][0]], mode)]
            else:
                ins = [env[t] for t in op["inputs"]]
                kind = op["op"]
                rule = M.TORCH_RULES.get(f16_ir.base_kind(kind))
                outs = rule(ir, op, ins) if rule is not None else wt._rule(kind)(ir, op, ins, "cpu")
            for name, val in zip(op["outputs"], outs):
                val = val.reshape(ir.tshape(name))
                if T[name].get("dtype") == "f16" and val.is_floating_point():
                    val = val.half().float()
                env[name] = val
                if record is not None:
                    record(name, val)
    return {k: v for k, v in env.items() if k in keep}


def main():
    from mbir import load_ir
    ir = load_ir(sys.argv[1])
    mode = int(sys.argv[2])
    print("chains", sorted(chains(ir, mode)))
    nm = f16_ir.input_names(ir)[0]
    g = dict(ir.input_tensors("cpu"))
    ref = f16_ir.walk(ir, g)
    o = walk(ir, g, mode)
    for t in ir.output_names():
        a, r = o[t].double(), ref[t].double()
        print(t, "rel-L2 vs IR walk", float((a - r).norm() / r.norm()), "golden rel-L2",
              float((a.reshape(-1) - torch.from_numpy(ir.golden_out.reshape(-1)).double()[:a.numel()]).norm() /
                    torch.from_numpy(ir.golden_out.reshape(-1)).double()[:a.numel()].norm()))


if __name__ == "__main__":
    main()
