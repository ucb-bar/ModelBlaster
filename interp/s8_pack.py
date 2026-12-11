"""Pack a static per-tensor int8 CNN IR (ModelBlaster `--quant int8` extract: conv2d_s8 / conv2d_s8_pc, silu_s8,
add_s8, catN_c1_s8, chunk2_c1, maxpool2d_s8, upsample_nearest_s8; NCHW, symmetric, static calibrated scales, the
K1 / FireSim codegen builds) into a K3 IR plan for the static int8 path (k3_m5, Q481; kern_s8.c).

    python s8_pack.py IR_DIR OUT_PREFIX

Lowering (activations NHWC int8 between layers; the graph input stays the IR's NCHW int8 `x`, the outputs are the
IR's NCHW tensors, so the plan's input / output bytes are the IR's io.npz bytes; with --f32-io the plan takes the fp32
NCHW image and returns fp32 heads, the quantize / dequantize timed inside it as qin_s8 / dq_s8):
  conv2d_s8(_pc) [-> silu_s8]  -> conv_s8: int32 accumulation, the golden's fixed-point requantize (multiplier, shift,
                                  wrap) + clamp, then an optional 256-entry int8 table (the fused silu_s8)
  silu_s8 (unfused)             -> map_s8 with its table
  catN_c1_s8                    -> cat_s8: per input a 256-entry requantize table (or a copy when it is the identity)
  chunk2_c1                     -> no op: its outputs are channel-slice views read in place (conv / cat / add strides)
  add_s8                        -> add_s8: a 65536-entry table over (a, b)
  maxpool2d_s8                  -> maxpool_s8 (NHWC)
  upsample_nearest_s8           -> ups_s8 (NHWC pixel replication)
  conv [-> silu] read only by a catN -> the conv writes its slice of the cat's buffer (tables composed), the cat skips
                                  that input (ip[6] bitmask); into the NCHW graph output when that cat is an output
Every float-defined int8 map (silu, requantize-on-concat, add) is tabulated here from the golden simulator's own
expressions (numpy float32, half-even rounding unless MB_INT8_GOLDEN_C_FLOAT=1), so the kernels are pure integer
code and the plan is bit-exact against the IR's golden by construction (checked by s8_check.py).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np
import torch

import pack_ir as P

KINDS = P.KINDS + ["conv_s8", "map_s8", "cat_s8", "add_s8", "maxpool_s8", "ups_s8", "qin_s8", "dq_s8"]
KID = {k: i for i, k in enumerate(KINDS)}
C_FLOAT = os.environ.get("MB_INT8_GOLDEN_C_FLOAT", "0") == "1"
V = np.arange(-128, 128, dtype=np.int8)


def _round(x):
    """the golden's rounding of a float32 array: np.round (half-even), or roundf (half away) under C_FLOAT"""
    if C_FLOAT:
        x = np.asarray(x, dtype=np.float64)
        return np.sign(x) * np.floor(np.abs(x) + 0.5)
    return np.round(x)


def lut_silu(q) -> np.ndarray:
    fv = V.astype(np.float32) * np.float32(q["scale_in"])
    y = fv / (np.float32(1.0) + np.exp(-fv).astype(np.float32))
    v = _round(y.astype(np.float32) / np.float32(q["scale_out"])).astype(np.int32)
    return np.clip(v, q["activation_min"], q["activation_max"]).astype(np.int8)


def lut_requant(s_in, s_out, amin, amax) -> np.ndarray:
    fv = V.astype(np.float32) * np.float32(s_in)
    v = _round(fv / np.float32(s_out)).astype(np.int32)
    return np.clip(v, amin, amax).astype(np.int8)


def tab_add(q) -> np.ndarray:
    """table[(a + 128) * 256 + (b + 128)], as a21lib's add_s8 (torch float32 ops, torch.round half-even)"""
    a = torch.from_numpy(np.repeat(V, 256)).to(torch.float32) * np.float32(q["scale_a"])
    b = torch.from_numpy(np.tile(V, 256)).to(torch.float32) * np.float32(q["scale_b"])
    f = (a + b) / np.float32(q["scale_out"])
    if C_FLOAT:
        v = torch.from_numpy(_round(f.numpy()).astype(np.int32))
    else:
        v = torch.round(f).to(torch.int32)
    return v.clamp(q["activation_min"], q["activation_max"]).to(torch.int8).numpy()


def compose(a, b):
    """table of b(a(v))"""
    return b[(a.astype(np.int32) + 128)]


def pack(ir_dir: str, out: str, f32_io: bool = False, f32_in: str | None = None) -> dict:
    d = Path(ir_dir)
    g = json.loads((d / "graph.json").read_text())
    wz = np.load(d / "weights.npz")
    W = {k: wz[k] for k in wz.files}
    T = g["tensors"]
    ops = g["ops"]
    readers = collections.defaultdict(list)
    for i, op in enumerate(ops):
        for t in op["inputs"]:
            readers[t].append(i)
    xin = g["input"]["tensor"]
    outs = g["output"].get("tensors") or [g["output"]["tensor"]]

    # tensors: every IR tensor is NHWC int8 here except the input (NCHW) and the outputs (NCHW copies of NHWC
    # *_nhwc tensors)
    names, nel, layout = [], {}, {}

    def add_t(n, ne):
        names.append(n)
        nel[n] = int(ne)

    shape = {n: T[n]["shape"] for n in T}
    for n in T:
        add_t(n, np.prod(shape[n]))
    for n in outs:
        add_t(n + "_nhwc", np.prod(shape[n]))
    if f32_io:                         # (--f32-io) fp32 NCHW image in, fp32 dequantised heads out, both timed in the plan
        add_t(xin + "_f32", np.prod(shape[xin]))
        for n in outs:
            add_t(n + "_f32", np.prod(shape[n]))
    tid = {n: i for i, n in enumerate(names)}
    nhwc = lambda n: n + "_nhwc" if n in outs else n   # noqa: E731  the NHWC buffer of an IR tensor

    def chw(n):
        s = shape[n]
        return (s[1], s[2], s[3]) if len(s) == 4 else None

    blob, cblob = P.Blob(), P.Blob()
    wmeta = {}

    def wofs(arr):
        off = blob.add(arr)
        wmeta[off] = int(arr.size)
        return off

    recs = []

    def emit(name, kind, ins, outs_, w=(), ip=(), fp=()):
        wv = list(w) + [-1] * (P.NW - len(w))
        ipv = list(ip) + [0] * (P.NIP - len(ip))
        for j in range(P.NW):
            if wv[j] >= 0:
                ipv[P.IP_WN + j] = wmeta[wv[j]]
        fpv = list(fp) + [0.0] * (P.NFP - len(fp))
        rec = [KID[kind], len(ins), len(outs_)] + [tid[t] for t in ins] + [-1] * (P.NIN - len(ins))
        rec += [tid[t] for t in outs_] + [-1] * (P.NOUT - len(outs_)) + wv + [int(x) for x in ipv]
        rec += [P._f64bits(x) for x in fpv]
        assert len(rec) == P.OPW
        recs.append((name, rec))

    if f32_io:                         # x = clamp(round_half_even(x_f32 / s_in), -127, 127), float32 (a21lib.quant_input)
        emit("input.quantize", "qin_s8", [xin + "_f32"], [xin], [], [nel[xin], -127, 127], [T[xin]["quant"]["scale"]])
    fused = set()
    # conv [-> silu] whose output only a catN reads (once): the conv writes its slice of the cat's buffer through the
    # cat's requantize table composed with its own (NHWC slice, or the NCHW graph output when the cat is one; a
    # graph-output cat is fused only when all its inputs are such convs)
    cat_skip, conv_tgt = collections.defaultdict(int), {}
    def conv_out(i):
        y = ops[i]["outputs"][0]
        rd = readers[y]
        if len(rd) == 1 and ops[rd[0]]["op"] == "silu_s8" and y not in outs:
            return ops[rd[0]]["outputs"][0], rd[0]
        return y, None
    prod = {o: i for i, op in enumerate(ops) for o in op["outputs"]}
    for ci, cop in enumerate(ops):
        if cop["op"] not in ("cat2_c1_s8", "cat3_c1_s8", "cat4_c1_s8"):
            continue
        cand = {}
        for j, t in enumerate(cop["inputs"]):
            pi = prod.get(t)
            if pi is None or cop["inputs"].count(t) != 1 or t in outs:
                continue
            src = ops[pi]
            if src["op"] == "silu_s8":
                pi = prod.get(src["inputs"][0])
                if pi is None or ops[pi]["op"] not in ("conv2d_s8", "conv2d_s8_pc") or conv_out(pi)[0] != t:
                    continue
            elif src["op"] not in ("conv2d_s8", "conv2d_s8_pc") or conv_out(pi)[0] != t:
                continue
            if readers[t] != [ci]:
                continue
            cand[j] = pi
        is_out = cop["outputs"][0] in outs
        if is_out and len(cand) != len(cop["inputs"]):
            continue
        q, sh = cop["quant"], cop["shape"]
        for j, pi in cand.items():
            t = lut_requant(q["scales_in"][j], q["scale_out"], q["activation_min"], q["activation_max"])
            conv_tgt[pi] = (cop["outputs"][0], sum(sh["C_inputs"][:j]), sum(sh["C_inputs"]), t, 1 if is_out else 0)
            cat_skip[ci] |= 1 << j
    direct_out = {ops[ci]["outputs"][0] for ci in cat_skip if ops[ci]["outputs"][0] in outs}
    # chunk2_c1 outputs are channel-slice views of their input: readers take (base, channel offset, pixel stride)
    view = {}
    for op in ops:
        if op["op"] == "chunk2_c1":
            sh = op["shape"]
            for j, o in enumerate(op["outputs"]):
                view[o] = (op["inputs"][0], j * sh["c_each"], sh["C"])
    def rd(t, C):
        """(NHWC tensor, channel offset, pixel stride) of a read of IR tensor t with C channels"""
        return view[t] if t in view else (nhwc(t), 0, C)
    for i, op in enumerate(ops):
        if i in fused:
            continue
        k, sh, q = op["op"], op.get("shape", {}), op.get("quant") or {}
        if k in ("conv2d_s8", "conv2d_s8_pc"):
            assert q.get("input_offset", 0) == 0 and q.get("filter_offset", 0) == 0, op["name"]
            assert sh.get("N", 1) == 1 and sh.get("DH", 1) == 1 and sh.get("DW", 1) == 1, op["name"]
            OC, IC, KH, KW = sh["OC"], sh["IC"], sh["KH"], sh["KW"]
            wq = W[op["weight"]].reshape(OC, IC, KH, KW).transpose(0, 2, 3, 1).astype(np.int8)   # [OC][KH][KW][IC]
            bq = W[op["bias"]].astype(np.int32) if op.get("bias") else np.zeros(OC, np.int32)
            if "output_multiplier_per_oc_key" in q:
                mul = W[q["output_multiplier_per_oc_key"]].astype(np.int32)
                sft = W[q["output_shift_per_oc_key"]].astype(np.int32)
            else:
                mul = np.full(OC, q["output_multiplier"], np.int32)
                sft = np.full(OC, q["output_shift"], np.int32)
            y, si = conv_out(i)
            lut = None
            if si is not None:
                lut = lut_silu(ops[si]["quant"])
                fused.add(si)
            ldo, ooff, nchw_out, yt = OC, 0, 0, nhwc(y)
            if i in conv_tgt:
                yc, ooff, ldo, ct, nchw_out = conv_tgt[i]
                lut = ct if lut is None else compose(lut, ct)
                yt = yc if nchw_out else nhwc(yc)
            if lut is not None and np.array_equal(lut, V):
                lut = None
            x, xoff, ldx = rd(op["inputs"][0], IC)
            nchw_in = 1 if x == xin else 0
            w = [wofs(wq), wofs(bq), wofs(mul), wofs(sft)] + ([wofs(lut)] if lut is not None else [])
            ip = [IC, sh["IH"], sh["IW"], OC, sh["OH"], sh["OW"], KH, KW, sh["SH"], sh["SW"], sh["PH"], sh["PW"],
                  q["activation_min"], q["activation_max"], q.get("output_offset", 0), ldo, ooff, ldx, xoff, nchw_in,
                  nchw_out]
            emit(op["name"], "conv_s8", [x], [yt], w, ip)
        elif k == "silu_s8":
            n_ = op["inputs"][0]
            c, h, w_ = chw(n_) or (1, 1, sh["n"])
            xb, xo, xl = rd(n_, c)
            emit(op["name"], "map_s8", [xb], [nhwc(op["outputs"][0])], [wofs(lut_silu(q))], [h * w_, c, xl, xo, c, 0])
        elif k == "chunk2_c1":
            continue                               # views (rd)
        elif k in ("cat2_c1_s8", "cat3_c1_s8", "cat4_c1_s8"):
            H, Wd, Cs = sh["H"], sh["W"], sh["C_inputs"]
            assert len(Cs) <= 4
            w, skip = [], cat_skip.get(i, 0)
            if skip == (1 << len(Cs)) - 1:
                continue                           # every input written in place by its conv
            for j, s_in in enumerate(q["scales_in"]):
                t = lut_requant(s_in, q["scale_out"], q["activation_min"], q["activation_max"])
                w.append(-1 if np.array_equal(t, V) or skip >> j & 1 else wofs(t))
            src = [rd(t, c) for t, c in zip(op["inputs"], Cs)]
            emit(op["name"], "cat_s8", [b for b, _, _ in src], [nhwc(op["outputs"][0])], w,
                 [len(Cs), H * Wd] + list(Cs) + [0] * (4 - len(Cs)) + [skip] + [l for _, _, l in src]
                 + [0] * (4 - len(Cs)) + [o for _, o, _ in src] + [0] * (4 - len(Cs)))
        elif k == "add_s8":
            a, b = op["inputs"]
            assert nel[a] == nel[b] == sh["n"], op["name"]
            c, h, w_ = chw(op["outputs"][0])
            (ab, ao, al), (bb, bo, bl) = rd(a, c), rd(b, c)
            emit(op["name"], "add_s8", [ab, bb], [nhwc(op["outputs"][0])], [wofs(tab_add(q))],
                 [h * w_, q["activation_min"], q["activation_max"], int(C_FLOAT), c, al, ao, bl, bo],
                 [q["scale_a"], q["scale_b"], q["scale_out"]])
        elif k == "maxpool2d_s8":
            assert sh.get("N", 1) == 1 and sh.get("DH", 1) == 1 and sh.get("DW", 1) == 1
            emit(op["name"], "maxpool_s8", [nhwc(op["inputs"][0])], [nhwc(op["outputs"][0])], [],
                 [sh["C"], sh["IH"], sh["IW"], sh["OH"], sh["OW"], sh["KH"], sh["KW"], sh["SH"], sh["SW"], sh["PH"],
                  sh["PW"]])
        elif k == "upsample_nearest_s8":
            emit(op["name"], "ups_s8", [nhwc(op["inputs"][0])], [nhwc(op["outputs"][0])], [],
                 [sh["C"], sh["IH"], sh["IW"], sh["scale"]])
        else:
            raise SystemExit(f"s8_pack: op {k} ({op['name']}) not lowered")
    for n in outs:                     # NHWC -> NCHW: out[c][hw] = in[hw][c]
        if n in direct_out:
            continue
        c, h, w_ = chw(n)
        emit(n + ".nchw", "strided_copy", [n + "_nhwc"], [n], [], [0, 1, 1, 1, c, h * w_, 1, 0, 0, 0, 1, c, 0])
    if f32_io:                         # y = float32(q) * scale (a21lib.deq)
        for n in outs:
            emit(n + ".dequantize", "dq_s8", [n], [n + "_f32"], [], [nel[n]], [T[n]["quant"]["scale"]])
    trec = [[0 if n.endswith("_f32") else 1, 0, nel[n], 0, 0] for n in names]
    words = [P.MAGIC, len(trec), len(recs), 1, len(outs), blob.size, cblob.size]
    for r in trec:
        words += r
    words += [tid[xin + "_f32" if f32_io else xin]] + [tid[n + "_f32" if f32_io else n] for n in outs]
    for _, r in recs:
        words += r
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.asarray(words, dtype=np.int64).tofile(out + ".plan")
    for b, ext in ((blob, ".wblob"), (cblob, ".cblob")):
        with open(out + ext, "wb") as f:
            for p in b.parts:
                f.write(p)
    io = np.load(d / "io.npz")
    if f32_io:                         # fp32 image (e.g. the default plan's in.bin); golden = the host mb-interp reference run
        np.fromfile(f32_in, np.float32).tofile(out + ".in.bin")
    else:
        io["input"].astype(np.int8).tofile(out + ".in.bin")
        io["output"].astype(np.int8).tofile(out + ".golden.bin")
    meta = {"ir": str(d), "tensors": names, "ops": [n for n, _ in recs], "op_kinds": [KINDS[r[0]] for _, r in recs],
            "inputs": [xin], "outputs": outs, "c_float": C_FLOAT, "path": "static int8 per-tensor (k3_m5 s8)"}
    Path(out + ".names.json").write_text(json.dumps(meta))
    return {"ops": len(recs), "tensors": len(trec), "wblob_kb": blob.size / 1e3,
            "kinds": dict(collections.Counter(KINDS[r[0]] for _, r in recs))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ir_dir")
    ap.add_argument("out")
    ap.add_argument("--f32-io", default=None, metavar="F32_INPUT.bin",
                    help="fp32 NCHW input + on-plan quantize, fp32 dequantised outputs (golden: host mb-interp run)")
    a = ap.parse_args()
    print(json.dumps(pack(a.ir_dir, a.out, bool(a.f32_io), a.f32_io)))
