#!/usr/bin/env python3
"""Fold `cat2_c1_s8(upsample_nearest_s8(a), s)` into the producers' write addressing.

  fuse_upcat.py IN.json OUT.json [--report]

racing-opt (2026-11-12). Runs AFTER assign_layouts (every tensor involved must be
nhwc). For a channel concat c = cat(up(a), s) whose inputs come straight from
convolutions, the concat and the upsample stop being ops:

  * the producer of `s` writes its output directly into c's channel slice
    [C0, C0+C1) (pixel stride C_total), and every other consumer of `s` reads it
    from there (input pixel stride C_total);
  * the producer of `a` writes each output pixel 2x2 times into c's slice
    [0, C0) (nearest upsample in the store addressing);
  * cat's per-input requantize -- the reference is float32
    clamp(roundf(v*s_in/s_out)) -- is replaced by an INTEGER second requantize
    (Q0.31 multiplier + rounding shift, the same arithmetic as every conv tail),
    found here by search and accepted only if it reproduces the float reference
    for EVERY input byte the producer can emit. If no exact pair exists the
    pattern is left alone. An input whose reference map is the identity needs
    no second requantize at all.

Fused convs become `conv2d_s8_pc_x` (signature = conv2d_s8_pc + in/out pixel
strides, upsample factor, optional second requantize). The model output is
unchanged byte for byte, so io.npz's golden still applies.
"""
import argparse, copy, json, os, sys
import numpy as np


def _cat_map(s_in, s_out, lo, hi, vmin, vmax):
    v = np.arange(vmin, vmax + 1, dtype=np.int32)
    f = v.astype(np.float32) * np.float32(s_in)
    # C roundf: half away from zero, on the float32 quotient
    quo = (f / np.float32(s_out)).astype(np.float32)
    q = np.where(quo >= 0, np.floor(quo.astype(np.float64) + 0.5), np.ceil(quo.astype(np.float64) - 0.5))
    q = np.clip(q, lo, hi).astype(np.int32)
    return v, q


def _int_requant(v, m, sh):
    p = (v.astype(np.int64) * m + (1 << 30)) >> 31
    if sh > 0:
        p = (p + (1 << (sh - 1))) >> sh
    return p


def find_rq2(s_in, s_out, lo, hi, vmin, vmax):
    """(identity, mult, shift) or None. identity -> no second requantize needed."""
    v, q = _cat_map(s_in, s_out, lo, hi, vmin, vmax)
    if np.array_equal(v, q):
        return True, 0, 0
    r = float(s_in) / float(s_out)
    for sh in range(0, 31):
        m0 = int(round(r * 2.0 ** (31 + sh)))
        if m0 >= 2 ** 31:
            break
        if m0 < 2 ** 29:
            continue
        for dm in range(-64, 65):
            m = m0 + dm
            if not (0 < m < 2 ** 31):
                continue
            got = np.clip(_int_requant(v, m, sh), lo, hi)
            if np.array_equal(got, q):
                return False, m, sh
    return None


def _to_x(o):
    if o["op"] == "conv2d_s8_pc":
        o["op"] = "conv2d_s8_pc_x"
        q = o["quant"]
        q.setdefault("in_pstride", o["shape"]["IC"]); q.setdefault("in_coff", 0)
        q.setdefault("out_pstride", o["shape"]["OC"]); q.setdefault("out_coff", 0)
        q.setdefault("up", 1); q.setdefault("rq2", 0)
        q.setdefault("rq2_mult", 0); q.setdefault("rq2_shift", 0)
        q.setdefault("rq2_min", -128); q.setdefault("rq2_max", 127)


def fuse(g):
    g = copy.deepcopy(g)
    ops = g["ops"]
    tensors = g.get("tensors", {})
    prod = {}
    cons = {}
    for o in ops:
        for t in o.get("outputs") or []:
            prod[t] = o
        for t in o.get("inputs") or []:
            cons.setdefault(t, []).append(o)
    removed = set()
    log = []

    def conv_like(o):
        return o is not None and o["op"] in ("conv2d_s8_pc", "conv2d_s8_pc_x")

    def to_x(o):
        if o["op"] == "conv2d_s8_pc":
            o["op"] = "conv2d_s8_pc_x"
            q = o["quant"]
            q.setdefault("in_pstride", o["shape"]["IC"]); q.setdefault("in_coff", 0)
            q.setdefault("out_pstride", o["shape"]["OC"]); q.setdefault("out_coff", 0)
            q.setdefault("up", 1); q.setdefault("rq2", 0)
            q.setdefault("rq2_mult", 0); q.setdefault("rq2_shift", 0)
            q.setdefault("rq2_min", -128); q.setdefault("rq2_max", 127)

    for c in [o for o in ops if o["op"] in ("cat2_c1_s8", "cat2_c1_s8_copy")]:
        u_t, s_t = c["inputs"]
        U = prod.get(u_t)
        if U is None or U["op"] != "upsample_nearest_s8" or U["shape"].get("scale") != 2:
            log.append(f"{c['name']}: input 0 is not a 2x upsample; skipped"); continue
        a_t = U["inputs"][0]
        Pa, Ps = prod.get(a_t), prod.get(s_t)
        if not (conv_like(Pa) and conv_like(Ps)):
            log.append(f"{c['name']}: producers are not convs; skipped"); continue
        if len(cons.get(a_t, [])) != 1 or len(cons.get(u_t, [])) != 1:
            log.append(f"{c['name']}: upsample input/output has other consumers; skipped"); continue
        s_cons = [o for o in cons.get(s_t, []) if o is not c]
        if any(not conv_like(o) for o in s_cons):
            log.append(f"{c['name']}: skip tensor has a non-conv consumer; skipped"); continue
        if any(t.get("layout") != "nhwc" for t in (tensors.get(x, {}) for x in (u_t, s_t, a_t, c["outputs"][0]))):
            log.append(f"{c['name']}: tensors not nhwc (run assign_layouts first); skipped"); continue
        if s_t in (g["output"].get("tensors") or []) or a_t in (g["output"].get("tensors") or []):
            log.append(f"{c['name']}: a fused tensor is a model output; skipped"); continue
        q = c["quant"]; C0, C1 = c["shape"]["C_inputs"]; CT = c["shape"]["C_total"]
        rqs = []
        for i, P in enumerate((Pa, Ps)):
            r = find_rq2(q["scales_in"][i], q["scale_out"], q["activation_min"], q["activation_max"],
                         P["quant"]["activation_min"], P["quant"]["activation_max"])
            rqs.append(r)
        if rqs[0] is None or rqs[1] is None or not rqs[1][0]:
            log.append(f"{c['name']}: no exact integer requant (or skip input not identity) {rqs}; skipped")
            continue
        c_t = c["outputs"][0]
        # producer of a: write upsampled into c[:, :, :, 0:C0]
        to_x(Pa); qa = Pa["quant"]
        Pa["outputs"] = [c_t]; qa.update(out_pstride=CT, out_coff=0, up=2)
        if not rqs[0][0]:
            qa.update(rq2=1, rq2_mult=rqs[0][1], rq2_shift=rqs[0][2],
                      rq2_min=q["activation_min"], rq2_max=q["activation_max"])
        # producer of s: write into c[:, :, :, C0:CT]
        to_x(Ps); qs = Ps["quant"]
        Ps["outputs"] = [c_t]; qs.update(out_pstride=CT, out_coff=C0)
        for o in s_cons:
            to_x(o)
            o["inputs"] = [c_t if t == s_t else t for t in o["inputs"]]
            o["quant"].update(in_pstride=CT, in_coff=C0)
        removed.add(id(U)); removed.add(id(c))
        log.append(f"{c['name']}: fused (up {U['name']} folded into {Pa['name']} "
                   f"rq2={'none' if rqs[0][0] else rqs[0][1:]}, {Ps['name']} writes slice {C0}:{CT}, "
                   f"{[o['name'] for o in s_cons]} read it)")
    new_ops = [o for o in ops if id(o) not in removed]
    # renumber + depends_on from dataflow (a tensor may now have two producers)
    old2new = {}
    nxt = 0
    for o in new_ops:
        if o.get("dispatch_id") is None:
            continue
        old2new[o["dispatch_id"]] = nxt
        o["dispatch_id"] = nxt; nxt += 1
    producers = {}
    for o in new_ops:
        if o.get("dispatch_id") is None:
            continue
        for t in o.get("outputs") or []:
            producers.setdefault(t, []).append(o["dispatch_id"])
    for o in new_ops:
        if o.get("dispatch_id") is None:
            continue
        deps = set()
        for t in o.get("inputs") or []:
            for p in producers.get(t, []):
                if p < o["dispatch_id"]:
                    deps.add(p)
        o["depends_on"] = sorted(deps)
    g["ops"] = new_ops
    if isinstance(g.get("dispatches"), list):
        g["dispatches"] = [o["dispatch_id"] for o in new_ops if o.get("dispatch_id") is not None]
    g.setdefault("_rewrite", []).append({"pass": "fuse_upcat", "log": log})
    return g, log


def int_cat(g):
    """Replace every remaining cat2_c1_s8 (float32 per-input requant in the
    reference) by cat2_c1_s8_i, whose per-input requant is an exact integer
    (mult, shift) pair -- or a copy when the map is the identity -- verified
    against the float reference for every input byte. NCHW-contiguous inputs
    (the planner's 2-D cat; 4-D cats are folded by fuse())."""
    log = []
    for o in g["ops"]:
        if o["op"] != "cat2_c1_s8":
            continue
        q = o["quant"]; rq = []
        for i, s_in in enumerate(q["scales_in"]):
            r = find_rq2(s_in, q["scale_out"], q["activation_min"], q["activation_max"], -128, 127)
            rq.append(r)
        if any(r is None for r in rq):
            log.append(f"{o['name']}: no exact integer requant {rq}; left as float cat"); continue
        if any(len(g["tensors"].get(t, {}).get("shape", [])) == 4 and g["tensors"][t].get("layout") == "nhwc"
               and g["tensors"][t]["shape"][2] * g["tensors"][t]["shape"][3] > 1 for t in o["inputs"]):
            log.append(f"{o['name']}: NHWC 4-D cat, not handled by int_cat"); continue
        o["op"] = "cat2_c1_s8_i"
        q["rq"] = [[int(r[0]), int(r[1]), int(r[2])] for r in rq]
        log.append(f"{o['name']}: integer cat {q['rq']}")
    return g, log


def s2d_first(g, w):
    """relayout(C=1 model input) -> stride-2 KxK conv  ==>  pad_s2d_s8 -> stride-1
    ceil(K/2) conv over 4 channels, weights re-laid out here (zero taps where
    2*kh'+dy >= K). Same products, same sums: bit-identical output. Raises the
    first layer's Gemmini K utilisation (IC 1 -> 4) and removes its stride."""
    log = []
    prod = {t: o for o in g["ops"] for t in (o.get("outputs") or [])}
    cons = {}
    for o in g["ops"]:
        for t in o.get("inputs") or []:
            cons.setdefault(t, []).append(o)
    for r in [o for o in g["ops"] if o["op"] == "nchw_to_nhwc_s8"]:
        src, dst = r["inputs"][0], r["outputs"][0]
        sh = g["tensors"][src]["shape"]
        cs = cons.get(dst, [])
        if sh[1] != 1 or sh[0] != 1 or len(cs) != 1 or cs[0]["op"] not in ("conv2d_s8_pc", "conv2d_s8_pc_x"):
            continue
        c = cs[0]; q = c["quant"]; cs_ = c["shape"]
        if not (cs_["SH"] == cs_["SW"] == 2 and cs_["KH"] == cs_["KW"] and cs_["PH"] == cs_["PW"]
                and cs_["IC"] == 1 and q.get("in_pstride", 1) == 1 and q.get("in_coff", 0) == 0):
            continue
        K, P, H, W = cs_["KH"], cs_["PH"], cs_["IH"], cs_["IW"]
        OH, OW = cs_["OH"], cs_["OW"]
        K2 = (K + 1) // 2
        Hs, Ws = OH + K2 - 1, OW + K2 - 1
        wk = c["weight"]; wt = w[wk]
        OC = wt.shape[0]
        w2 = np.zeros((OC, 4, K2, K2), dtype=wt.dtype)
        for kh in range(K2):
            for kw in range(K2):
                for dy in range(2):
                    for dx in range(2):
                        a, b = 2 * kh + dy, 2 * kw + dx
                        if a < K and b < K:
                            w2[:, dy * 2 + dx, kh, kw] = wt[:, 0, a, b]
        nk = wk + ".s2d"
        w[nk] = w2
        t_new = dst + ".s2d"
        g["tensors"][t_new] = dict(g["tensors"][dst]); g["tensors"][t_new]["shape"] = [1, 4, Hs, Ws]
        g["tensors"][t_new]["layout"] = "nhwc"
        r["op"] = "pad_s2d_s8"; r["outputs"] = [t_new]
        r["shape"] = {"N": 1, "H": H, "W": W, "P": P, "Hs": Hs, "Ws": Ws}
        c["inputs"] = [t_new]; c["weight"] = nk
        c["shape"] = dict(cs_, IC=4, IH=Hs, IW=Ws, KH=K2, KW=K2, SH=1, SW=1, PH=0, PW=0,
                          MACS=cs_["N"] * cs_["OC"] * OH * OW * cs_["IC"] * K * K)
        if "in_pstride" in q:
            q["in_pstride"] = 4
        log.append(f"{c['name']}: {K}x{K}/s2 over C=1 -> {K2}x{K2}/s1 over 4ch s2d ({Hs}x{Ws})")
    return g, log


def merge_heads(g, w):
    """Two (or more) convs that read the same tensor with the same geometry and whose
    outputs only feed nhwc_to_nchw_s8 model-output relayouts become ONE conv with the
    output channels concatenated (weights, bias and the per-channel multiplier/shift
    arrays concatenated at compile time -- per-channel requant makes this exact), and
    the relayouts become channel-slice relayouts (nhwc_to_nchw_slice_s8). One Gemmini
    pass with J = sum(OC) instead of several narrow ones."""
    log = []
    cons = {}
    for o in g["ops"]:
        for t in o.get("inputs") or []:
            cons.setdefault(t, []).append(o)
    groups = {}
    for o in g["ops"]:
        if o["op"] != "conv2d_s8_pc":
            continue
        out = o["outputs"][0]
        cs = cons.get(out, [])
        if len(cs) != 1 or cs[0]["op"] != "nhwc_to_nchw_s8":
            continue
        sh = o["shape"]; q = o["quant"]
        key = (o["inputs"][0],) + tuple(sh[k] for k in ("N", "IC", "IH", "IW", "KH", "KW", "SH", "SW", "PH", "PW")) \
              + tuple(q[k] for k in ("input_offset", "filter_offset", "output_offset", "activation_min", "activation_max"))
        groups.setdefault(key, []).append((o, cs[0]))
    removed = set()
    for key, mem in groups.items():
        if len(mem) < 2 or any(o.get("bias") is None for o, _ in mem):
            continue
        first = mem[0][0]
        ocs = [o["shape"]["OC"] for o, _ in mem]
        hws = [(o["shape"]["OH"], o["shape"]["OW"]) for o, _ in mem]
        name = "_".join(o["name"].replace(".", "_") for o, _ in mem)
        wk = "merged." + name
        def cat(keyf):
            return np.concatenate([w[keyf(o)] for o, _ in mem], axis=0)
        w[wk + ".weight_q"] = cat(lambda o: o["weight"])
        w[wk + ".bias_q"] = cat(lambda o: o["bias"])
        w[wk + ".output_multiplier_per_oc"] = cat(lambda o: o["quant"]["output_multiplier_per_oc_key"])
        w[wk + ".output_shift_per_oc"] = cat(lambda o: o["quant"]["output_shift_per_oc_key"])
        OCt = sum(o["shape"]["OC"] for o, _ in mem)
        t_new = "merged_out." + name
        tm = dict(g["tensors"][first["outputs"][0]]); sh0 = list(tm["shape"]); sh0[1] = OCt
        tm["shape"] = sh0; tm["layout"] = "nhwc"; g["tensors"][t_new] = tm
        first["name"] = name
        first["weight"] = wk + ".weight_q"; first["bias"] = wk + ".bias_q"
        first["quant"]["output_multiplier_per_oc_key"] = wk + ".output_multiplier_per_oc"
        first["quant"]["output_shift_per_oc_key"] = wk + ".output_shift_per_oc"
        first["shape"] = dict(first["shape"], OC=OCt)
        first["outputs"] = [t_new]
        coff = 0
        for (o, r), C, (H, W_) in zip(mem, ocs, hws):
            r["op"] = "nhwc_to_nchw_slice_s8"; r["inputs"] = [t_new]
            r["shape"] = {"N": 1, "C_total": OCt, "coff": coff, "C": C, "H": H, "W": W_}
            coff += C
            if o is not first:
                removed.add(id(o))
        log.append(f"merged {name}: OC {OCt}")
    if removed:
        g["ops"] = [o for o in g["ops"] if id(o) not in removed]
        nxt = 0
        for o in g["ops"]:
            if o.get("dispatch_id") is None:
                continue
            o["dispatch_id"] = nxt; nxt += 1
        prods = {}
        for o in g["ops"]:
            for t in o.get("outputs") or []:
                prods.setdefault(t, []).append(o["dispatch_id"])
        for o in g["ops"]:
            if o.get("dispatch_id") is None:
                continue
            o["depends_on"] = sorted({p for t in (o.get("inputs") or []) for p in prods.get(t, [])
                                      if p < o["dispatch_id"]})
        if isinstance(g.get("dispatches"), list):
            g["dispatches"] = [o["dispatch_id"] for o in g["ops"] if o.get("dispatch_id") is not None]
    return g, log


def s2d_stride2(g, w):
    """Every remaining stride-2 KxK conv (K odd, IC multiple of 4 or any) becomes a
    stride-1 ceil(K/2) conv over the 2x2 space-to-depth view of its input (4*IC
    channels), weights re-laid out here (zero taps where 2*k'+d >= K); the kernel
    builds the s2d view when it stages the input (no im2col: a permutation of the
    input bytes). Puts stride-2 layers on the loop_ws matmul path."""
    log = []
    for o in g["ops"]:
        if o["op"] not in ("conv2d_s8_pc", "conv2d_s8_pc_x"):
            continue
        sh = o["shape"]
        if not (sh["SH"] == sh["SW"] == 2 and sh["KH"] == sh["KW"] and sh["KH"] % 2 == 1
                and sh["KH"] > 1 and sh["PH"] == sh["PW"] and sh["N"] == 1):
            continue
        if any(g["tensors"].get(t, {}).get("layout") != "nhwc" for t in o["inputs"] + o["outputs"]):
            continue
        q = o["quant"]
        if q.get("s2d"):
            continue
        if o["op"] == "conv2d_s8_pc":
            o["op"] = "conv2d_s8_pc_x"
            q.setdefault("in_pstride", sh["IC"]); q.setdefault("in_coff", 0)
            q.setdefault("out_pstride", sh["OC"]); q.setdefault("out_coff", 0)
            q.setdefault("up", 1); q.setdefault("rq2", 0)
            q.setdefault("rq2_mult", 0); q.setdefault("rq2_shift", 0)
            q.setdefault("rq2_min", -128); q.setdefault("rq2_max", 127)
        K, P, IC = sh["KH"], sh["PH"], sh["IC"]
        K2 = (K + 1) // 2
        Hs, Ws = sh["OH"] + K2 - 1, sh["OW"] + K2 - 1
        wt = w[o["weight"]]; OC = wt.shape[0]
        w2 = np.zeros((OC, 4 * IC, K2, K2), dtype=wt.dtype)
        for kh in range(K2):
            for kw in range(K2):
                for dy in range(2):
                    for dx in range(2):
                        a, b = 2 * kh + dy, 2 * kw + dx
                        if a < K and b < K:
                            qq = dy * 2 + dx
                            w2[:, qq * IC:(qq + 1) * IC, kh, kw] = wt[:, :, a, b]
        nk = o["weight"] + ".s2d"
        w[nk] = w2; o["weight"] = nk
        q.update(s2d=1, s2d_ih=sh["IH"], s2d_iw=sh["IW"], s2d_p=P)
        o["shape"] = dict(sh, IC=4 * IC, IH=Hs, IW=Ws, KH=K2, KW=K2, SH=1, SW=1, PH=0, PW=0,
                          MACS=sh["N"] * sh["OC"] * sh["OH"] * sh["OW"] * IC * K * K)
        log.append(f"{o['name']}: {K}x{K}/s2 IC={IC} -> {K2}x{K2}/s1 IC={4*IC} on its s2d view")
    return g, log


def assign_geometry(g, w=None):
    """racing-opt round 2: buffer geometry for the gemmini_rvv conv kernels.

    * Zero-ring ("halo") activations: an NHWC intermediate whose producers and consumers
      are all conv2d_s8_pc_x gets one zero pixel of border on every side, allocated at
      compile time (tensor shape -> [1, C, H+3, W+2]: +2 border rows/cols and one slack
      row for the matmul path's over-read). Producers write the interior; buffers are .bss
      and the border is never written (the native store's virtual columns that land on it
      are re-zeroed by the producer), so path B reads 3x3 / pad-1 inputs IN PLACE: no
      per-layer pad copy.
    * Every conv becomes conv2d_s8_pc_x and gets in_pitch / out_pitch / in_halo, with the
      border origin folded into in_coff / out_coff (the kernel gets a pointer to logical
      pixel (0,0) of its slice).
    * pad_s2d_s8 outputs get the pitch their consumer's virtual rows need (so a native
      store can write the consumer's output buffer directly).
    * Ops with quant.gem_scale (opt/make_native_ir.py) get gem_scale_bits (the float32)."""
    import struct
    log = []
    ops = g["ops"]; T = g["tensors"]
    prods, cons = {}, {}
    for o in ops:
        for t in o.get("outputs") or []:
            prods.setdefault(t, []).append(o)
        for t in o.get("inputs") or []:
            cons.setdefault(t, []).append(o)
    for o in ops:
        if o["op"] == "conv2d_s8_pc":
            _to_x(o)
    io = set(g["input"].get("tensors") or [g["input"].get("tensor")]) | \
         set(g["output"].get("tensors") or [g["output"].get("tensor")])
    geo = {}   # tensor -> (pitch_px, origin_px)
    for t, meta in T.items():
        sh = meta.get("shape") or []
        if len(sh) != 4 or meta.get("layout") != "nhwc" or t in io:
            continue
        ps, cs = prods.get(t, []), cons.get(t, [])
        if not ps or not cs or any(o["op"] != "conv2d_s8_pc_x" for o in ps + cs):
            continue
        if any(c["shape"]["PH"] > 1 or c["shape"]["PW"] > 1 for c in cs):
            continue
        H, W = sh[2], sh[3]
        meta["halo"] = 1
        meta["logical_shape"] = list(sh)
        meta["shape"] = [1, sh[1], H + 3, W + 2]
        geo[t] = (W + 2, W + 3)
        log.append(f"zero ring: {t} {sh[1]}x{H}x{W} -> buffer {H + 3}x{W + 2}")
    for o in ops:
        if o["op"] != "pad_s2d_s8":
            continue
        t = o["outputs"][0]; c = cons[t][0]
        need = c["shape"]["OW"] + 2
        if need > o["shape"]["Ws"]:
            o["shape"]["Ws"] = need
        T[t]["shape"] = [1, 4, o["shape"]["Hs"] + 1, o["shape"]["Ws"]]
        geo[t] = (o["shape"]["Ws"], 0)
        log.append(f"pad_s2d {t}: pitch {o['shape']['Ws']}")
    for o in ops:
        if o["op"] != "conv2d_s8_pc_x":
            continue
        q = o["quant"]; sh = o["shape"]
        ti, to = o["inputs"][0], o["outputs"][0]
        Ci = T[ti]["shape"][1]; Co = T[to]["shape"][1]
        pi, oi = geo.get(ti, ((T[ti].get("logical_shape") or T[ti]["shape"])[3], 0))
        po, oo = geo.get(to, ((T[to].get("logical_shape") or T[to]["shape"])[3], 0))
        q["in_pitch"] = pi; q["in_halo"] = int(T[ti].get("halo", 0))
        q["in_coff"] = q.get("in_coff", 0) + oi * Ci
        q["out_pitch"] = po
        q["out_coff"] = q.get("out_coff", 0) + oo * Co
        if (w is not None and q.get("s2d") == 1 and "gem_scale" in q and sh["KH"] == sh["KW"] == 2
                and q["in_halo"] and q.get("s2d_p", 0) <= 1 and q.get("in_pstride") == sh["IC"] // 4):
            # native s2d conv over an unsliced zero-ring source: the kernel reads the s2d view
            # straight from the source rows, K chunk per (kh, dy) = (kw, dx, c), 4C contiguous
            # bytes; store the weights in that order (s2d = 2), stored as a (OC, 4C, KH, KW')
            # tensor with KW' = dy and IC' = kw*2C + dx*C + c, so the HWIO flattening is direct
            w2 = w[o["weight"]]; C = sh["IC"] // 4
            w3 = np.zeros_like(w2)
            for kh in range(2):
                for kw in range(2):
                    for dy in range(2):
                        for dx in range(2):
                            w3[:, kw * 2 * C + dx * C:kw * 2 * C + (dx + 1) * C, kh, dy] = \
                                w2[:, (dy * 2 + dx) * C:(dy * 2 + dx + 1) * C, kh, kw]
            nk = o["weight"] + ".d"
            w[nk] = w3; o["weight"] = nk; q["s2d"] = 2
            log.append(f"{o['name']}: s2d direct read (weights in (kh, dy, kw, dx, c) order)")
        if "gem_scale" in q:
            q["gem_scale_bits"] = struct.unpack("<i", struct.pack("<f", q["gem_scale"]))[0]
            q.setdefault("gem_relu", int(q["activation_min"] == 0))
    return g, log


def main():
    a = argparse.ArgumentParser()
    a.add_argument("inp"); a.add_argument("out")
    a.add_argument("--weights", default=None, help="weights.npz (rewritten in place by s2d_first)")
    a = a.parse_args()
    g = json.load(open(a.inp))
    log = []
    if a.weights:
        w = dict(np.load(a.weights))
        g, l0 = s2d_first(g, w); log += l0
        g, lm = merge_heads(g, w); log += lm
        if l0 or lm:
            np.savez(a.weights, **w)
    g2, log1 = fuse(g)
    log += log1
    if a.weights and os.environ.get("MB_S2D_STRIDE2", "1") == "1":
        g2, l3 = s2d_stride2(g2, w); log += l3
        if l3:
            np.savez(a.weights, **w)
    g2, log2 = int_cat(g2)
    log += log2
    if os.environ.get("MB_ZERO_RING", "1") == "1" and any(
            (t or {}).get("layout") == "nhwc" for t in g2.get("tensors", {}).values()):
        g2, l4 = assign_geometry(g2, w if a.weights else None); log += l4
        if a.weights and any("s2d direct" in l for l in l4):
            np.savez(a.weights, **w)
    for l in log:
        print("[fuse_upcat]", l)
    json.dump(g2, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
