#!/usr/bin/env python3
"""NCHW graph rewrite for the Saturn-only (rvv) racing back end.

  python -m modelblaster.pipeline.rvv_graph IN.json OUT.json

racing-opt-rvv (2026-11-13). The rvv target keeps activations NCHW: its small-OC
convolution vectorises over output pixels, which needs contiguous channel planes.
In NCHW a channel concat is plane placement, so:

  * every conv2d_s8_pc becomes conv2d_s8_pc_n (= conv2d_s8_pc + store-side
    nearest upsample `up`, + element offsets of its input / output pointers);
  * cat2_c1_s8_copy(upsample_nearest_s8(a, 2), s) whose inputs both come from
    convs (and whose upsampled input is a pure copy, i.e. the cat shares one
    scale) disappears: the producer of `a` writes its output 2x2-replicated into
    channel planes [0, C0) of the cat buffer, the producer of `s` writes planes
    [C0, CT), and every other consumer of `s` reads them there (pointer offset
    C0*H*W: the planes of s are contiguous inside the cat buffer, so the layout
    a consumer sees is unchanged).

Same arithmetic, same bytes: the model output (io.npz golden) is unchanged.
"""
import argparse, copy, json, sys
import numpy as np

PK = 6   # OC block of the rvv_plane kernel


def pack_weights(g, w):
    """Store every conv2d_s8_pc_n weight in the rvv_plane kernel's order at compile time:
    OC blocks of PK, per block [ic][kh][kw][PK] (tail block zero-padded). Encoded as an
    OIHW tensor of shape (PK, nblk*IC, KH, KW) so the backend's IHWOC packing of it is
    exactly that byte order; quant.wpk = PK tells the kernel (and the reference)."""
    log = []
    for o in g["ops"]:
        if o["op"] != "conv2d_s8_pc_n" or o["quant"].get("wpk"):
            continue
        wt = w[o["weight"]]
        OC, IC, KH, KW = wt.shape
        nb = (OC + PK - 1) // PK
        wp = np.zeros((nb * PK, IC, KH, KW), dtype=wt.dtype); wp[:OC] = wt
        w2 = wp.reshape(nb, PK, IC, KH, KW).transpose(1, 0, 2, 3, 4).reshape(PK, nb * IC, KH, KW)
        nk = o["weight"] + ".pk6"
        w[nk] = np.ascontiguousarray(w2); o["weight"] = nk; o["quant"]["wpk"] = PK
        log.append(f"{o['name']}: weights packed in OC blocks of {PK} ({nb} blocks)")
    return g, log


def _to_n(o):
    if o["op"] == "conv2d_s8_pc":
        o["op"] = "conv2d_s8_pc_n"
        q = o["quant"]
        q.setdefault("up", 1); q.setdefault("in_off", 0); q.setdefault("out_off", 0)


def rewrite(g):
    g = copy.deepcopy(g)
    ops = g["ops"]
    for o in ops:
        _to_n(o)
    prod, cons = {}, {}
    for o in ops:
        for t in o.get("outputs") or []:
            prod[t] = o
        for t in o.get("inputs") or []:
            cons.setdefault(t, []).append(o)
    outs = set(g["output"].get("tensors") or [g["output"].get("tensor")])
    removed, log = set(), []
    for c in [o for o in ops if o["op"] == "cat2_c1_s8_copy"]:
        u_t, s_t = c["inputs"]
        U = prod.get(u_t)
        if U is None or U["op"] != "upsample_nearest_s8" or U["shape"].get("scale") != 2:
            log.append(f"{c['name']}: input 0 is not a 2x upsample; kept"); continue
        a_t = U["inputs"][0]
        Pa, Ps = prod.get(a_t), prod.get(s_t)
        if not (Pa and Ps and Pa["op"] == "conv2d_s8_pc_n" and Ps["op"] == "conv2d_s8_pc_n"):
            log.append(f"{c['name']}: producers are not convs; kept"); continue
        if len(cons.get(a_t, [])) != 1 or len(cons.get(u_t, [])) != 1 or a_t in outs or s_t in outs:
            log.append(f"{c['name']}: other consumers / model output; kept"); continue
        s_cons = [o for o in cons.get(s_t, []) if o is not c]
        if any(o["op"] != "conv2d_s8_pc_n" for o in s_cons):
            log.append(f"{c['name']}: skip tensor has a non-conv consumer; kept"); continue
        if Pa["quant"]["up"] != 1 or Pa["quant"]["out_off"] or Ps["quant"]["out_off"]:
            log.append(f"{c['name']}: producer already redirected; kept"); continue
        C0, C1 = c["shape"]["C_inputs"]; H, W = c["shape"]["H"], c["shape"]["W"]
        c_t = c["outputs"][0]
        Pa["outputs"] = [c_t]; Pa["quant"]["up"] = 2
        Ps["outputs"] = [c_t]; Ps["quant"]["out_off"] = C0 * H * W
        for o in s_cons:
            o["inputs"] = [c_t if t == s_t else t for t in o["inputs"]]
            o["quant"]["in_off"] = C0 * H * W
        removed.add(id(U)); removed.add(id(c))
        log.append(f"{c['name']}: folded ({Pa['name']} writes up2 into planes 0:{C0}, "
                   f"{Ps['name']} writes planes {C0}:{C0 + C1}, {[o['name'] for o in s_cons]} read there)")
    new_ops = [o for o in ops if id(o) not in removed]
    nxt = 0
    for o in new_ops:
        if o.get("dispatch_id") is None:
            continue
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
        o["depends_on"] = sorted({p for t in (o.get("inputs") or []) for p in producers.get(t, [])
                                  if p < o["dispatch_id"]})
    g["ops"] = new_ops
    if isinstance(g.get("dispatches"), list):
        g["dispatches"] = [o["dispatch_id"] for o in new_ops if o.get("dispatch_id") is not None]
    g.setdefault("_rewrite", []).append({"pass": "rvv_graph", "log": log})
    return g, log


def main():
    a = argparse.ArgumentParser()
    a.add_argument("inp"); a.add_argument("out")
    a.add_argument("--weights", default=None, help="weights.npz, rewritten in place (packed conv weights)")
    a = a.parse_args()
    g, log = rewrite(json.load(open(a.inp)))
    if a.weights:
        w = dict(np.load(a.weights))
        g, l2 = pack_weights(g, w); log += l2
        if l2:
            np.savez(a.weights, **w)
    for l in log:
        print("[rvv_graph]", l)
    json.dump(g, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
