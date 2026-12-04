"""NHWC activations for conv_as_linear IRs (int8_mixed and its mixed / fp16 builds).

int8_mixed.conv_as_linear lowers every conv to im2col (NCHW source) + linear ([OH*OW, OC] rows) + a strided_copy
back to NCHW. On a ResNet at 360x640 (ViPlanner) the transposes and the NCHW im2col's scattered reads are about
half of the K3 latency. This pass keeps conv outputs in their [H*W, C] row layout (NHWC) and lets the consumers
read it:

  * the `__nchw` strided_copy after a conv's linear is dropped (its output tensor becomes the linear's output);
  * im2col on an NHWC tensor gets shape["layout"] = "nhwc": it copies KH*KW contiguous IC-element runs and its
    columns come out in (kh, kw, ic) order; the conv's weight columns (and the quantize step's per-column
    SmoothQuant factors) are permuted to that order. int8 GEMMs accumulate in int32 and the per-row activation
    scale is a max over the row, so an int8 conv is bit-identical to the NCHW build; an fp32 / fp16 linear conv
    changes only its summation order;
  * elementwise ops (relu, add, and their _f16 kinds) on NHWC inputs stay NHWC; maxpool2d and cat2_c1 get
    shape["layout"] = "nhwc" (cat: channels interleave per pixel);
  * any other consumer, a graph output, or a mixed-layout elementwise op gets an explicit transpose back to NCHW
    (strided_copy); an NCHW input of an NHWC concat is transposed to NHWC.

    python nhwc_ir.py SRC_IR OUT_IR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpu_eval" / "harness"))

import os
NCHW_TO_NHWC = os.environ.get("NHWC_TRANSPOSE_IN", "1") == "1"   # NCHW-sourced KxK int8 convs
EW = {"relu", "add", "silu", "sigmoid", "tanh", "gelu", "ewise1", "mul"}   # elementwise, layout-agnostic (same element
# count, same layout on all inputs); silu / sigmoid / tanh / gelu / ewise1 / mul added for the CNN sweep networks (A9)


def _base(k: str) -> str:
    return k[:-4] if k.endswith("_f16") else k


def _copy(name, src, dst, rows, rs, inner, istride):
    return {"name": name, "op": "strided_copy", "inputs": [src], "outputs": [dst],
            "shape": {"off": 0, "d0": 1, "d1": 1, "d2": 1, "d3": 1, "d4": rows, "d5": inner,
                      "s0": 0, "s1": 0, "s2": 0, "s3": 0, "s4": rs, "s5": istride}, "hardware_target": "any"}


def nhwc(g: dict, w: dict) -> tuple[dict, dict, dict]:
    g = json.loads(json.dumps(g))
    w = dict(w)
    T = g["tensors"]
    lay: dict[str, tuple[int, int, int]] = {}          # NHWC tensor -> logical (C, H, W)
    ren: dict[str, str] = {}
    outs = set(g["output"].get("tensors") or [g["output"]["tensor"]])
    prod = {t: op for op in g["ops"] for t in op["outputs"]}
    cons: dict[str, list] = {}
    for op in g["ops"]:
        for t in op["inputs"]:
            cons.setdefault(t, []).append(op)
    perm_col: dict[str, tuple[int, int, int]] = {}      # im2col output -> (IC, KH, KW) of its new column order
    perm_q8: dict[str, tuple[int, int, int]] = {}
    new, cache = [], {}
    rep = {"dropped_nchw": 0, "im2col_nhwc": 0, "maxpool_nhwc": 0, "cat_nhwc": 0, "to_nchw": 0, "to_nhwc": 0,
           "permuted_weights": 0}

    def dt(t):
        return T[t].get("dtype", "f32")

    def to_nchw(t):
        if (t, "nchw") in cache:
            return cache[(t, "nchw")]
        C, H, W = lay[t]
        n = f"{t}__to_nchw"
        T[n] = {"shape": [1, C, H, W], "dtype": dt(t), "quant": None}
        new.append(_copy(n, t, n, C, 1, H * W, C))
        cache[(t, "nchw")] = n
        rep["to_nchw"] += 1
        return n

    def to_nhwc(t, C, H, W):
        if (t, "nhwc") in cache:
            return cache[(t, "nhwc")]
        n = f"{t}__to_nhwc"
        T[n] = {"shape": [H * W, C], "dtype": dt(t), "quant": None}
        new.append(_copy(n, t, n, H * W, 1, C, H * W))
        lay[n] = (C, H, W)
        cache[(t, "nhwc")] = n
        rep["to_nhwc"] += 1
        return n

    for op in g["ops"]:
        k = _base(op["op"])
        op["inputs"] = [ren.get(t, t) for t in op["inputs"]]
        sh = op.get("shape", {})
        ins = op["inputs"]
        # 1. the transpose after a conv-as-linear: drop it
        if (k == "strided_copy" and op["name"].endswith("__nchw") and ins[0] in prod
                and _base(prod[ins[0]]["op"]).startswith("linear") and op["outputs"][0] not in outs):
            y = op["outputs"][0]
            _, C, H, W = T[y]["shape"]
            assert sh["d4"] == C and sh["d5"] == H * W and sh["s5"] == C, op["name"]
            ren[y] = ins[0]
            lay[ins[0]] = (C, H, W)
            rep["dropped_nchw"] += 1
            continue
        if (k == "im2col" and ins[0] not in lay and NCHW_TO_NHWC and sh["KH"] * sh["KW"] > 1
                and sh.get("layout", "nchw") != "nhwc" and sh.get("N", 1) == 1
                and all(_base(c["op"]) == "quantize_rows_s8" for c in cons.get(op["outputs"][0], []))):
            # an int8 KxK conv on an NCHW tensor: one transpose to NHWC (1 / (KH KW) of the im2col's output)
            # lets it take the NHWC im2col (+ the fused quantize); bit-identical as for any NHWC conv
            ins[0] = op["inputs"][0] = to_nhwc(ins[0], sh["IC"], sh["IH"], sh["IW"])
        if k == "im2col" and ins[0] in lay:
            C, H, W = lay[ins[0]]
            assert (sh["IC"], sh["IH"], sh["IW"]) == (C, H, W), op["name"]
            sh["layout"] = "nhwc"
            perm_col[op["outputs"][0]] = (sh["IC"], sh["KH"], sh["KW"])
            rep["im2col_nhwc"] += 1
            new.append(op)
            continue
        if k == "quantize_rows_s8" and ins[0] in perm_col:
            IC, KH, KW = perm_col[ins[0]]
            if len(ins) > 1:                       # per-column SmoothQuant factors (a const tensor)
                ck = T[ins[1]].get("const")
                assert ck, op["name"]
                a = np.asarray(w[ck])
                nk = f"{ck}.nhwc"
                w[nk] = np.ascontiguousarray(a.reshape(IC, KH, KW).transpose(1, 2, 0).reshape(a.shape))
                nt = f"{ins[1]}__nhwc"
                T[nt] = dict(T[ins[1]], const=nk)
                op["inputs"] = [ins[0], nt] + ins[2:]
            perm_q8[op["outputs"][0]] = (IC, KH, KW)
            new.append(op)
            continue
        if k.startswith("linear") and (ins[0] in perm_q8 or ins[0] in perm_col):
            IC, KH, KW = perm_q8.get(ins[0]) or perm_col[ins[0]]
            a = np.asarray(w[op["weight"]])
            nk = f"{op['weight']}.nhwc"
            w[nk] = np.ascontiguousarray(a.reshape(a.shape[0], IC, KH, KW).transpose(0, 2, 3, 1).reshape(a.shape))
            op["weight"] = nk
            rep["permuted_weights"] += 1
            new.append(op)
            continue
        if k in EW:
            li = [t for t in ins if t in lay]
            if li and len(li) == len(ins) and len({lay[t] for t in li}) == 1:
                y = op["outputs"][0]
                C, H, W = lay[li[0]]
                lay[y] = (C, H, W)
                T[y]["shape"] = [H * W, C]
                new.append(op)
                continue
        if k == "maxpool2d" and ins[0] in lay:
            sh["layout"] = "nhwc"
            y = op["outputs"][0]
            lay[y] = (sh["C"], sh["OH"], sh["OW"])
            T[y]["shape"] = [sh["OH"] * sh["OW"], sh["C"]]
            rep["maxpool_nhwc"] += 1
            new.append(op)
            continue
        # (A9) catn of an NCHW channel concat (lower_cnn's cat{2,3,4}_c1, outer = N = 1, inner = H*W): per-pixel
        # concat of [H*W, c_i] rows (outer = H*W, inner = 1); NCHW inputs get one transpose
        if (k == "catn" and any(t in lay for t in ins) and sh.get("outer") == 1
                and all(lay[t][1] * lay[t][2] == sh["inner"] for t in ins if t in lay)):
            C0, H, W = lay[next(t for t in ins if t in lay)]
            cs = [sh[f"c{j}"] for j in range(sh["n_in"])]
            op["inputs"] = [t if t in lay else to_nhwc(t, c, H, W) for t, c in zip(ins, cs)]
            sh["outer"], sh["inner"] = H * W, 1
            y = op["outputs"][0]
            lay[y] = (sum(cs), H, W)
            T[y]["shape"] = [H * W, sum(cs)]
            rep["catn_nhwc"] = rep.get("catn_nhwc", 0) + 1
            new.append(op)
            continue
        # (A9) a channel slice (lower_cnn's chunk2_c1 views: offset and size multiples of H*W) of an NHWC tensor:
        # strided copy of the channel range out of the [H*W, C] rows
        if k == "view" and ins[0] in lay:
            C, H, W = lay[ins[0]]
            off, n = int(op.get("offset", 0)), int(sh.get("n", 0))
            if n and off % (H * W) == 0 and n % (H * W) == 0 and off + n <= C * H * W:
                c0, cn = off // (H * W), n // (H * W)
                y = op["outputs"][0]
                new.append({"name": op["name"], "op": "strided_copy", "inputs": [ins[0]], "outputs": [y],
                            "shape": {"off": c0, "d0": 1, "d1": 1, "d2": 1, "d3": 1, "d4": H * W, "d5": cn,
                                      "s0": 0, "s1": 0, "s2": 0, "s3": 0, "s4": C, "s5": 1}, "hardware_target": "any"})
                lay[y] = (cn, H, W)
                T[y]["shape"] = [H * W, cn]
                rep["chslice_nhwc"] = rep.get("chslice_nhwc", 0) + 1
                continue
        # (A9) nearest upsampling by an integer factor of an NHWC tensor: one strided copy (rows y, a, x, b, c)
        if k == "upsample_nearest" and "OH" not in sh and "scale" in sh:      # k1-newnets: scale-only shape (FastDepth's nn.Upsample)
            sh = dict(sh, OH=sh["IH"] * int(sh["scale"]), OW=sh["IW"] * int(sh["scale"]))
        if (k == "upsample_nearest" and ins[0] in lay and sh.get("N", 1) == 1
                and sh["OH"] % sh["IH"] == 0 and sh["OW"] % sh["IW"] == 0):
            C, H, W = lay[ins[0]]
            sy, sx = sh["OH"] // sh["IH"], sh["OW"] // sh["IW"]
            y = op["outputs"][0]
            new.append({"name": op["name"], "op": "strided_copy", "inputs": [ins[0]], "outputs": [y],
                        "shape": {"off": 0, "d0": 1, "d1": H, "d2": sy, "d3": W, "d4": sx, "d5": C,
                                  "s0": 0, "s1": W * C, "s2": 0, "s3": C, "s4": 0, "s5": 1}, "hardware_target": "any"})
            lay[y] = (C, sh["OH"], sh["OW"])
            T[y]["shape"] = [sh["OH"] * sh["OW"], C]
            rep["upsample_nhwc"] = rep.get("upsample_nhwc", 0) + 1
            continue
        if k == "cat2_c1" and any(t in lay for t in ins) and sh.get("N", 1) == 1:
            H, W = sh["H"], sh["W"]
            op["inputs"] = [t if t in lay else to_nhwc(t, c, H, W) for t, c in zip(ins, sh["C_inputs"])]
            sh["layout"] = "nhwc"
            y = op["outputs"][0]
            lay[y] = (sh["C_total"], H, W)
            T[y]["shape"] = [H * W, sh["C_total"]]
            rep["cat_nhwc"] += 1
            new.append(op)
            continue
        # anything else reads NCHW
        op["inputs"] = [to_nchw(t) if t in lay else t for t in ins]
        new.append(op)
    # graph outputs that ended up NHWC
    o = g["output"]
    names = o.get("tensors") or [o["tensor"]]
    fixed = [to_nchw(ren.get(t, t)) if ren.get(t, t) in lay else ren.get(t, t) for t in names]
    if o.get("tensors"):
        o["tensors"] = fixed
    else:
        o["tensor"] = fixed[0]
    g["ops"] = new
    pid = {}
    for i, op in enumerate(g["ops"]):
        op["dispatch_id"] = i
        op["depends_on"] = sorted({pid[t] for t in op["inputs"] if t in pid})
        for t in op["outputs"]:
            pid[t] = i
    g["k3_nhwc"] = rep
    return g, w, rep


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    from mbir import load_ir
    from modelblaster.pipeline import int8_mixed as M
    import f16_ir
    src, out = sys.argv[1], sys.argv[2]
    ir = load_ir(src)
    g, w, rep = nhwc(ir.graph, ir.weights)
    nir = M.as_ir(g, w)
    golden = dict(ir.input_tensors("cpu"))
    f16 = any(op["op"].endswith("_f16") for op in g["ops"])
    o = (f16_ir.walk if f16 else M.walk)(nir, golden)
    y = np.concatenate([o[t].reshape(-1).float().numpy() for t in nir.output_names()])
    ref = ir.golden_out.reshape(-1)
    rep["golden_max_abs_vs_src"] = float(np.abs(y - ref).max())
    f16_ir._save(g, w, out, np.load(Path(src, "io.npz"))["input"], ref)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
