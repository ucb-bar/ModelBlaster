"""vq-ports: fp32 IR fix-ups between extract_graph and f16_ir's fused stage, for kinds the runtimes lack:

  * batchnorm2d right after a conv2d / conv2d_dw / conv2d_grouped (its sole reader) folds into the conv
    (W' = W s[oc], b' = b s + t, float64, stored fp32), as f16_ir.lower_cnn does for conv2d;
  * avgpool2d (the reference divides by KH KW: count_include_pad) -> conv2d_dw with weights 1 / (KH KW), no bias
    (sum(x / 9) instead of sum(x) / 9: rounding differences only);
  * log -> ewise1 opcode 2 (vq-lang-gd);
  * elu -> ewise1 opcode 20 (alpha in p0), relu6 -> ewise1 clamp 15 [0, 6], the generic lowering's forms;
  * conv2d with a stride above 2 and kernel != stride (SegFormer's 7x7 / 4 patch embedding; the HTP conv16 takes strides 1 / 2 only) ->
    im2col + linear + transpose back to NCHW (int8_mixed.conv_as_linear's form, value-preserving up to summation order);
  * conv2d whose HMX weight tiles exceed the HTP conv16 budget (3 MiB; MiDaS' 512 -> 512 3x3 convs) -> the same im2col form;
  * linear with one row and K > 16384 (the HTP fp16 linear's limit; the parkour encoder's 62400 -> 128 FC) -> split-K:
    linears over contiguous input views of <= 16384 columns (bias on the first) summed by adds (bounded: each partial
    sum is a stored tensor).

    python ir_fixups.py IN_DIR OUT_DIR      (graph.json + weights.npz + io.npz; the golden output is re-walked)
"""
from __future__ import annotations

import collections
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def fix(src: str, dst: str) -> dict:
    s, d = Path(src), Path(dst)
    g = json.loads((s / "graph.json").read_text())
    wz = np.load(s / "weights.npz")
    W = {k: wz[k] for k in wz.files}
    readers = collections.Counter(t for o in g["ops"] for t in o["inputs"])
    prod = {t: i for i, o in enumerate(g["ops"]) for t in o["outputs"]}
    outs = set(g["output"].get("tensors") or [g["output"]["tensor"]])
    ops, drop, n = [], set(), collections.Counter()
    for i, op in enumerate(g["ops"]):
        if i in drop:
            continue
        op = copy.deepcopy(op)
        k = op["op"]
        if k == "batchnorm2d":
            p = prod.get(op["inputs"][0])
            pc = ops[[j for j, o in enumerate(ops) if op["inputs"][0] in o["outputs"]][0]] if p is not None else None
            if (pc is not None and pc["op"] in ("conv2d", "conv2d_dw", "conv2d_grouped") and readers[op["inputs"][0]] == 1
                    and op["inputs"][0] not in outs):
                sc = np.asarray(W[op["weight"]], np.float64).reshape(-1)
                sf = np.asarray(W[op["bias"]], np.float64).reshape(-1)
                wt = np.asarray(W[pc["weight"]], np.float64)
                b = np.asarray(W[pc["bias"]], np.float64) if pc.get("bias") else np.zeros(wt.shape[0])
                wk, bk = pc["weight"] + ".bnfold", pc["weight"] + ".bnfold_bias"
                W[wk] = (wt * sc.reshape(-1, *([1] * (wt.ndim - 1)))).astype(np.float32)
                W[bk] = (b * sc + sf).astype(np.float32)
                pc.update(weight=wk, bias=bk, outputs=list(op["outputs"]))
                n["bn_folded"] += 1
                continue
        elif k == "avgpool2d":
            sh = op["shape"]
            C, KH, KW = sh["C"], sh["KH"], sh["KW"]
            wk = op["name"] + ".avgw"
            W[wk] = np.full((C, 1, KH, KW), 1.0 / (KH * KW), np.float32)
            op = {"name": op["name"], "op": "conv2d_dw", "inputs": op["inputs"], "outputs": op["outputs"], "weight": wk,
                  "bias": None, "shape": {"N": sh.get("N", 1), "C": C, "IH": sh["IH"], "IW": sh["IW"], "OH": sh["OH"],
                                          "OW": sh["OW"], "KH": KH, "KW": KW, "SH": sh["SH"], "SW": sh["SW"],
                                          "PH": sh.get("PH", 0), "PW": sh.get("PW", 0)}}
            n["avgpool_as_dw"] += 1
        elif k == "conv2d" and max(op["shape"].get("SH", 1), op["shape"].get("SW", 1)) > 2 and op["shape"].get("N", 1) == 1 \
                and (op["shape"]["KH"], op["shape"]["KW"]) != (op["shape"]["SH"], op["shape"]["SW"]) \
                or k == "conv2d" and op["shape"].get("N", 1) == 1 and op["shape"].get("G", 1) == 1 and op["shape"]["SH"] <= 2 \
                and (op["shape"]["IC"] * op["shape"]["KH"] * op["shape"]["KW"] + 1) * op["shape"]["OC"] * 2 > (3 << 20) \
                and op["shape"].get("G", 1) == 1:
            sh = op["shape"]
            IC, OC, KH, KW = sh["IC"], sh["OC"], sh["KH"], sh["KW"]
            OHW, KK = sh["OH"] * sh["OW"], IC * KH * KW
            nm, y = op["name"], op["outputs"][0]
            col, lin = f"{y}__col", f"{y}__lin"
            g["tensors"][col] = {"shape": [OHW, KK], "dtype": "f32", "quant": None}
            g["tensors"][lin] = {"shape": [OHW, OC], "dtype": "f32", "quant": None}
            wk = f"{op['weight']}.as_linear"
            W[wk] = np.ascontiguousarray(np.asarray(W[op["weight"]], np.float32).reshape(OC, KK))
            csh = {q: sh.get(q, 1 if q in ("DH", "DW") else 0) for q in
                   ("IC", "IH", "IW", "OH", "OW", "KH", "KW", "SH", "SW", "PH", "PW", "DH", "DW")}
            ops.append({"name": f"{nm}__im2col", "op": "im2col", "inputs": [op["inputs"][0]], "outputs": [col], "shape": csh})
            ops.append({"name": nm, "op": "linear", "inputs": [col], "outputs": [lin], "weight": wk, "bias": op.get("bias"),
                        "shape": {"M": OHW, "K": KK, "N": OC}})
            ops.append({"name": f"{nm}__nchw", "op": "strided_copy", "inputs": [lin], "outputs": [y],
                        "shape": {"off": 0, "d0": 1, "d1": 1, "d2": 1, "d3": 1, "d4": OC, "d5": OHW,
                                  "s0": 0, "s1": 0, "s2": 0, "s3": 0, "s4": 1, "s5": OC}})
            n["conv_s4_as_im2col_linear"] += 1
            continue
        elif k == "linear" and op["shape"]["K"] > 16384 and op["shape"]["M"] == 1:
            sh = op["shape"]
            K, N = sh["K"], sh["N"]
            nsp = -(-K // 16384)
            Kc = -(-K // nsp + 63) // 64 * 64 if False else (-(-K // nsp) + 63) // 64 * 64
            w = np.asarray(W[op["weight"]], np.float32)
            nm, x, y = op["name"], op["inputs"][0], op["outputs"][0]
            prev = None
            for j in range(nsp):
                k0, k1 = j * Kc, min(K, (j + 1) * Kc)
                xv, yj = f"{x}__k{j}", (y if j == nsp - 1 and nsp == 1 else f"{y}__p{j}")
                g["tensors"][xv] = {"shape": [1, k1 - k0], "dtype": "f32", "quant": None}
                g["tensors"][yj] = {"shape": [1, N], "dtype": "f32", "quant": None}
                ops.append({"name": f"{nm}__kview{j}", "op": "view", "inputs": [x], "outputs": [xv], "offset": k0,
                            "shape": {"n": k1 - k0}})
                wk = f"{op['weight']}.k{j}"
                W[wk] = np.ascontiguousarray(w[:, k0:k1])
                ops.append({"name": f"{nm}__k{j}", "op": "linear", "inputs": [xv], "outputs": [yj], "weight": wk,
                            "bias": op.get("bias") if j == 0 else None, "shape": {"M": 1, "K": k1 - k0, "N": N}})
                if prev is not None:
                    s_out = y if j == nsp - 1 else f"{y}__s{j}"
                    if s_out != y:
                        g["tensors"][s_out] = {"shape": [1, N], "dtype": "f32", "quant": None}
                    ops.append({"name": f"{nm}__ksum{j}", "op": "add", "inputs": [prev, yj], "outputs": [s_out], "shape": {"n": N}})
                    prev = s_out
                else:
                    prev = yj
            n["linear_split_k"] += 1
            continue
        elif k == "relu6":
            op = {"name": op["name"], "op": "ewise1", "opc": 15, "p0": 0.0, "p1": 6.0, "inputs": op["inputs"],
                  "outputs": op["outputs"], "shape": {"n": op["shape"]["n"]}}
            n["relu6_as_clamp"] += 1
        elif k == "elu":
            op = {"name": op["name"], "op": "ewise1", "opc": 20, "p0": float(op.get("alpha", 1.0)), "p1": 0.0,
                  "inputs": op["inputs"], "outputs": op["outputs"], "shape": {"n": op["shape"]["n"]}}
            n["elu_as_ewise1"] += 1
        elif k == "log":                          # vq-lang-gd: extract_graph's own log op -> ewise1 opcode 2
            op = {"name": op["name"], "op": "ewise1", "opc": 2, "p0": 0.0, "p1": 0.0,
                  "inputs": op["inputs"], "outputs": op["outputs"], "shape": {"n": op["shape"]["n"]}}
            n["log_as_ewise1"] += 1
        ops.append(op)
    g["ops"] = ops
    used = {o.get(r) for o in ops for r in ("weight", "bias", "gamma_key", "beta_key")} | \
           {m.get("const") for m in g["tensors"].values()}
    W = {k: v for k, v in W.items() if k in used}
    live = {t for o in ops for t in o["inputs"] + o["outputs"]} | outs
    live |= set(p["name"] for p in g["input"].get("packed_inputs") or []) | {g["input"].get("tensor")}
    g["tensors"] = {t: m for t, m in g["tensors"].items() if t in live}
    d.mkdir(parents=True, exist_ok=True)
    (d / "graph.json").write_text(json.dumps(g, indent=1))
    np.savez(d / "weights.npz", **W)
    shutil.copy(s / "io.npz", d / "io.npz")
    # re-walk: the fixed graph against the source golden
    try:
        import torch
        from modelblaster.gpu_eval.harness import mbir as M  # noqa: F401
    except Exception:
        pass
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from f16_ir import load_ir, walk
        ir = load_ir(str(d))
        o = walk(ir, dict(ir.input_tensors("cpu")))
        y = np.concatenate([o[t].reshape(-1).float().numpy() for t in ir.output_names()])
        r = ir.golden_out.reshape(-1).astype(np.float32)
        n["max_abs_vs_golden"] = float(np.abs(y - r).max())
    except Exception as e:                      # the fused stage re-checks anyway
        n["walk_error"] = repr(e)[:200]
    return dict(n)


if __name__ == "__main__":
    print(json.dumps(fix(sys.argv[1], sys.argv[2])))
