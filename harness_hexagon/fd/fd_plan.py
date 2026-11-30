#!/usr/bin/env python3
"""FastDepth (A12 trained, ckpt_epoch12, SKIPS=1, 224) as an NHWC binary16 htp plan (opt-in plan variant, htp-qnn252-fd).

  fd_plan.py LOW_IR_DIR OUT_PREFIX        (LOW_IR_DIR = the A12 build's `low` IR: BN folded, fp32, NCHW)

Activations are binary16 [H*W, C] rows (NHWC) end to end; the input is cast and im2col'd (NCHW source) once.
  conv2d 1x1          -> linear (M = H*W, K = IC, N = OC), binary16 weights / bias: the fp16 HMX linear (HTP_F16HMX=1);
                         the following relu / relu6 / residual add are fused into its epilogue by the htp prepare passes
  conv2d 3x3 s2 stem  -> cast f32->f16, im2col (NCHW source, (ic, kh, kw) columns), linear K = 27
  conv2d_grouped (G=C) + following relu / relu6, + preceding upsample_nearest x2 -> kind K_FD = 156 (src/htp_fd.h):
                         depthwise NHWC conv on HVX (dsp/mbhtp_fd.c), the upsample read in its input staging
  head 1x1 (OC = 1)   -> linear N = 1, then cast f16 -> f32 (output [1, 1, 224, 224] = [H*W, 1])
Every op except K_FD is a K3 kind (kern_ref runs it); K_FD's CPU reference is src/htp_fd.c.
K_FD ip: the conv2d_grouped keys of pack_ir (N IC IH IW OC OH OW KH KW SH SW PH PW DH DW G; IH / IW = the upsampled
input size), ip[16] = upsample factor of the input (1 / 2), ip[17] = act (0 none, 1 relu, 2 relu6), ip[18] = 1 (NHWC).
"""
import copy, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness_k3ir"))
import pack_ir  # noqa: E402

K_FD = 156
low, out = sys.argv[1], sys.argv[2]
g = json.load(open(os.path.join(low, "graph.json")))
wz = np.load(os.path.join(low, "weights.npz"))
W = {k: wz[k] for k in wz.files}
ops = g["ops"]
T = g["tensors"]

readers = {}
for i, op in enumerate(ops):
    for t in op["inputs"]:
        readers.setdefault(t, []).append(i)
prod = {t: i for i, op in enumerate(ops) for t in op["outputs"]}

NT, NW, NO = {}, {}, []                      # new tensors, weights, ops
shape_hw = {}                                 # tensor -> (H, W, C)


def tens(name, shape, dt="f16"):
    NT[name] = {"shape": list(shape), "dtype": dt, "quant": None}
    return name


def wf16(key, arr):
    NW[key] = np.asarray(arr, np.float32).astype(np.float16)
    return key


x = g["input"]["tensor"]
tens(x, T[x]["shape"], "f32")
_, C0, H0, W0 = T[x]["shape"]
tens("x__f16", [C0 * H0 * W0])
NO.append({"name": "x_cast", "op": "cast_f32_to_f16", "inputs": [x], "outputs": ["x__f16"], "shape": {"n": C0 * H0 * W0}})

skip = set()
fd_ops = {}                                   # new op name -> (ups, act)
for i, op in enumerate(ops):
    if i in skip:
        continue
    k, sh = op["op"], op.get("shape", {})
    if k == "conv2d" and sh["KH"] == 3:       # the stem
        assert op["inputs"][0] == x
        OH, OW, IC, OC = sh["OH"], sh["OW"], sh["IC"], sh["OC"]
        col = tens(op["outputs"][0] + "__col", [OH * OW, IC * 9])
        NO.append({"name": op["name"] + "__im2col", "op": "im2col_f16", "inputs": ["x__f16"], "outputs": [col],
                   "shape": {kk: sh[kk] for kk in ("IC", "IH", "IW", "OH", "OW", "KH", "KW", "SH", "SW", "PH", "PW", "DH", "DW")}})
        y = tens(op["outputs"][0], [OH * OW, OC])
        NO.append({"name": op["name"], "op": "linear_f16", "inputs": [col], "outputs": [y],
                   "weight": wf16(op["weight"], W[op["weight"]].reshape(OC, -1)), "bias": wf16(op["bias"], W[op["bias"]]),
                   "shape": {"M": OH * OW, "K": IC * 9, "N": OC}})
        shape_hw[y] = (OH, OW, OC)
    elif k == "conv2d":
        assert sh["KH"] == 1 and sh["SH"] == 1
        OH, OW, IC, OC = sh["OH"], sh["OW"], sh["IC"], sh["OC"]
        y = tens(op["outputs"][0], [OH * OW, OC])
        d = {"name": op["name"], "op": "linear_f16", "inputs": [op["inputs"][0]], "outputs": [y],
             "weight": wf16(op["weight"], W[op["weight"]].reshape(OC, IC)), "shape": {"M": OH * OW, "K": IC, "N": OC}}
        if op.get("bias"):
            d["bias"] = wf16(op["bias"], W[op["bias"]])
        NO.append(d)
        shape_hw[y] = (OH, OW, OC)
    elif k in ("ewise1", "relu"):
        n = int(np.prod(T[op["outputs"][0]]["shape"]))
        y = tens(op["outputs"][0], [n])
        d = dict(op)
        d["op"] = k + "_f16"
        d["shape"] = {"n": n}
        d.pop("dispatch_id", None); d.pop("depends_on", None); d.pop("hardware_target", None)
        NO.append(d)
        shape_hw[y] = shape_hw[op["inputs"][0]]
    elif k == "add":
        n = int(np.prod(T[op["outputs"][0]]["shape"]))
        y = tens(op["outputs"][0], [n])
        NO.append({"name": op["name"], "op": "add_f16", "inputs": list(op["inputs"]), "outputs": [y], "shape": {"n": n}})
        shape_hw[y] = shape_hw[op["inputs"][0]]
    elif k == "upsample_nearest":
        r = readers[op["outputs"][0]]
        assert len(r) == 1 and ops[r[0]]["op"] == "conv2d_grouped" and sh["scale"] == 2, op["name"]
        continue                              # read by the depthwise conv's staging
    elif k == "conv2d_grouped":
        src = op["inputs"][0]
        ups = 1
        if src in prod and ops[prod[src]]["op"] == "upsample_nearest":
            ups = 2
            src = ops[prod[src]]["inputs"][0]
        act, yname = 0, op["outputs"][0]
        r = readers.get(yname, [])
        if len(r) == 1:
            nx = ops[r[0]]
            if nx["op"] == "relu":
                act = 1
            elif nx["op"] == "ewise1" and nx["opc"] == 15 and nx["p0"] == 0.0 and nx["p1"] == 6.0:
                act = 2
            if act:
                skip.add(r[0])
                yname = nx["outputs"][0]
        C, OH, OW = sh["OC"], sh["OH"], sh["OW"]
        y = tens(yname, [OH * OW, C])
        s2 = dict(sh)
        nm = op["name"]
        NO.append({"name": nm, "op": "conv2d_grouped_f16", "inputs": [src], "outputs": [y],
                   "weight": wf16(op["weight"], W[op["weight"]].reshape(C, -1)), "bias": wf16(op["bias"], W[op["bias"]]),
                   "shape": s2})
        fd_ops[nm] = (ups, act)
        shape_hw[y] = (OH, OW, C)
    else:
        raise SystemExit(f"fd_plan: unhandled op {k} {op['name']}")

# input tensors that are still NCHW-shaped in T (only x) are fine; every other activation got an NHWC shape above
yo = g["output"]["tensor"]
NT[yo + "__f16"] = NT.pop(yo)
for o in NO:
    o["outputs"] = [t + "__f16" if t == yo else t for t in o["outputs"]]
n_out = int(np.prod(NT[yo + "__f16"]["shape"]))
tens(yo, T[yo]["shape"], "f32")
NO.append({"name": "out_cast", "op": "cast_f16_to_f32", "inputs": [yo + "__f16"], "outputs": [yo], "shape": {"n": n_out}})

G = {"name": "fastdepth_f16nhwc", "version": 1, "quant": "f16", "input": {"tensor": x}, "output": {"tensor": yo, "tensors": [yo]},
     "tensors": NT, "ops": NO}
d = out + "_ir"
os.makedirs(d, exist_ok=True)
json.dump(G, open(os.path.join(d, "graph.json"), "w"))
np.savez(os.path.join(d, "weights.npz"), **NW)
rep = pack_ir.pack(d, out)

# patch the depthwise ops to K_FD (pack_ir packed them as conv2d_grouped: weights, bias, ip[0..15])
names = json.load(open(out + ".names.json"))
words = np.fromfile(out + ".plan", np.int64)
nt, nops, nin, nout = (int(v) for v in words[1:5])
OPW = pack_ir.OPW
base = 7 + 5 * nt + nin + nout
nfd = 0
for j, nm in enumerate(names["ops"]):
    if nm in fd_ops:
        r = base + j * OPW
        assert words[r] == pack_ir.KID["conv2d_grouped"]
        ups, act = fd_ops[nm]
        ip0 = r + 3 + pack_ir.NIN + pack_ir.NOUT + pack_ir.NW
        words[r] = K_FD
        words[ip0 + 16], words[ip0 + 17], words[ip0 + 18] = ups, act, 1
        nfd += 1
words.tofile(out + ".plan")
names["op_kinds"] = ["fd_dw" if nm in fd_ops else kd for nm, kd in zip(names["ops"], names["op_kinds"])]
json.dump(names, open(out + ".names.json", "w"))
rep["k_fd_ops"] = nfd
rep["op_kinds"] = {kd: names["op_kinds"].count(kd) for kd in sorted(set(names["op_kinds"]))}
print(json.dumps(rep))
