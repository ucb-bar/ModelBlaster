#!/usr/bin/env python3
"""fd128_prep.py <IR dir>: FireSim port of the k1-newnets fd128_g2 fp16 IR (extract_graph --quant fp16 --model k1nn_depth).
1. conv2d_dw_f16 (the fp32-path depthwise kind; only a scalar reference kernel exists for it) -> depthwise_conv2d_f16
   (the mixed-build kind with the curated rvv_f16 kernels): same computation, shape {IC: 1, OC: C, groups: C, DH/DW 1}.
2. Golden: io.npz's output came from the PyTorch fp16 model (model.half()). It is kept as io_torch_f16.npz; io.npz gets the
   output of extract_graph's fp16 kernel simulators (_sim_f16_island_op: fp16 storage, fp32 accumulation from the bias in
   the reference order, one rounding per op = the C reference kernels), so the FireSim VERIFY gate is 0 LSB as for the
   mixed FastDepth_224 build. Prints the deviation of that golden from the PyTorch fp16 golden."""
import json, os, shutil, sys
import numpy as np
from modelblaster.pipeline import extract_graph as EG
d = sys.argv[1]
g = json.load(open(os.path.join(d, "graph.json")))
n = 0
for op in g["ops"]:
    if op["op"] == "conv2d_dw_f16":
        s = op["shape"]; C = s.pop("C")
        op["op"] = "depthwise_conv2d_f16"
        op["shape"] = {"N": s["N"], "IC": 1, "IH": s["IH"], "IW": s["IW"], "OC": C, "OH": s["OH"], "OW": s["OW"],
                       "KH": s["KH"], "KW": s["KW"], "SH": s["SH"], "SW": s["SW"], "PH": s["PH"], "PW": s["PW"],
                       "DH": 1, "DW": 1, "groups": C}
        n += 1
if n:
    shutil.copy(os.path.join(d, "graph.json"), os.path.join(d, "graph_extract.json"))
    json.dump(g, open(os.path.join(d, "graph.json"), "w"), indent=1)
print("rewrote", n, "conv2d_dw_f16 ops")
io = dict(np.load(os.path.join(d, "io.npz")))
if not os.path.exists(os.path.join(d, "io_torch_f16.npz")):
    shutil.copy(os.path.join(d, "io.npz"), os.path.join(d, "io_torch_f16.npz"))
io_t = dict(np.load(os.path.join(d, "io_torch_f16.npz")))
W = dict(np.load(os.path.join(d, "weights.npz")))
act = {g["input"]["tensor"]: io_t["input"].astype(np.float16)}
for op in g["ops"]:
    if op["op"] == "view":
        act[op["outputs"][0]] = act[op["inputs"][0]]
    else:
        EG._sim_f16_island_op(op, act, W)
y = np.asarray(act[g["output"]["tensor"]]).astype(np.float16).reshape(io_t["output"].shape)
t = io_t["output"].astype(np.float32); e = np.abs(y.astype(np.float32) - t)
print(f"C-sim golden vs PyTorch fp16 golden: max_abs {e.max():.6g}  mean_abs {e.mean():.6g}  "
      f"max_rel {(e / np.maximum(np.abs(t), 1e-3)).max():.4g}  |out| max {np.abs(t).max():.4g}  "
      f"identical {np.mean(y.astype(np.float32) == t) * 100:.2f} %")
io["output"] = y.astype(io_t["output"].dtype)
np.savez(os.path.join(d, "io.npz"), **io)
print("wrote io.npz (C-sim golden)")
