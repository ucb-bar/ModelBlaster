"""Reduced fp16 unary-op IR (one op of a model graph, e.g. DA-V2's gelu) on a 1-D tensor, for Spike.
    python mini_unary_ir.py SRC_IR OPPREFIX OUT_IR [N]"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/scratch2/dima/k3_kernopt7/modelblaster/harness_k3ir")
sys.path.insert(0, "/scratch2/dima/k3_kernopt7/modelblaster/gpu_eval/harness")
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
import f16_ir
srcp, pre, out = sys.argv[1], sys.argv[2], sys.argv[3]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 200003
src = load_ir(srcp); G = src.graph
op = json.loads(json.dumps([o for o in G["ops"] if o["op"].startswith(pre)][0]))
T = {"x": {"shape": [N], "dtype": "f16", "quant": None}, "y": {"shape": [N], "dtype": "f16", "quant": None}}
op.update(inputs=["x"], outputs=["y"]); op["shape"] = {"n": N}
g = {k: G[k] for k in G if k not in ("ops", "tensors", "input", "output", "dispatches")}
g.update(ops=[op], tensors=T, input={"tensor": "x"}, output={"tensor": "y"}, dispatches=[])
g["ops"][0]["dispatch_id"] = 0
x = (np.random.default_rng(5).standard_normal(N) * 4).astype(np.float16); x[:8] = [0, -0.0, 65504, -65504, 1e-7, 30, -30, 3.3]
nir = M.as_ir(g, {})
o = f16_ir.walk(nir, {"x": torch.from_numpy(x.astype(np.float32)).half()})
f16_ir._save(g, {}, out, x.astype(np.float32), o["y"].reshape(-1).float().numpy())
print("saved", out, N, [o["op"] for o in g["ops"]])
