"""Reduced fp16 QuickGELU IR (CLIPSeg mlp: mul_scalar -> sigmoid -> mul) on an odd-sized tensor, for Spike.
    python mini_qgelu_ir.py OUT_IR [N]"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/scratch2/dima/k3_kernopt7/modelblaster/harness_k3ir")
sys.path.insert(0, "/scratch2/dima/k3_kernopt7/modelblaster/gpu_eval/harness")
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
import f16_ir
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3001
src = load_ir("/scratch2/dima/k3_fp16/work/clip/mixed"); G = src.graph
ops = G["ops"]
i = [k for k, o in enumerate(ops) if o["op"].startswith("mul_scalar") and ops[k + 1]["op"].startswith("sigmoid")][0]
ms, sg, ml = [json.loads(json.dumps(o)) for o in ops[i:i + 3]]
T = {"x": {"shape": [N], "dtype": "f16", "quant": None}, "t": {"shape": [N], "dtype": "f16", "quant": None},
     "s": {"shape": [N], "dtype": "f16", "quant": None}, "y": {"shape": [N], "dtype": "f16", "quant": None}}
ms.update(inputs=["x"], outputs=["t"]); ms["shape"] = {"n": N}
sg.update(inputs=["t"], outputs=["s"]); sg["shape"] = {"n": N}
x0 = ops[i]["inputs"][0]
ml["inputs"] = ["x" if a == x0 else "s" for a in ml["inputs"]]; ml["outputs"] = ["y"]; ml["shape"] = {"n": N}
g = {k: G[k] for k in G if k not in ("ops", "tensors", "input", "output", "dispatches")}
g.update(ops=[ms, sg, ml], tensors=T, input={"tensor": "x"}, output={"tensor": "y"}, dispatches=[])
for k, o in enumerate(g["ops"]): o["dispatch_id"] = k
x = (np.random.default_rng(5).standard_normal(N) * 4).astype(np.float16); x[:8] = [0, -0.0, 65504, -65504, 1e-7, 30, -30, 3.3]
nir = M.as_ir(g, {})
o = f16_ir.walk(nir, {"x": torch.from_numpy(x.astype(np.float32)).half()})
y = o["y"].reshape(-1).float().numpy()
f16_ir._save(g, {}, out, x.astype(np.float32), y)
print("saved", out, N, [o["op"] for o in g["ops"]])
