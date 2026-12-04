#!/usr/bin/env python3
"""A17 dronet metric (one rung per process): 200 IDSIA val frames (segments 011/012; the first 8 = A8's held-out,
then 192 more evenly spaced over the rest), RGB Resize((s,s)) ToTensor (A8 preprocessing) at the rung's size;
pooled rel-L2 of the [steer, collision] outputs of the deployed k3ir build (CPU walk) vs fp32 PyTorch; bar <= 0.05.
  a17_dronet_dc.py MODEL SIZE MODE  (k3_dconv: dc_walk mode 0 / 8 / 16; results acc/a17_dronet_dc.json)"""
import glob, json, os, sys
import numpy as np, torch, importlib
from PIL import Image
from torchvision import transforms
A = "/scratch2/dima/vsros_sweep/a9_k3"; S = "/scratch2/dima/k3_dconv"
for p in (f"{S}/modelblaster/harness_k3ir/tools", f"{S}/modelblaster/harness_k3ir", f"{S}/modelblaster/gpu_eval/harness"): sys.path.insert(0, p)
import dc_walk
import f16_ir
from mbir import load_ir
m, s, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); m0 = m
I = "/scratch2/dima/misc_sw/XPU-RT/datasets/idsia/extracted"
va = sorted(f for g in (11, 12) for c in ("lc", "sc", "rc") for f in glob.glob(f"{I}/{g:03d}/videos/{c}/*.frames/*.jpg"))
sp = lambda L, n: [L[i] for i in np.linspace(0, len(L) - 1, n).round().astype(int)]
h8 = sp(va, 8); rest = [f for f in va if f not in set(h8)]; frames = h8 + sp(rest, 192)
t = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor()])
mod = importlib.import_module(f"modelblaster.models.{m0}"); torch.manual_seed(0); net = mod.get_model().eval()
ir = load_ir(f"{A}/ir/{m}/mixed_nhwc"); nm = f16_ir.input_names(ir)[0]
Y, R = [], []
for p in frames:
    x = t(Image.open(p).convert("RGB")).unsqueeze(0)
    o = dc_walk.walk(ir, {nm: x.reshape(ir.tshape(nm))}, mode)
    Y.append(torch.cat([o[q].reshape(-1).float() for q in ir.output_names()]).numpy().astype(np.float64))
    with torch.no_grad():
        r = net(x)
    r = torch.cat([q.reshape(-1) for q in r]) if isinstance(r, (list, tuple)) else r.reshape(-1)
    R.append(r.numpy().astype(np.float64))
Y, R = np.array(Y), np.array(R)
pool = float(np.linalg.norm(Y - R) / np.linalg.norm(R))
f = f"{S}/acc/a17_dronet_dc.json"; m = f"{m0}:dc{mode}"
res = json.load(open(f)) if os.path.exists(f) else {}
res[m] = {"size": s, "frames": len(frames), "pooled_rel_l2": pool, "A17_pass": pool <= 0.05,
          "per_output_pooled": [float(np.linalg.norm(Y[:, j] - R[:, j]) / np.linalg.norm(R[:, j])) for j in range(Y.shape[1])]}
json.dump(res, open(f, "w"), indent=1); print(m, res[m])
