#!/usr/bin/env python3
"""k3_dconv A17 yolov8 rungs: raw head outputs of the A9 k3ir mixed_nhwc build through dc_walk (mode 0 = the deployed
int8 build's CPU walk, 8 = --dc 8, 16 = --dc 16 incl. 1x1, 161 = --dc 16 --dc-1x1 0), A11 raw format.
  a17_yolo_dc.py MODEL SIZE MODE OUT.npz [N]"""
import sys, numpy as np, torch
sys.path.insert(0, "/scratch2/dima/k3_dconv/modelblaster/harness_k3ir/tools"); sys.path.insert(0, "/scratch2/dima/k3_dconv/modelblaster/harness_k3ir")
import dc_walk, f16_ir
from mbir import load_ir
m, s, mode, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
n = int(sys.argv[5]) if len(sys.argv) > 5 else None
torch.set_num_threads(4)
X = np.load(f"/scratch2/dima/vsros_sweep/a11_yolo/out/x{s}.npz")["x"][:n]
ir = load_ir(f"/scratch2/dima/vsros_sweep/a9_k3/ir/{m}/mixed_nhwc"); nm = f16_ir.input_names(ir)[0]
if mode == 161:
    _ch = dc_walk.chains
    dc_walk.chains = lambda ir_, mode_=8, one_by_one=True: _ch(ir_, 16, False)
    mode = 16
Y = []
for x in X:
    o = dc_walk.walk(ir, {nm: torch.from_numpy(np.ascontiguousarray(x)).reshape(ir.tshape(nm))}, mode)
    Y.append(torch.cat([o[t].reshape(-1).float() for t in ir.output_names()]).numpy())
np.savez(out, y=np.stack(Y).astype(np.float32), mode=f"k3_dconv_dc{sys.argv[3]}", args=" ".join(sys.argv[1:]))
print("done", out, len(Y))
