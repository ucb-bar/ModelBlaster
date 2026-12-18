import sys, numpy as np, torch
sys.path.insert(0, "/scratch2/dima/k3_dconv/modelblaster/harness_k3ir/tools"); sys.path.insert(0, "/scratch2/dima/k3_dconv/modelblaster/harness_k3ir")
import dc_walk, f16_ir
from mbir import load_ir
ir = load_ir(sys.argv[1]); mode = int(sys.argv[2]); nm = f16_ir.input_names(ir)[0]
if mode == 161:
    _ch = dc_walk.chains; dc_walk.chains = lambda ir_, mode_=8, one_by_one=True: _ch(ir_, 16, False); mode = 16
x = np.fromfile(sys.argv[3], np.float32)
o = dc_walk.walk(ir, {nm: torch.from_numpy(x).reshape(ir.tshape(nm))}, mode)
y = torch.cat([o[t].reshape(-1).float() for t in ir.output_names()]).numpy()
b = np.fromfile(sys.argv[4], np.float32)
print("byte-equal", np.array_equal(y.view(np.uint32), b.view(np.uint32)), "n_diff", int((y != b).sum()), "of", y.size, "max abs", float(np.abs(y - b).max()), "rel-L2", float(np.linalg.norm(y - b) / np.linalg.norm(b)))
