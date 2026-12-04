"""sweep_da2.py SIZE OUT.jsonl NAME:POLICY_JSON[:NCAL[:CALIBPOL]] ... : opt-in int8_mixed policies for DA-V2 (host walk,
fp32 islands; the board's mixed build adds fp16 storage on top). Calibration: EVAL-X3 frames 0..NCAL-1; evaluation:
frames 32..32+NEVAL-1 (held out) against the fp32 IR walk. Metrics per frame: rel-L2, abs-rel (mean |d - d32| / d32),
cosine; mean / max over frames. Env NEVAL (16)."""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/scratch2/dima/k1_envelope/wt_i8num/models")
torch.set_num_threads(4)
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
size, out = sys.argv[1], sys.argv[2]
H, W = (int(x) for x in size.split("x"))
os.environ["MB_DA2_H"], os.environ["MB_DA2_W"] = str(H), str(W)
os.environ.setdefault("MB_DA2_IMAGES", "/scratch2/dima/vq_light_percep/data/x3_png")
import da2_small as D
ir = load_ir(f"/scratch2/dima/k1_envelope/opt/i8num/ir/da2_{size}/fp32")
NE = int(os.environ.get("NEVAL", 16))
ev = D.frames(NE, offset=32)
cache = f"/scratch2/dima/k1_envelope/opt/i8num/res/ref_da2_{size}_{NE}.pt"
on = ir.output_names()[0]
if os.path.exists(cache):
    ref = torch.load(cache)
else:
    ref = [M.walk(ir, {"img": x})[on].reshape(-1).double() for x in ev]; torch.save(ref, cache)


def metrics(ys):
    rl, ar, cs = [], [], []
    for y, r in zip(ys, ref):
        y = y.reshape(-1).double()
        rl.append(float((y - r).norm() / r.norm())); m = r > 1e-3
        ar.append(float(((y - r).abs()[m] / r[m]).mean())); cs.append(float(torch.dot(y, r) / y.norm() / r.norm()))
    return {"relL2_mean": np.mean(rl), "relL2_max": np.max(rl), "absrel_mean": np.mean(ar), "absrel_max": np.max(ar), "cos_min": np.min(cs)}


for spec in sys.argv[3:]:
    parts = spec.split("|")
    name, pol = parts[0], json.loads(parts[1]); ncal = int(parts[2]) if len(parts) > 2 else 8
    os.environ["MB_INT8_CALIB_POLICY"] = parts[3] if len(parts) > 3 else "max"
    t0 = time.time()
    g, w, rep = M.quantize_graph(ir, [{"img": x} for x in D.frames(ncal, 0)], pol)
    q = M.as_ir(g, w)
    ys = [M.walk(q, {"img": x})[q.output_names()[0]] for x in ev]
    r = {"name": name, "size": size, "policy": pol, "ncal": ncal, "calib": os.environ["MB_INT8_CALIB_POLICY"],
         "n_int8": rep.get("n_int8_linears"), **{k: round(v, 6) for k, v in metrics(ys).items()}, "s": round(time.time() - t0)}
    print(json.dumps(r), flush=True)
    open(out, "a").write(json.dumps(r) + "\n")
