"""plan_eval.py SIZE OUT.jsonl NAME|POLICY_JSON ... : DA-V2 int8_mixed policy -> what it does to the ViPlanner plan on
EVAL-X3 (64 frames, vq-light-percep pipeline: up/da2_SIZE/eval.bin inputs, bilinear up to 360x640, ground-scale metric
depth, REF segmentation CLIPSeg@352 p5, fp32 ViPlanner, EVAL-X3 goals). Calibration: records 0..31; held-out = 32..63.
Errors (cm, waypoint metric of sens.py) of the int8 rung vs the fp32 rung at the same size (isolates quantization), and the
fp32 rung's own error vs REF (252x448 fp32) for scale. Also depth rel-L2 vs fp32 per frame. NAME 'fp32' = the fp32 IR."""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
sys.path.insert(0, "/scratch2/dima/vq_light_percep/code")
import percep as P, x3data
from sens import vipl_run, err
import vipl_ref as V
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
size, out = sys.argv[1], sys.argv[2]
H, W = (int(x) for x in size.split("x"))
ir = load_ir(f"/scratch2/dima/k1_envelope/opt/i8num/ir/da2_{size}/fp32"); on = ir.output_names()[0]
X = np.fromfile(f"/scratch2/dima/vq_light_percep/up/da2_{size}/eval.bin", np.float32).reshape(64, 3, H, W)
dat = x3data.load(); K, R, h = dat["K"], dat["R"], dat["h"]
net = V.reference_model().eval()
Dx = "/scratch2/dima/vq_light_percep/data/x3"
sref = np.load(f"{Dx}/seg_clip352_p5.npy")
ref_raw = np.load(f"{Dx}/dep_da2_252x448.npy")
kref, _ = vipl_run(net, np.stack([P.metric(ref_raw[j], "z", K, R[j], h[j])[0] for j in range(64)]), sref, dat["goal"], "cpu")


def rung(g):
    raws = [M.walk(g, {"img": torch.from_numpy(X[j:j + 1])})[g.output_names()[0]].reshape(1, H, W) for j in range(64)]
    raw = torch.cat(raws).float()
    up = F.interpolate(raw[:, None], size=(360, 640), mode="bilinear", align_corners=False)[:, 0].numpy()
    z = np.stack([P.metric(up[j], "z", K, R[j], h[j])[0] for j in range(64)])
    kp, fe = vipl_run(net, z, sref, dat["goal"], "cpu")
    return raw.numpy(), kp, fe


cache = f"/scratch2/dima/k1_envelope/opt/i8num/res/plan_fp32_{size}.npz"
if os.path.exists(cache):
    c = np.load(cache); raw32, kp32, fe32 = c["raw"], c["kp"], c["fe"]
else:
    raw32, kp32, fe32 = rung(ir); np.savez(cache, raw=raw32, kp=kp32, fe=fe32)
e32m, e32x = err(kp32, kref)
print(json.dumps({"name": "fp32", "size": size, "vs_REF_mean_cm": round(100 * float(e32m.mean()), 2), "vs_REF_max_cm": round(100 * float(e32x.max()), 1)}), flush=True)
for spec in sys.argv[3:]:
    name, pol = spec.split("|")[0], json.loads(spec.split("|")[1])
    g, w, rep = M.quantize_graph(ir, [{"img": torch.from_numpy(X[j:j + 1])} for j in range(32)], pol)
    q = M.as_ir(g, w)
    raw, kp, fe = rung(q)
    em, ex = err(kp, kp32)
    rl = np.linalg.norm((raw - raw32).reshape(64, -1), axis=1) / np.linalg.norm(raw32.reshape(64, -1), axis=1)
    ho = slice(32, 64)
    r = {"name": name, "size": size, "policy": pol, "n_int8": rep.get("n_int8_linears"),
         "depth_relL2_mean": round(float(rl.mean()), 5), "depth_relL2_heldout_max": round(float(rl[ho].max()), 4),
         "plan_vs_fp32_mean_cm": round(100 * float(em.mean()), 2), "plan_vs_fp32_heldout_mean_cm": round(100 * float(em[ho].mean()), 2),
         "plan_vs_fp32_p95_cm": round(100 * float(np.percentile(em, 95)), 1), "plan_vs_fp32_max_cm": round(100 * float(ex.max()), 1),
         "n_gt25cm": int((ex > .25).sum()), "fear_abs_max": round(float(np.abs(fe - fe32).max()), 3)}
    print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
    if os.environ.get("SAVE_DIR"):
        import f16_ir
        g["int8_mixed"] = {"policy": pol, **{k: rep[k] for k in rep if k in ("op_kinds", "n_int8_linears", "fp32_linears")}}
        y = M.walk(q, {"img": torch.from_numpy(X[19:20])})[q.output_names()[0]].reshape(-1).numpy()
        f16_ir._save(g, w, f"{os.environ['SAVE_DIR']}/{name}", X[19].reshape(-1), y)
        print("saved", name, flush=True)
