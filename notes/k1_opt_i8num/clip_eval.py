"""clip_eval.py OUT.jsonl NAME|POLICY_JSON ... : CLIPSeg@160 p4 int8_mixed policies (opt-in) on EVAL-X3 (up/clip160_p4/
eval.bin, 64 records; calibration 0..31): class agreement of the argmax segmentation vs the fp32 IR (at 360x640), and the
ViPlanner plan with REF depth (DA-V2 252x448 fp32) + this segmentation vs the same with the fp32 segmentation (cm)."""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
sys.path.insert(0, "/scratch2/dima/vq_light_percep/code")
import percep as P, x3data
from sens import vipl_run, err
import vipl_ref as V
from mbir import load_ir
from modelblaster.pipeline import int8_mixed as M
out = sys.argv[1]
ir = load_ir("/scratch2/dima/k1_envelope/opt/i8num/ir/clip160/fp32")
X = np.fromfile("/scratch2/dima/vq_light_percep/up/clip160_p4/eval.bin", np.float32).reshape(64, 3, 160, 160)
dat = x3data.load(); K, R, h = dat["K"], dat["R"], dat["h"]
net = V.reference_model().eval()
Dx = "/scratch2/dima/vq_light_percep/data/x3"
ref_raw = np.load(f"{Dx}/dep_da2_252x448.npy")
zref = np.stack([P.metric(ref_raw[j], "z", K, R[j], h[j])[0] for j in range(64)])
cls = np.array([P.CID[c] for c in ["sidewalk", "terrain", "vegetation", "sky"]], np.uint8)


def seg(g):
    lg = torch.cat([M.walk(g, {"pixel_values": torch.from_numpy(X[j:j + 1])})[g.output_names()[0]].reshape(1, 4, 160, 160) for j in range(64)])
    up = F.interpolate(lg.float(), size=(360, 640), mode="bilinear", align_corners=False)
    return cls[up.argmax(1).numpy()], lg.numpy()


c = "/scratch2/dima/k1_envelope/opt/i8num/res/clip_fp32.npz"
if os.path.exists(c):
    z = np.load(c); s32, lg32, kp32 = z["s"], z["lg"], z["kp"]
else:
    s32, lg32 = seg(ir); kp32, _ = vipl_run(net, zref, s32, dat["goal"], "cpu"); np.savez(c, s=s32, lg=lg32, kp=kp32)
for spec in sys.argv[2:]:
    name, pol = spec.split("|")[0], json.loads(spec.split("|")[1])
    g, w, rep = M.quantize_graph(ir, [{"pixel_values": torch.from_numpy(X[j:j + 1])} for j in range(32)], pol)
    q = M.as_ir(g, w)
    s, lg = seg(q)
    kp, _ = vipl_run(net, zref, s, dat["goal"], "cpu")
    em, ex = err(kp, kp32)
    rl = np.linalg.norm((lg - lg32).reshape(64, -1), axis=1) / np.linalg.norm(lg32.reshape(64, -1), axis=1)
    r = {"name": name, "policy": pol, "n_int8": rep.get("n_int8_linears"), "logit_relL2_mean": round(float(rl.mean()), 5),
         "class_agree": round(float((s == s32).mean()), 5), "class_agree_heldout": round(float((s[32:] == s32[32:]).mean()), 5),
         "plan_vs_fp32seg_mean_cm": round(100 * float(em.mean()), 2), "plan_max_cm": round(100 * float(ex.max()), 1)}
    print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
    if os.environ.get("SAVE_DIR"):
        import f16_ir
        g["int8_mixed"] = {"policy": pol, **{k: rep[k] for k in rep if k in ("op_kinds", "n_int8_linears", "fp32_linears")}}
        y = M.walk(q, {"pixel_values": torch.from_numpy(X[0:1])})[q.output_names()[0]].reshape(-1).numpy()
        f16_ir._save(g, w, f"{os.environ['SAVE_DIR']}/{name}", X[0].reshape(-1), y)
        print("saved", name, flush=True)
