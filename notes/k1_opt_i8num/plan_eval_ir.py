"""plan_eval_ir.py SIZE OUT.jsonl NAME=IRDIR ... : the plan error of a BUILT (mixed: int8 + fp16 storage) DA-V2 IR, walked by
f16_ir.walk (the runtime's numerics model: int8 kinds exact, fp16 outputs rounded once), on EVAL-X3 64 records; vs the fp32
rung at the same size (plan_eval.py's cache). Records 0..31 were the calibration set of the track-D candidates."""
import json, sys
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
sys.path.insert(0, "/scratch2/dima/vq_light_percep/code")
import percep as P, x3data
from sens import vipl_run, err
import vipl_ref as V
from mbir import load_ir
import f16_ir
size, out = sys.argv[1], sys.argv[2]
H, W = (int(x) for x in size.split("x"))
X = np.fromfile(f"/scratch2/dima/vq_light_percep/up/da2_{size}/eval.bin", np.float32).reshape(64, 3, H, W)
dat = x3data.load(); K, R, h = dat["K"], dat["R"], dat["h"]
net = V.reference_model().eval()
sref = np.load("/scratch2/dima/vq_light_percep/data/x3/seg_clip352_p5.npy")
c = np.load(f"/scratch2/dima/k1_envelope/opt/i8num/res/plan_fp32_{size}.npz"); raw32, kp32 = c["raw"], c["kp"]
for a in sys.argv[3:]:
    name, d = a.split("=")
    ir = load_ir(d); inn = list(ir.input_tensors("cpu").keys())[0]
    raw = torch.cat([f16_ir.walk(ir, {inn: torch.from_numpy(X[j:j + 1])})[ir.output_names()[0]].reshape(1, H, W).float() for j in range(64)])
    up = F.interpolate(raw[:, None], size=(360, 640), mode="bilinear", align_corners=False)[:, 0].numpy()
    z = np.stack([P.metric(up[j], "z", K, R[j], h[j])[0] for j in range(64)])
    kp, fe = vipl_run(net, z, sref, dat["goal"], "cpu")
    em, ex = err(kp, kp32)
    rl = np.linalg.norm((raw.numpy() - raw32).reshape(64, -1), axis=1) / np.linalg.norm(raw32.reshape(64, -1), axis=1)
    r = {"name": name, "ir": d, "size": size, "depth_relL2_mean": round(float(rl.mean()), 5), "depth_relL2_max": round(float(rl.max()), 4),
         "plan_vs_fp32_mean_cm": round(100 * float(em.mean()), 2), "plan_vs_fp32_heldout_mean_cm": round(100 * float(em[32:].mean()), 2),
         "plan_vs_fp32_p95_cm": round(100 * float(np.percentile(em, 95)), 1), "plan_vs_fp32_max_cm": round(100 * float(ex.max()), 1),
         "n_gt25cm": int((ex > .25).sum())}
    print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
