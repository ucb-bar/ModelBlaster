"""board_clip_eval.py OUT.jsonl NAME=OUT.bin ... : CLIPSeg@160 board logits (64 EVAL-X3 records) -> class agreement vs the
fp32 IR and plan error (REF depth + this segmentation) vs the fp32 segmentation (clip_eval.py's cache)."""
import json, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/scratch2/dima/vq_light_percep/code")
import percep as P, x3data
from sens import vipl_run, err
import vipl_ref as V
out = sys.argv[1]
dat = x3data.load(); K, R, h = dat["K"], dat["R"], dat["h"]; net = V.reference_model().eval()
ref_raw = np.load("/scratch2/dima/vq_light_percep/data/x3/dep_da2_252x448.npy")
zref = np.stack([P.metric(ref_raw[j], "z", K, R[j], h[j])[0] for j in range(64)])
cls = np.array([P.CID[c] for c in ["sidewalk", "terrain", "vegetation", "sky"]], np.uint8)
z = np.load("/scratch2/dima/k1_envelope/opt/i8num/res/clip_fp32.npz"); s32, lg32, kp32 = z["s"], z["lg"], z["kp"]
for a in sys.argv[2:]:
    name, f = a.split("=")
    lg = np.fromfile(f, np.float32).reshape(64, 4, 160, 160)
    s = cls[F.interpolate(torch.from_numpy(lg), size=(360, 640), mode="bilinear", align_corners=False).argmax(1).numpy()]
    kp, _ = vipl_run(net, zref, s, dat["goal"], "cpu"); em, ex = err(kp, kp32)
    rl = np.linalg.norm((lg - lg32).reshape(64, -1), axis=1) / np.linalg.norm(lg32.reshape(64, -1), axis=1)
    r = {"name": name, "board": True, "logit_relL2_mean": round(float(rl.mean()), 5), "class_agree": round(float((s == s32).mean()), 5),
         "class_agree_heldout": round(float((s[32:] == s32[32:]).mean()), 5), "plan_vs_fp32seg_mean_cm": round(100 * float(em.mean()), 2),
         "plan_p95_cm": round(100 * float(np.percentile(em, 95)), 1), "plan_max_cm": round(100 * float(ex.max()), 1)}
    print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
