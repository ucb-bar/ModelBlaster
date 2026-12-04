"""acc.py ACT.bin [...]: 5-step action rel-L2 (pooled / median / max / max_abs) of packed [nw,16,12] fp32 actions vs the fp32
ONNX chain /scratch2/dima/vq_kern_small/dlm/ref5_onnx_fp32.bin (vq-kern-small dlm_chain.py: Kris's dlm.onnx + the ddpm host
glue on win_5, 64 windows) and vs the PyTorch fp32 chain ref_5.bin."""
import json, sys
import numpy as np
ref = np.fromfile("/scratch2/dima/vq_kern_small/dlm/ref5_onnx_fp32.bin", np.float32).reshape(-1, 192)
pt = np.fromfile("/scratch2/dima/mb_k3_ports/work/dlm/ref_5.bin", np.float32).reshape(-1, 192)
def rel(a, b):
    per = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return {"pooled": round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 6), "median": round(float(np.median(per)), 6),
            "max": round(float(per.max()), 6), "max_abs": round(float(np.abs(a - b).max()), 6)}
for f in sys.argv[1:]:
    a = np.fromfile(f, np.float32).reshape(-1, 192)
    print(json.dumps({"act": f.split("/")[-1], "n": len(a), "vs_onnx_fp32": rel(a, ref[:len(a)]), "vs_pt_fp32": rel(a, pt[:len(a)])}))
