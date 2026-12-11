"""score_dlm16.py eval OUT.bin [RECS.bin] | ddpm OUT.bin : rel-L2 of the GPU student against the fp32 ONNX references.
eval: per-step eps on the eval records (x | temb | cond, fp32) vs Kris's dlm.onnx on onnxruntime CPU (cached next to RECS as
eval_ref_onnx.bin). ddpm: 5-step actions on win_5 vs the fp32 ONNX chain (vq_kern_small dlm_chain.py output)."""
import json, os, sys
import numpy as np

ONNX = "/scratch2/kris/vq_opt/dlm.onnx"
RECS = "/scratch2/dima/vq_fd_kern/up/dlm/eval.bin"
CHAIN = "/scratch2/dima/vq_kern_small/dlm/ref5_onnx_fp32.bin"


def rel(a, b):
    a = a.reshape(len(a), -1).astype(np.float64); b = b.reshape(len(b), -1).astype(np.float64)
    per = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return {"pooled": round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 6), "median": round(float(np.median(per)), 6),
            "max": round(float(per.max()), 6), "max_abs": round(float(np.abs(a - b).max()), 6),
            "finite": bool(np.isfinite(a).all())}


def eval_ref(recs):
    cache = "/scratch2/dima/vq_gpu_kern/up/dlm16/eval_ref_onnx.bin"
    if os.path.exists(cache) and recs == RECS:
        return np.fromfile(cache, np.float32).reshape(-1, 192)
    import onnxruntime as ort
    r = np.fromfile(recs, np.float32).reshape(-1, 808)
    s = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    y = np.stack([s.run(None, {"x": q[:192].reshape(1, 16, 12), "temb": q[192:448].reshape(1, 256),
                               "cond": q[448:].reshape(1, 8, 45)})[0].reshape(-1) for q in r])
    if recs == RECS: y.astype(np.float32).tofile(cache)
    return y


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    a = np.fromfile(out, np.float32).reshape(-1, 192)
    if mode == "eval":
        y = eval_ref(sys.argv[3] if len(sys.argv) > 3 else RECS)
        print(json.dumps({"out": out, "n": len(a), "eps_vs_onnx_fp32": rel(a, y[:len(a)])}))
    else:
        y = np.fromfile(CHAIN, np.float32).reshape(-1, 192)
        print(json.dumps({"out": out, "n": len(a), "action_vs_onnx_fp32_chain": rel(a, y[:len(a)])}))
