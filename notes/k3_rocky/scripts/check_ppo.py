"""check_ppo.py: A1 golden check of the k3-rocky PPO teacher plans (models/go1_ppo_teacher.py).

  check_ppo.py make DIR [N]            DIR/obs.bin (N recorded teacher observations, fp32 [N, 232], default all) and
                                       DIR/ref.bin (fp32 PyTorch actions [N, 12], the unfolded rsl_rl actor)
  check_ppo.py cmp DIR OUT.bin [...]   compare mb-interp `run --in DIR/obs.bin --out OUT.bin` outputs (one record per
                                       observation, no --iters) with ref.bin: max-abs, rel-L2, worst-row cosine; also
                                       against the ONNX export when DIR/ref_onnx.bin exists (written by make)

Bars (handoff): fp32 max-abs <= 1e-5; fp16 / int8_mixed rel-L2 <= 1e-3 or cosine >= 0.9999. Prints one JSON line per
OUT.bin with `pass`."""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models"))
import go1_ppo_teacher as T  # noqa: E402

ONNX = "/scratch2/dima/vq_stairs_port/data/stairs_teacher_it1250.onnx"


def reference(o: np.ndarray) -> np.ndarray:
    sd = T.actor_state()
    x = (torch.from_numpy(o) - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
    for i in (0, 2, 4, 6):
        x = x @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
        if i < 6:
            x = torch.nn.functional.elu(x)
    return x.numpy().astype(np.float32)


def make(d, n=None):
    os.makedirs(d, exist_ok=True)
    o = T._obs()[: int(n) if n else None]
    o.tofile(os.path.join(d, "obs.bin"))
    reference(o).tofile(os.path.join(d, "ref.bin"))
    if os.path.exists(ONNX):
        import onnxruntime as ort
        s = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
        nm = s.get_inputs()[0].name
        np.concatenate([s.run(None, {nm: o[i:i + 1]})[0] for i in range(len(o))]).astype(np.float32).tofile(
            os.path.join(d, "ref_onnx.bin"))
    print(json.dumps({"records": len(o), "dir": d}))


def stats(y, r):
    rel = float(np.linalg.norm(y - r) / np.linalg.norm(r))
    cos = (y * r).sum(1) / (np.linalg.norm(y, axis=1) * np.linalg.norm(r, axis=1) + 1e-30)
    return {"max_abs": float(np.abs(y - r).max()), "rel_l2": rel, "min_cos": float(cos.min())}


def cmp(d, outs):
    r = np.fromfile(os.path.join(d, "ref.bin"), np.float32).reshape(-1, T.ACT_DIM)
    ro = os.path.join(d, "ref_onnx.bin")
    for p in outs:
        y = np.fromfile(p, np.float32).reshape(-1, T.ACT_DIM)
        assert y.shape == r.shape, (p, y.shape, r.shape)
        s = stats(y, r)
        s["pass_fp32"] = s["max_abs"] <= 1e-5
        s["pass_lowp"] = s["rel_l2"] <= 1e-3 or s["min_cos"] >= 0.9999
        if os.path.exists(ro):
            s["vs_onnx"] = stats(y, np.fromfile(ro, np.float32).reshape(-1, T.ACT_DIM))
        print(json.dumps({"out": os.path.basename(p), **s}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        cmp(sys.argv[2], sys.argv[3:])
