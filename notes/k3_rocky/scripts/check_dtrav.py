"""check_dtrav.py: A1 golden check of the k3-rocky DINOv2-S traversability plans (models/dinov2_trav.py).

  check_dtrav.py make DIR [N]           DIR/img.bin (N val frames at MB_DTRAV_H x MB_DTRAV_W, fp32 [N, 3, H, W], default
                                        all 64 of MB_DTRAV_IMAGES), DIR/in1.bin (the first frame, for timing) and
                                        DIR/ref.bin (fp32 PyTorch outputs per frame: trav [h*w] then feat [384*h*w])
  check_dtrav.py cmp DIR OUT.bin [...]  compare mb-interp `run --in DIR/img.bin --out OUT.bin` outputs (one record per
                                        frame, no --iters) with ref.bin, per output: max-abs, rel-L2, worst-frame cosine

Bar (handoff): fp16 cosine >= 0.9999 on trav and feat (rel-L2 <= 1e-3 also accepted). The head is the fixed-seed
initialisation (MB_DTRAV_HEAD unset), so trav is a coverage / accuracy probe, not a trained output."""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models"))
import dinov2_trav as M  # noqa: E402


def make(d, n=None):
    os.makedirs(d, exist_ok=True)
    fr = M.frames(int(n) if n else 10 ** 6)
    m = M.get_model()
    img = torch.cat(fr).numpy().astype(np.float32)
    img.tofile(f"{d}/img.bin")
    img[:1].tofile(f"{d}/in1.bin")
    refs = []
    with torch.no_grad():
        for x in fr:
            t, f = m(x)
            refs.append(np.concatenate([t.numpy().ravel(), f.numpy().ravel()]))
    np.stack(refs).astype(np.float32).tofile(f"{d}/ref.bin")
    h, w = M.H // 14, M.W // 14
    json.dump({"n": len(fr), "H": M.H, "W": M.W, "trav": h * w, "feat": int(f.numel())}, open(f"{d}/meta.json", "w"))
    print(json.dumps({"records": len(fr), "dir": d, "H": M.H, "W": M.W}))


def stats(y, r):
    rel = float(np.linalg.norm(y - r) / np.linalg.norm(r))
    cos = (y * r).sum(1) / (np.linalg.norm(y, axis=1) * np.linalg.norm(r, axis=1) + 1e-30)
    return {"max_abs": float(np.abs(y - r).max()), "rel_l2": rel, "min_cos": float(cos.min())}


def cmp(d, outs):
    mt = json.load(open(f"{d}/meta.json"))
    nt, nf = mt["trav"], mt["feat"]
    r = np.fromfile(f"{d}/ref.bin", np.float32).reshape(-1, nt + nf)
    for p in outs:
        y = np.fromfile(p, np.float32).reshape(-1, nt + nf)
        assert y.shape == r.shape, (p, y.shape, r.shape)
        s = {"trav": stats(y[:, :nt], r[:, :nt]), "feat": stats(y[:, nt:], r[:, nt:])}
        s["pass"] = all(v["min_cos"] >= 0.9999 or v["rel_l2"] <= 1e-3 for v in (s["trav"], s["feat"]))
        print(p, json.dumps(s))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        cmp(sys.argv[2], sys.argv[3:])
