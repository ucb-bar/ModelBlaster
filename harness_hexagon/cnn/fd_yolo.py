#!/usr/bin/env python3
"""forest_dog YOLOv8n (Kris's VENTUNO export: yolo.onnx, images [1, 3, 192, 320] in [0, 1], outputs boxes [1, 64, 1260] /
scores [1, 80, 1260] = per-level head convs flattened and concatenated over 24x40 + 12x20 + 6x10 anchors) on the static
W8A8 cnn recipe (htp-qnn252-cnn, Q374: cnn_ir -> cnn_q.QModel default options -> cnn_plan), calibrated on her 40 cal frames.

  fd_yolo.py sim OUTDIR [k=v opts]   calibrate (max ranges, her cal frames), bit-exact integer sim on her 24 eval frames;
                                      writes OUTDIR/qm.pkl, OUTDIR/sim_eval.bin (packed [boxes | scores] fp32 per record)
  fd_yolo.py raw OUTDIR X.npz OUT.bin  sim on the frames of X.npz["x"] ([N, 3, 192, 320])
"""
import os, pickle, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_ir import build_ir
from cnn_q import QModel

K = "/scratch2/kris/vq_loop/models/yolo"
ONNX = f"{K}/yolo.onnx"
H, W = 192, 320
torch.set_num_threads(int(os.environ.get("FD_THREADS", "8")))


def frames(kind, n):
    return np.stack([np.fromfile(f"{K}/in/{kind}{i:02d}/images.raw", np.float32).reshape(3, H, W) for i in range(n)])


def calib(G, xs):
    rng, rngc = {}, {}
    for i in range(0, len(xs), 8):
        T = G.run(xs[i:i + 8])
        for k, v in T.items():
            if v.is_floating_point() and v.dim() >= 2 and k not in G.init:
                lo, hi = float(v.min()), float(v.max())
                a, b = rng.get(k, (lo, hi))
                rng[k] = (min(a, lo), max(b, hi))
                if v.dim() == 4:
                    lc = v.amin((0, 2, 3)).double().numpy(); hc = v.amax((0, 2, 3)).double().numpy()
                    a, b = rngc.get(k, (lc, hc))
                    rngc[k] = (np.minimum(a, lc), np.maximum(b, hc))
    return rng, rngc


def flat_outputs(qm, o, n):
    """graph outputs in the export's layout: per flatout record [n, C, sum H W], concatenated in graph output order"""
    ys = []
    for d in qm.ir:
        if d["op"] == "flatout":
            ys.append(np.concatenate([o[t].reshape(n, o[t].shape[1], -1) for t in d["srcs"]], 2).reshape(n, -1))
    return np.concatenate(ys, 1)


def run_all(qm, X, bs=8):
    return np.concatenate([flat_outputs(qm, qm.run(X[i:i + bs]), len(X[i:i + bs])) for i in range(0, len(X), bs)])


def main():
    cmd, od = sys.argv[1], sys.argv[2]
    os.makedirs(od, exist_ok=True)
    if cmd == "sim":
        opts = {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:] if "=" in a)}
        xc = frames("cal", 40)
        G, T, ir = build_ir(ONNX, xc[:1])
        rng, rngc = calib(G, xc)
        qm = QModel(ir, rng, rngc, opts)
        X = frames("eval", 24)
        y = run_all(qm, X)
        y.astype(np.float32).tofile(f"{od}/sim_eval.bin")
        pickle.dump(qm, open(f"{od}/qm.pkl", "wb"))
        print("sim", od, opts, "records", len(y), "floats/record", y.shape[1])
    elif cmd == "raw":
        qm = pickle.load(open(f"{od}/qm.pkl", "rb"))
        X = np.load(sys.argv[3])["x"]
        run_all(qm, X).astype(np.float32).tofile(sys.argv[4])


if __name__ == "__main__":
    main()
