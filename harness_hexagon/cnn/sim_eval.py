"""Calibrate (A15 32-sample bank) and evaluate the static W8A8 cnn model (bit-exact integer sim) on the A17 eval sets.
  sim_eval.py yolo|dronet [opts as k=v] -> prints metric; writes raw outputs npz under /scratch2/dima/ventuno_qnn252/cnn/sim"""
import json, os, pickle, re, subprocess, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_ir import build_ir
from cnn_q import QModel

A = os.environ.get("MBB_CNN_DATA", "/scratch2/dima/vsros_sweep/a9_ventuno")      # cal banks a15/, eval sets a17/, yolo_eval/
ONNX = os.environ.get("MBB_CNN_ONNX", "/scratch2/dima/vsros_sweep/a7_riscv/onnx")
OUT = os.environ.get("MBB_CNN_SIM", "/scratch2/dima/ventuno_qnn252/cnn/sim")
torch.set_num_threads(16)


def bank(net):
    d = f"{A}/a15/{'yolov8_nano' if net == 'yolo' else 'dronet'}/cal"
    S = 160 if net == "yolo" else 112
    return np.stack([np.fromfile(f"{d}/c{i:02d}.raw", np.float32).reshape(3, S, S) for i in range(32)])


def evalset(net):
    if net == "yolo":
        return np.load(f"{A}/yolo_eval/x160.npz")["x"][:, 0]
    return np.stack([np.fromfile(f"{A}/a17/dronet/raw112/i{i:03d}.raw", np.float32).reshape(3, 112, 112) for i in range(200)])


def calib(net, G, xs):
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


def setup(net, opts):
    onnx = f"{ONNX}/{'yolov8_nano' if net == 'yolo' else 'dronet'}.fp32.onnx"
    xs = bank(net)
    G, T, ir = build_ir(onnx, xs[:1])
    cp = f"{OUT}/{net}_calrng.pkl"
    if os.path.exists(cp):
        rng, rngc = pickle.load(open(cp, "rb"))
    else:
        rng, rngc = calib(net, G, xs)
        pickle.dump((rng, rngc), open(cp, "wb"))
    return G, ir, QModel(ir, rng, rngc, opts)


def run_all(net, G, qm, X, bs=50):
    ys, yf = [], []
    for i in range(0, len(X), bs):
        o = qm.run(X[i:i + bs])
        if net == "yolo":
            outs = []
            for d in qm.ir:
                if d.get("graph_out"):
                    outs.append(np.concatenate([o[t] for t in d["srcs"]], 1).reshape(len(X[i:i + bs]), -1))
            ys.append(np.concatenate(outs, 1))
        else:
            ys.append(np.concatenate([o["output0"], o["output1"]], 1))
    return np.concatenate(ys)


def metric(net, y, tag):
    if net == "yolo":
        rp = f"{OUT}/raw_{tag}.npz"
        np.savez(rp, y=y.astype(np.float32), mode=tag)
        Y = "/scratch2/dima/vsros_sweep/a11_yolo"
        out = subprocess.run(["/scratch2/dima/k3_rt/venv/bin/python", "-I", f"{Y}/scripts/coco_eval.py",
                              f"{Y}/data/coco_val2017_500/annotations/instances_val2017.json", f"{A}/yolo_eval/x160.npz", "160", rp],
                             capture_output=True, text=True, cwd=f"{Y}/scripts").stdout
        m = re.search(r'"mAP50_95": ([\d.]+), "mAP50": ([\d.]+)', out)
        return 100 * float(m.group(1))
    r = np.load(f"{A}/a17/dronet/ref_dronet.npy")
    np.save(f"{OUT}/raw_{tag}.npy", y)
    return float(np.linalg.norm(y.astype(np.float64) - r) / np.linalg.norm(r))


if __name__ == "__main__":
    net = sys.argv[1]
    opts = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:] if "=" in a)}
    tag = net + "".join(f"_{k}{v:g}" for k, v in opts.items())
    G, ir, qm = setup(net, opts)
    X = evalset(net)
    y = run_all(net, G, qm, X)
    print("SIM", tag, "metric", metric(net, y, tag))
    pickle.dump(qm, open(f"{OUT}/qm_{tag}.pkl", "wb"))
