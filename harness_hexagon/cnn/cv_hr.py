"""Pick the calibration-range headroom (hr) without evaluation data: 2-fold split of the A15 32-sample calibration bank
(ranges from one half, output rel-L2 vs fp32 on the other half, both folds), smallest mean error wins.
  cv_hr.py yolo|dronet [extra opts k=v]"""
import sys, numpy as np
import sim_eval as S
from cnn_ir import build_ir
from cnn_q import QModel

net = sys.argv[1]
extra = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}
xs = S.bank(net)
onnx = f"{S.ONNX}/{'yolov8_nano' if net == 'yolo' else 'dronet'}.fp32.onnx"
G, T, ir = build_ir(onnx, xs[:1])
halves = [np.arange(0, 16), np.arange(16, 32)]
ref = {}
def fout(X):
    T = G.run(X)
    if net == "yolo":
        return np.concatenate([T[o].numpy().reshape(len(X), -1) for o in G.outputs], 1)
    return np.concatenate([T["output0"].numpy(), T["output1"].numpy()], 1)
res = {}
for hr in (1.0, 1.1, 1.25, 1.5, 1.75, 2.0):
    errs = []
    for a, b in ((0, 1), (1, 0)):
        rng, rngc = S.calib(net, G, xs[halves[a]])
        _, _, ir2 = build_ir(onnx, xs[:1])
        qm = QModel(ir2, rng, rngc, dict(extra, hr=hr))
        y = S.run_all(net, G, qm, xs[halves[b]], bs=8)
        f = fout(xs[halves[b]])
        errs.append(np.linalg.norm(y - f) / np.linalg.norm(f))
    res[hr] = float(np.mean(errs))
    print(f"CVHR {net} {extra} hr {hr}: rel-L2 {res[hr]:.4f} (folds {errs[0]:.4f} {errs[1]:.4f})", flush=True)
print("CVHR best", min(res, key=res.get))
