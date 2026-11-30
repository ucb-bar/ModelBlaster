"""PREDECLARE A26 task-level check for the FireSim Gemmini Q31 builds (host side).

Per build: the declared subset (inputs + fp32 reference outputs), the host goldens from the build's own IR through the
bit-exact walker (a21lib, extended with elu_s8; fp32 builds through the PyTorch module), and the task metric.

Subsets (declared before any FireSim output is scored):
  yolov8 rungs      COCO val2017 first 500 by id (A11 list) -> every 10th by position: positions 0, 10, ..., 490
                    (50 images), each rung at its own input size (A11 letterbox tensors a11_yolo/out/x<S>.npz).
                    fp32 = A11's PyTorch raw head outputs (fp32_torch.npz) on the same 50.
  dronet, dronet_se IDSIA labelled held-out segments 011 + 012 (A7 arrays, 12,251 frames after the unreadable frame
                    7200): 500 frames at kept positions round(linspace(0, 12250, 500)); fp32 = the checkpoint (A21
                    dronet_fp32_idsia.npy) on the same 500; A21 bars RMSE <= 1.05 x fp32, EVA >= fp32 - 0.02.
  dronet _sb.._sg   the A17 set itself (200 IDSIA val frames, a9_ventuno/a17/dronet/x<S>.npy, first 8 = A8 held-out),
                    fp32 refs ref_<m>.npy; bar pooled rel-L2 <= 0.05 (A21 keeps it for the seeded rungs).
  mlp rungs         the full A17 set, not a subset (an mlp inference is < 0.6 ms on the Gemmini hart): the 8
                    held-out (real_obs16 held) + all 1,600 non-calibration observations (s_realcal_realall held);
                    fp32 = the module (torch.manual_seed(0); get_model(), one model per process); bars held mean
                    rel-L2 <= 0.05 AND pooled rel-L2 (1,600) <= 0.05. (A 200-of-1,600 subset was tried first and not
                    used: every 8th position gives pooled 0.054 for _sa vs 0.045 on all 1,600, so it is not
                    representative; the pooled metric is dominated by a few reset / command-change transients.)
  fastdepth (A25 mixed int8/fp16, 224)  NYU val 654 in fd_common.load_val order -> positions round(linspace(0, 653, 50))
                    (50 frames), RoSE protocol (per-image metrics, prediction clamped to [0.5, 10] m); fp32 = the
                    trained checkpoint (epoch12) on the same 50; bar d1 >= fp32 d1 - 0.02. Run as several chunk ELFs
                    on AWS F2 (Dima 2026-11-30: all 50 frames).
"""
from __future__ import annotations

import importlib
import json
import os
import sys

import numpy as np

A26 = "/scratch/dima/vsros_sweep_a26"
ZCS = f"{A26}/zcs"
MB = f"{ZCS}/modelblaster"
os.environ.setdefault("A21_MB", MB)
os.environ.setdefault("A21_WALK_THREADS", "8")
os.environ.setdefault("A21_EXACT_F16", "1")     # fp16 convs in the golden simulator's own order (bit-exact goldens)
for p in (ZCS, "/scratch/dima/vsros_sweep_a21/scripts"):
    if p not in sys.path:
        sys.path.insert(0, p)
import a21lib as L  # noqa: E402

Y11 = "/scratch2/dima/vsros_sweep/a11_yolo"
YRAW = "/scratch/dima/vsros_sweep_spill/a11_yolo_out/raw"
A17D = "/scratch2/dima/vsros_sweep/a9_ventuno/a17/dronet"
A7 = "/scratch2/dima/vsros_sweep/a7_riscv/a21"
MLPD = "/scratch2/dima/vsros_sweep/a11_mlp/data"

YOLO_S = {"yolov8_nano_sc": 128, "yolov8_nano": 160, "yolov8_nano_se": 192, "yolov8_nano_sf": 224,
          "yolov8_nano_sh": 320}
YOLO_FP32_RAW = {"yolov8_nano": f"{YRAW}/fp32_torch.npz", "yolov8_nano_sc": f"{YRAW}/rungs/sc_fp32_torch.npz",
                 "yolov8_nano_se": f"{YRAW}/rungs/se_fp32_torch.npz", "yolov8_nano_sf": f"{YRAW}/rungs/sf_fp32_torch.npz",
                 "yolov8_nano_sh": f"{YRAW}/rungs/sh_fp32_torch.npz"}
DRONET_RUNG_S = {"dronet_sb": 48, "dronet_sc": 64, "dronet_sd": 80, "dronet_sf": 128, "dronet_sg": 144}
FP32_BUILDS = ("mlp_control", "mlp_control_sd")
YOLO_POS = np.arange(0, 500, 10)
MLP_POOL_POS = np.arange(1600)


def netof(b):
    """build id -> network: '<net>' or '<net>.<variant>' (e.g. fastdepth.mixed = A25 mixed int8/fp16)."""
    return b.split(".", 1)[0]


def family(m):
    m = netof(m)
    if m == "fastdepth":
        return "fastdepth"
    if m.startswith("yolov8"):
        return "yolo"
    if m in ("dronet", "dronet_se"):
        return "dronet_task"
    if m.startswith("dronet"):
        return "dronet_rung"
    if m.startswith("mlp_control"):
        return "mlp"
    raise KeyError(m)


def quant_of(m):
    if "." in m:
        return m.split(".", 1)[1]
    return "fp32" if m in FP32_BUILDS else "int8"


def gen_dir(m):
    return f"{MB}/examples/{netof(m)}/{quant_of(m)}/generated"


def load_build(m):
    return L.load_ir(gen_dir(m))


# ------------------------------------------------------------------ subsets
def subset(m):
    """(X float32 (N, C, H, W) or (N, D), info dict with whatever the scorer needs)."""
    f = family(m)
    m = netof(m)
    if f == "fastdepth":
        C = fd_common()
        rgb, gt, _ = C.load_val(654)
        pos = np.round(np.linspace(0, 653, 50)).astype(int)
        X = rgb[pos].astype(np.float32)
        return X, dict(gt=gt[pos], pos=pos.tolist(), fp32=fd_fp32(X))
    if f == "yolo":
        S = YOLO_S[m]
        z = np.load(f"{Y11}/out/x{S}.npz")
        X = z["x"][YOLO_POS].reshape(len(YOLO_POS), 3, S, S).astype(np.float32)
        return X, dict(meta=z["meta"][YOLO_POS], S=S, pos=YOLO_POS.tolist())
    if f == "dronet_task":
        x = np.load(f"{A7}/idsia_val112_x.npy", mmap_mode="r")
        y = np.load(f"{A7}/idsia_val112_y.npy").astype(np.float64).reshape(-1)
        keep = np.ones(len(y), bool)
        keep[7200] = False
        kept = np.flatnonzero(keep)
        sel = kept[np.round(np.linspace(0, len(kept) - 1, 500)).astype(int)]
        X = np.asarray(x[sel], np.float32).reshape(len(sel), 3, 112, 112)
        fp = np.load("/scratch/dima/vsros_sweep_a21/out/dronet_fp32_idsia.npy")[sel]
        return X, dict(y=y[sel], fp32=fp, idx=sel.tolist())
    if f == "dronet_rung":
        S = DRONET_RUNG_S[m]
        X = np.load(f"{A17D}/x{S}.npy").reshape(-1, 3, S, S).astype(np.float32)
        return X, dict(fp32=np.load(f"{A17D}/ref_{m}.npy").astype(np.float64))
    if f == "mlp":
        H = np.load(f"{MLPD}/real_obs16.npz")["held"].astype(np.float32)
        P = np.load(f"{MLPD}/s_realcal_realall.npz")["held"].astype(np.float32)[MLP_POOL_POS]
        X = np.concatenate([H.reshape(len(H), -1), P.reshape(len(P), -1)])
        return X, dict(n_held=len(H), fp32=mlp_fp32(m, X))
    raise KeyError(m)


FD_SCRIPTS = "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts"


def fd_common():
    if FD_SCRIPTS not in sys.path:
        sys.path.insert(0, FD_SCRIPTS)
    import fd_common as C
    return C


def _fd_fp32_inproc(X):
    """RoSE eval_fp32.py's model: trained checkpoint epoch12 (A14 / A21 fp32 arm)."""
    import torch
    os.environ["FD_CKPT"] = "epoch12"
    C = fd_common()
    C.apply_trained_env()
    sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/soc/sw/xpu-rt/zephyr-chipyard-sw")
    for k in [k for k in sys.modules if k.startswith("modelblaster")]:
        del sys.modules[k]
    from modelblaster.models import fastdepth as fdm
    model = fdm.get_model()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[s:s + 8])).numpy()[:, 0] for s in range(0, len(X), 8)])


def fd_fp32(X):
    import hashlib
    import subprocess
    X = np.ascontiguousarray(X, np.float32)
    key = hashlib.md5(X.tobytes()).hexdigest()[:12]
    d = f"{A26}/work/fp32"
    os.makedirs(d, exist_ok=True)
    out = f"{d}/fastdepth_{key}.npy"
    if not os.path.exists(out):
        xin = f"{d}/fastdepth_{key}_x.npy"
        np.save(xin, X)
        code = ("import sys, numpy as np; sys.path.insert(0, %r); import a26lib as A; "
                "np.save(%r, A._fd_fp32_inproc(np.load(%r)))" % (os.path.dirname(os.path.abspath(__file__)), out, xin))
        subprocess.run([sys.executable, "-c", code], check=True)
        os.remove(xin)
    return np.load(out)


def fd_d1(pred, info):
    C = fd_common()
    return C.aggregate([C.per_image(pred[i], info["gt"][i]) for i in range(len(pred))])


def _mlp_fp32_inproc(m, X):
    import torch
    mod = importlib.import_module(f"modelblaster.models.{m}")
    torch.manual_seed(0)
    net = mod.get_model().eval()
    with torch.no_grad():
        return np.stack([net(torch.from_numpy(x[None])).numpy().reshape(-1) for x in X]).astype(np.float64)


def mlp_fp32(m, X):
    """fp32 module outputs, each model in its own process: the mlp rung modules share a base module, so building a
    second one in the same process changes the first (A17's a17_mlp.py runs one network per process for this reason)."""
    import hashlib
    import subprocess
    X = np.ascontiguousarray(X, np.float32)
    key = hashlib.md5(X.tobytes()).hexdigest()[:12]
    d = f"{A26}/work/fp32"
    os.makedirs(d, exist_ok=True)
    out = f"{d}/{m}_{key}.npy"
    if not os.path.exists(out):
        xin = f"{d}/{m}_{key}_x.npy"
        np.save(xin, X)
        code = ("import sys, numpy as np; sys.path.insert(0, %r); import a26lib as A; "
                "np.save(%r, A._mlp_fp32_inproc(%r, np.load(%r)))" % (os.path.dirname(os.path.abspath(__file__)),
                                                                       out, m, xin))
        subprocess.run([sys.executable, "-c", code], check=True)
        os.remove(xin)
    return np.load(out)


# ------------------------------------------------------------------ host goldens
def _exec(g, W, A):
    """a21lib.exec_ops plus elu_s8 (extract_graph's simulator, batched)."""
    for op in g["ops"]:
        if op.get("fused_into"):
            continue
        if op["op"] == "elu_s8":
            q = op["quant"]
            a0 = A[op["inputs"][0]]
            fv = a0.astype(np.float32) * np.float32(q["scale_in"])
            alpha = np.float32(q.get("alpha", 1.0))
            e = np.where(fv > 0, fv, alpha * (np.exp(fv) - np.float32(1.0))).astype(np.float32)
            v = np.clip(np.round(e / np.float32(q["scale_out"])).astype(np.int32), q["activation_min"],
                        q["activation_max"])
            A[op["outputs"][0]] = v.astype(np.int8)
        else:
            L.exec_ops(g, W, [op], A, keep=True)
    return A


def golden_from_q(g, W, xq):
    """xq: int8 input codes (N, ...). Returns (N, OUT) in the build's output element type (outputs concatenated in
    graph order, as test_golden.bin)."""
    A = _exec(g, W, {g["input"]["tensor"]: xq})
    return np.concatenate([A[t].reshape(len(xq), -1) for t in g["output"]["tensors"]], 1)


def quant_in(g, X):
    return L.quant_input(g, X)


def fp32_golden(m, X):
    return mlp_fp32(m, X).astype(np.float32)


def host_goldens(m, X, bs=25):
    """(input codes as stored in the ELF, goldens as stored in the ELF)."""
    if m in FP32_BUILDS:
        return X.astype(np.float32), fp32_golden(m, X)
    g, W = load_build(m)
    tin = g["input"]["tensor"]
    shp = g["tensors"][tin]["shape"]
    xq = quant_in(g, X.reshape(len(X), *shp[1:]))
    out = [golden_from_q(g, W, xq[s:s + bs]) for s in range(0, len(xq), bs)]
    return xq, np.concatenate(out)


def dequant_outputs(m, Y):
    """Y (N, OUT) element codes -> float32 per output tensor, concatenated."""
    if m in FP32_BUILDS:
        return Y.astype(np.float32)
    g, _ = load_build(m)
    parts, off = [], 0
    for t in g["output"]["tensors"]:
        n = int(np.prod(g["tensors"][t]["shape"][1:]))
        parts.append(L.deq(g, t, Y[:, off:off + n]).reshape(len(Y), n))
        off += n
    return np.concatenate(parts, 1)


# ------------------------------------------------------------------ scoring
def rel_l2_pooled(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def rel_l2_mean(a, b):
    a = np.asarray(a, np.float64).reshape(len(a), -1); b = np.asarray(b, np.float64).reshape(len(b), -1)
    return float(np.mean(np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-30)))


def coco_map(m, Yf, info, tag, workdir):
    import subprocess
    os.makedirs(workdir, exist_ok=True)
    xp = f"{workdir}/x{info['S']}_a26sub.npz"
    if not os.path.exists(xp):
        np.savez(xp, x=np.zeros((len(info["meta"]), 1, 1, 1, 1), np.float32), meta=info["meta"])
    raw = f"{workdir}/{m}__{tag}.npz"
    np.savez(raw, y=np.asarray(Yf, np.float32))
    py = "/scratch2/dima/k3_rt/venv/bin/python"
    r = subprocess.run([py, "-I", f"{Y11}/scripts/coco_eval.py",
                        f"{Y11}/data/coco_val2017_500/annotations/instances_val2017.json", xp, str(info["S"]), raw],
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="8"))
    line = [l for l in r.stdout.splitlines() if l.startswith("A11MAP")]
    if not line:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    os.remove(raw)
    d = json.loads(line[0][7:])
    return 100 * d["mAP50_95"], 100 * d["mAP50"]


def dronet_task(o, info):
    y = info["y"]

    def m(v):
        v = np.asarray(v, np.float64)
        return float(np.sqrt(np.mean((v - y) ** 2))), float(1 - np.var(y - v) / np.var(y))
    return m(o[:, 0])


def score(m, Yf, info, tag, workdir):
    """Yf: (N, OUT) float32 dequantised outputs. Returns dict(metric, value, fp32, bar, passed, extra)."""
    f = family(m)
    m = netof(m)
    fin = bool(np.isfinite(Yf).all())
    if f == "fastdepth":
        ev = fd_d1(np.asarray(Yf, np.float32).reshape(len(Yf), 224, 224), info)
        return dict(metric="NYU d1 (50 val)", value=ev["d1"], extra=dict(rel=ev["rel"], rmse=ev["rmse"]), finite=fin)
    if f == "yolo":
        v, v50 = coco_map(m, Yf, info, tag, workdir)
        return dict(metric="COCO mAP50-95 (50 img)", value=v, extra=dict(mAP50=v50), finite=fin)
    if f == "dronet_task":
        r, e = dronet_task(Yf, info)
        return dict(metric="steer RMSE / EVA (500 IDSIA)", value=(r, e), finite=fin,
                    extra=dict(rel_l2_vs_fp32=rel_l2_pooled(Yf, info["fp32"]),
                               coll_agree_vs_fp32=float(np.mean((Yf[:, 1] > 0.5) == (info["fp32"][:, 1] > 0.5)))))
    if f == "dronet_rung":
        return dict(metric="pooled rel-L2 vs fp32 (200 IDSIA)", value=rel_l2_pooled(Yf, info["fp32"]), finite=fin)
    if f == "mlp":
        h = info["n_held"]
        return dict(metric="rel-L2 vs fp32 (held-8 mean / pooled-1600)",
                    value=(rel_l2_mean(Yf[:h], info["fp32"][:h]), rel_l2_pooled(Yf[h:], info["fp32"][h:])), finite=fin)
    raise KeyError(m)


def fp32_reference(m, info, workdir):
    """The fp32 metric on the same subset (and the bar derived from it)."""
    f = family(m)
    m = netof(m)
    if f == "fastdepth":
        ev = fd_d1(info["fp32"], info)
        return dict(value=ev["d1"], extra=dict(rel=ev["rel"]), bar=ev["d1"] - 0.02, rule="d1 >= fp32 d1 - 0.02")
    if f == "yolo":
        Y = np.load(YOLO_FP32_RAW[m])["y"][YOLO_POS]
        v, v50 = coco_map(m, Y, info, "fp32", workdir)
        return dict(value=v, extra=dict(mAP50=v50), bar=v - 1.0, rule="mAP50-95 >= fp32 - 1.0")
    if f == "dronet_task":
        r, e = dronet_task(info["fp32"], info)
        return dict(value=(r, e), bar=(1.05 * r, e - 0.02), rule="RMSE <= 1.05 x fp32 AND EVA >= fp32 - 0.02")
    if f == "dronet_rung":
        return dict(value=0.0, bar=0.05, rule="pooled rel-L2 <= 0.05")
    if f == "mlp":
        return dict(value=(0.0, 0.0), bar=(0.05, 0.05), rule="held mean rel-L2 <= 0.05 AND pooled <= 0.05")


def passes(m, s, ref):
    f = family(m)
    if not s["finite"]:
        return False
    if f in ("yolo", "fastdepth"):
        return s["value"] >= ref["bar"]
    if f == "dronet_task":
        return s["value"][0] <= ref["bar"][0] and s["value"][1] >= ref["bar"][1]
    if f == "dronet_rung":
        return s["value"] <= ref["bar"]
    if f == "mlp":
        return s["value"][0] <= 0.05 and s["value"][1] <= 0.05
