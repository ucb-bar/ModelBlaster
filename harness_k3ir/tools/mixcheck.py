#!/usr/bin/env python3
"""k3-mixcheck: accuracy check for mixing k3ir numerics within one network on the SpacemiT K3.

Per op group (vsros_sweep A9 K3 final-round groups, Q458: work/groups.json) a network runs either the default int8
path (k3ir int8_mixed: dynamic per-row int8 activations, per-channel int8 weights, binary16 storage elsewhere) or
--dc 16 (W8A16: binary16 activations x int8 weights on the A100 vfwmadot, kern_dconv.c). Host model: dc_walk.walk with
the dc chains restricted to the mix (byte-exact to the board for both kinds; the dc loop with no chains is
byte-identical to f16_ir.walk). A dc chain belongs to the group of its linear op (the direct conv runs inside it).

Stages (results under $MIXCHECK_OUT, default /scratch2/dima/k3_mixcheck/results):
  prep NET...                      cache inputs and fp32 references (npy, mmap-able)
  sens NET [--gran group|chain]    base (all int8), all-dc16 and every single-unit switch: A17 metric, pooled rel-L2
                                   vs fp32, and the Gram matrix of the per-unit output perturbations
  valid NET [--random K]           exact evaluation of random and greedy joint mixes (validation of the predictor)
  fit                              predictor validation over all networks, declared margins -> model.json
  lincon NET                       the gate as one linear row over per-unit binaries (for CP-SAT)
  check NET MIX [--exact]          predicted (and exact) error of a mix, budget, pass/fail
  pareto NET                       enumerate mixes: predicted error per mix, allowed set, linear constraint
MIX: one digit per Q458 group, the numerics option of that group: 0 = int8_mixed (default), 1 = dc16,
     2 = static per-tensor int8 (Q481; needs its host golden, see STATIC below); or 'none', 'all' (= all dc16),
     'all2', 'g:1,3' (dc16 group indices), 'g2:1,3' (static group indices). With --gran chain: a 0/1 string over the
     dc chains, or 'c:<linear op>,...'.
A unit is one (group, option != 0) pair; a mix picks at most one option per group. Predictor P1 adds the
per-unit changes of squared output error (independent error energies), so it covers any number of options per group.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parent.parent / "gpu_eval" / "harness", HERE.parent.parent / "src", HERE.parent.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

A9 = "/scratch2/dima/vsros_sweep/a9_k3"
Y11 = "/scratch2/dima/vsros_sweep/a11_yolo"
A7 = "/scratch2/dima/vsros_sweep/a7_riscv/a21"
A21 = "/scratch/dima/vsros_sweep_a21"
FDS = "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts"
IDSIA = "/scratch2/dima/misc_sw/XPU-RT/datasets/idsia/extracted"
OUT = Path(os.environ.get("MIXCHECK_OUT", "/scratch2/dima/k3_mixcheck/results"))
CACHE = Path(os.environ.get("MIXCHECK_CACHE", "/scratch2/dima/k3_mixcheck/cache"))
GROUPS = os.environ.get("MIXCHECK_GROUPS", f"{A9}/work/groups.json")
FD_ENV = {"MODELBLASTER_FASTDEPTH_WIDTH_MULT": "1.0", "MODELBLASTER_FASTDEPTH_DECODER_CH": "512",
          "MODELBLASTER_FASTDEPTH_INPUT": "224", "MODELBLASTER_FASTDEPTH_SKIPS": "1",
          "MODELBLASTER_FASTDEPTH_PRETRAINED": "1",
          "MODELBLASTER_FASTDEPTH_CALIB": "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/data/calib32.npz",
          "MODELBLASTER_FASTDEPTH_CKPT": "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/data/ckpt_epoch12.pt"}

YOLO = {"yolov8_nano_sc": (128, "rungs/sc_"), "yolov8_nano": (160, ""), "yolov8_nano_se": (192, "rungs/se_"),
        "yolov8_nano_sf": (224, "rungs/sf_"), "yolov8_nano_sh": (320, "rungs/sh_")}
DRONET = {"dronet": 112, "dronet_sb": 48, "dronet_sc": 64, "dronet_sd": 80, "dronet_se": 112, "dronet_sf": 128,
          "dronet_sg": 144}
# A17 bars. yolo: mAP50-95 >= fp32 - 1.0 point (fp32 measured here on the same 500 images, = A11 RESULTS);
# fastdepth: d1 >= fp32 d1 - 0.02; dronet / dronet_se (A21 task metric, 112 px IDSIA 011+012, 12,251 frames):
# steer RMSE <= 1.05 x fp32 and EVA >= fp32 - 0.02; seeded dronet rungs: pooled rel-L2 (200 frames) <= 0.05.
# Every bar is written as a loss L (larger = worse) with a budget B: pass iff L <= B.


OPTIONS = {0: "int8_mixed", 1: "dc16", 2: "static_int8"}
# static per-tensor int8 (Q481, built by the k3-kern-m5 agent): a host golden walker plugs in here. It must provide
#   static_units(m, ir, groups) -> {group index: [op indices]} (groups where the static path applies) and
#   walk(ir, inputs, dc_ops, static_ops, one_by_one) -> outputs (byte-exact to the board for the mixed assignment).
# Until it exists, option 2 has no units and requesting it raises.
STATIC = None
try:  # optional module, absent until the static path's host golden lands
    import static_walk as STATIC  # type: ignore  # noqa: F401
except ImportError:
    STATIC = None


def net_kind(m):
    if m in YOLO:
        return "yolo"
    if m == "fastdepth":
        return "fd"
    if m in ("dronet", "dronet_se"):
        return "dronet_a21"
    if m in DRONET:
        return "dronet_a17"
    if m.startswith("mlp_control"):
        return "mlp"
    raise KeyError(m)


def load_ir_m(m):
    from mbir import load_ir
    return load_ir(f"{A9}/ir/{m}/mixed_nhwc")


# ------------------------------------------------------------------ units (groups / chains) and mixes
def unit_map(m, ir, gran="group", one_by_one=True, options=(1, 2)):
    """-> dict(groups=[[a,b)...] (walker units), units=[{label, group, opt, ops}], straddle=[...])"""
    import dc_walk
    ch = dc_walk.chains(ir, 16, one_by_one)
    G = json.load(open(GROUPS))[m]["groups"]

    def gof(op):  # walker unit u = IR op u - 1 (unit 0 is glue)
        return next(i for i, (a, b) in enumerate(G) if a <= op + 1 < b)
    straddle = [dict(linear=k, im2col_group=gof(k - 2), linear_group=gof(k)) for k in sorted(ch) if gof(k - 2) != gof(k)]
    st = STATIC.static_units(m, ir, G) if (STATIC is not None and 2 in options) else {}
    if gran == "chain":
        units = [dict(label=f"c{k}", group=gof(k), opt=1, ops=[k]) for k in sorted(ch)]
    else:
        units = []
        for gi in range(len(G)):
            ops = sorted(k for k in ch if gof(k) == gi)
            if ops and 1 in options:
                units.append(dict(label=f"g{gi}:dc16", group=gi, opt=1, ops=ops))
            if st.get(gi):
                units.append(dict(label=f"g{gi}:static", group=gi, opt=2, ops=sorted(st[gi])))
    return dict(groups=G, units=units, straddle=straddle, n_chains=len(ch),
                static="available" if STATIC is not None else "pending host golden (Q481)")


def parse_mix(spec, um, gran="group"):
    """-> frozenset of unit indices (into um['units'])"""
    U = um["units"]
    if spec in ("none", ""):
        return frozenset()
    if spec in ("all", "all1", "all2"):
        o = 2 if spec == "all2" else 1
        return frozenset(i for i, u in enumerate(U) if u.get("opt", 1) == o)
    if gran == "group":
        if spec.startswith("g:") or spec.startswith("g2:"):
            o = 2 if spec.startswith("g2:") else 1
            want = {int(x): o for x in spec.split(":", 1)[1].split(",") if x}
        else:
            if len(spec) != len(um["groups"]) or set(spec) - set("012"):
                raise ValueError(f"mix '{spec}': need {len(um['groups'])} digits 0/1/2 (one per Q458 group)")
            want = {i: int(c) for i, c in enumerate(spec) if c != "0"}
        mix = frozenset(i for i, u in enumerate(U) if want.get(u["group"]) == u.get("opt", 1))
        got = {U[i]["group"] for i in mix}
        missing = sorted(g for g, o in want.items() if g not in got)
        if missing:   # option requested where it does not exist (no dc chain / no static path in that group)
            raise ValueError(f"mix '{spec}': option not available in groups {missing} "
                             f"(dc16 needs a dc chain; static needs its host golden: {um.get('static', '?')})")
        return mix
    if spec.startswith("c:"):
        ks = {int(x) for x in spec[2:].split(",") if x}
        return frozenset(i for i, u in enumerate(U) if u["ops"][0] in ks)
    if len(spec) != len(U) or set(spec) - set("01"):
        raise ValueError(f"mix '{spec}': need {len(U)} 0/1 digits (one per dc chain)")
    return frozenset(i for i, c in enumerate(spec) if c == "1")


def mix_str(mix, um, gran="group"):
    if gran == "group":
        gs = {um["units"][i]["group"]: um["units"][i].get("opt", 1) for i in mix}
        return "".join(str(gs.get(g, 0)) for g in range(len(um["groups"])))
    return "".join("1" if i in mix else "0" for i in range(len(um["units"])))


def valid_mix(mix, um):
    gs = [um["units"][i]["group"] for i in mix]
    return len(gs) == len(set(gs)) or um.get("gran") == "chain"


def mix_ops(mix, um):
    """-> (dc16 linear ops, static ops)"""
    if not valid_mix(mix, um):
        raise ValueError("a mix picks at most one option per group")
    U = um["units"]
    return (sorted(k for i in mix if U[i].get("opt", 1) == 1 for k in U[i]["ops"]),
            sorted(k for i in mix if U[i].get("opt", 1) == 2 for k in U[i]["ops"]))


# ------------------------------------------------------------------ data preparation (cached)
def _cache(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / name


def dronet_frames():
    va = sorted(f for g in (11, 12) for c in ("lc", "sc", "rc") for f in glob.glob(f"{IDSIA}/{g:03d}/videos/{c}/*.frames/*.jpg"))
    sp = lambda L, n: [L[i] for i in np.linspace(0, len(L) - 1, n).round().astype(int)]  # noqa: E731
    h8 = sp(va, 8)
    hs = set(h8)
    rest = [f for f in va if f not in hs]
    return h8 + sp(rest, 192)


def prep(m):
    import torch
    torch.set_num_threads(8)
    k = net_kind(m)
    if k == "yolo":
        s, pre = YOLO[m]
        if not _cache(f"{m}_x.npy").exists():
            z = np.load(f"{Y11}/out/x{s}.npz")
            np.save(_cache(f"{m}_x.npy"), z["x"])
            np.save(_cache(f"{m}_meta.npy"), z["meta"])
        if not _cache(f"{m}_fp32.npy").exists():
            np.save(_cache(f"{m}_fp32.npy"), np.load(f"{Y11}/out/raw/{pre}fp32_torch.npz")["y"].astype(np.float32))
    elif k == "fd":
        if not _cache("fastdepth_fp32.npy").exists():
            os.environ.update(FD_ENV)
            sys.path.insert(0, FDS)
            import fd_common as C
            from modelblaster.models import fastdepth as fdm
            rgb, gt, _ = C.load_val()
            np.save(_cache("fastdepth_x.npy"), rgb)
            np.save(_cache("fastdepth_gt.npy"), gt)
            torch.manual_seed(0)
            net = fdm.get_model().eval()
            Y = []
            with torch.no_grad():
                for s in range(0, len(rgb), 16):
                    Y.append(net(torch.from_numpy(rgb[s:s + 16])).numpy()[:, 0])
            np.save(_cache("fastdepth_fp32.npy"), np.concatenate(Y).astype(np.float32))
    elif k in ("dronet_a17", "dronet_a21"):
        if not _cache(f"{m}_a17_fp32.npy").exists():
            import importlib
            from PIL import Image
            from torchvision import transforms
            s = DRONET[m]
            t = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor()])
            X = np.stack([t(Image.open(p).convert("RGB")).numpy() for p in dronet_frames()])
            mod = importlib.import_module(f"modelblaster.models.{m}")
            torch.manual_seed(0)
            net = mod.get_model().eval()
            R = []
            with torch.no_grad():
                for x in X:
                    r = net(torch.from_numpy(x)[None])
                    r = torch.cat([q.reshape(-1) for q in r]) if isinstance(r, (list, tuple)) else r.reshape(-1)
                    R.append(r.numpy())
            np.save(_cache(f"{m}_a17_x.npy"), X.astype(np.float32))
            np.save(_cache(f"{m}_a17_fp32.npy"), np.array(R, np.float32))
    print("prep", m, "ok", flush=True)


def dataset(m, which=None):
    """-> dict(x=array-like [N, ...], ref=[N, D] fp32 reference, n=N, kind, extra...)"""
    k = net_kind(m)
    if k == "yolo":
        return dict(kind=k, x=np.load(_cache(f"{m}_x.npy"), mmap_mode="r"), ref=np.load(_cache(f"{m}_fp32.npy"), mmap_mode="r"),
                    meta=np.load(_cache(f"{m}_meta.npy")), size=YOLO[m][0])
    if k == "fd":
        return dict(kind=k, x=np.load(_cache("fastdepth_x.npy"), mmap_mode="r"), ref=np.load(_cache("fastdepth_fp32.npy"), mmap_mode="r"),
                    gt=np.load(_cache("fastdepth_gt.npy"), mmap_mode="r"))
    if k == "dronet_a21" and which != "a17":
        x = np.load(f"{A7}/idsia_val112_x.npy", mmap_mode="r")
        return dict(kind=k, x=x, ref=np.load(f"{A21}/out/dronet_fp32_idsia.npy").astype(np.float32),
                    y=np.load(f"{A7}/idsia_val112_y.npy").astype(np.float64).reshape(-1), bad=7200)
    return dict(kind="dronet_a17", x=np.load(_cache(f"{m}_a17_x.npy"), mmap_mode="r"),
                ref=np.load(_cache(f"{m}_a17_fp32.npy"), mmap_mode="r"))


# ------------------------------------------------------------------ yolo decode / NMS / COCO (A11 coco_eval.py, same code)
class _Coco:
    def __init__(self, S):
        import torch
        strides = (8, 16, 32)
        self.sizes = [S // s for s in strides]
        anchors, stride_t = [], []
        for s, n in zip(strides, self.sizes):
            sy, sx = torch.meshgrid(torch.arange(n) + 0.5, torch.arange(n) + 0.5, indexing="ij")
            anchors.append(torch.stack((sx, sy), -1).reshape(-1, 2))
            stride_t.append(torch.full((n * n, 1), float(s)))
        self.anchors = torch.cat(anchors).T
        self.stride_t = torch.cat(stride_t).T
        from ultralytics.data.converter import coco80_to_coco91_class
        self.c91 = coco80_to_coco91_class()

    def decode(self, y):
        import torch
        y = torch.from_numpy(np.asarray(y, np.float32))
        parts, off = [], 0
        for n in self.sizes:
            parts.append(y[off: off + 144 * n * n].reshape(144, n * n))
            off += 144 * n * n
        p = torch.cat(parts, 1)
        box, cls = p[:64], p[64:]
        d = (box.reshape(4, 16, -1).softmax(1) * torch.arange(16.0).reshape(1, 16, 1)).sum(1)
        lt, rb = d[:2], d[2:]
        x1y1, x2y2 = self.anchors - lt, self.anchors + rb
        xywh = torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 0) * self.stride_t
        return torch.cat((xywh, cls.sigmoid()), 0)[None]

    def dets(self, y, meta):
        from ultralytics.utils import nms
        iid, h0, w0, rh, rw, padx, pady = meta
        out = nms.non_max_suppression(self.decode(y), 0.001, 0.7, multi_label=True, max_det=300, max_time_img=1e3)[0]
        res = []
        if not len(out):
            return res
        b = out[:, :4].clone()
        b[:, [0, 2]] = ((b[:, [0, 2]] - padx) / rw).clamp(0, w0)
        b[:, [1, 3]] = ((b[:, [1, 3]] - pady) / rh).clamp(0, h0)
        for (x1, y1, x2, y2), c, s in zip(b.tolist(), out[:, 5].tolist(), out[:, 4].tolist()):
            res.append({"image_id": int(iid), "category_id": int(self.c91[int(c)]),
                        "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)], "score": round(s, 5)})
        return res


_GT = {}


def coco_map(dets, meta):
    sys.path.insert(0, f"{Y11}/pylib")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if "gt" not in _GT:
        with contextlib.redirect_stdout(io.StringIO()):
            _GT["gt"] = COCO(f"{Y11}/data/coco_val2017_500/annotations/instances_val2017.json")
    gt = _GT["gt"]
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets) if dets else None
        E = COCOeval(gt, dt, "bbox")
        E.params.imgIds = [int(r[0]) for r in meta]
        E.evaluate()
        E.accumulate()
        E.summarize()
    return dict(mAP50_95=100 * float(E.stats[0]), mAP50=100 * float(E.stats[1]), n_det=len(dets))


# ------------------------------------------------------------------ the engine
_W = {}


def _winit(m, which, cfg_ops, gram, one_by_one):
    import torch
    torch.set_num_threads(1)
    if m == "fastdepth":
        os.environ.update(FD_ENV)
        sys.path.insert(0, FDS)
    import f16_ir
    ir = load_ir_m(m)
    D = dataset(m, which)
    _W.update(m=m, ir=ir, nm=f16_ir.input_names(ir)[0], D=D, cfg=cfg_ops, gram=gram, obo=one_by_one,
              coco=_Coco(D["size"]) if D["kind"] == "yolo" else None)
    if D["kind"] == "fd":
        import fd_common
        _W["C"] = fd_common


def _wtask(i):
    import torch
    import dc_walk
    ir, nm, D = _W["ir"], _W["nm"], _W["D"]
    x = torch.from_numpy(np.array(D["x"][i], np.float32)).reshape(ir.tshape(nm))
    ref = np.asarray(D["ref"][i], np.float64).reshape(-1)
    ys = []
    for dops, sops in _W["cfg"]:
        if sops:
            if STATIC is None:
                raise NotImplementedError("static per-tensor int8 host golden not available (Q481)")
            o = STATIC.walk(ir, {nm: x}, set(dops), set(sops), _W["obo"])
        else:
            o = dc_walk.walk(ir, {nm: x}, 16, ops=set(dops), one_by_one=_W["obo"])
        ys.append(torch.cat([o[t].reshape(-1).float() for t in ir.output_names()]).numpy())
    r = dict(i=i, sse=[float(((y - ref) ** 2).sum()) for y in ys], sst=float((ref ** 2).sum()))
    if _W["gram"]:
        y0 = ys[0].astype(np.float64)
        V = np.stack([y0 - ref] + [y.astype(np.float64) - y0 for y in ys[1:]])
        r["gram"] = V @ V.T
        if D["kind"].startswith("dronet"):     # action = steering command (output 0): its own Gram (action error)
            r["gram_a"] = np.outer(V[:, 0], V[:, 0])
    k = D["kind"]
    if k == "yolo":
        r["dets"] = [_W["coco"].dets(y, D["meta"][i]) for y in ys]
    elif k == "fd":
        gt = np.asarray(D["gt"][i])
        r["rows"] = [_W["C"].per_image(y.reshape(gt.shape), gt) for y in ys]
    else:
        r["out"] = [y.astype(np.float64) for y in ys]
    return r


def run(m, mixes, um, which=None, gram=False, workers=16, one_by_one=True, log=None):
    """Exact host evaluation of mixes (frozensets of unit indices). -> list of per-mix result dicts"""
    cfg = [mix_ops(x, um) for x in mixes]
    D = dataset(m, which)
    n = len(D["x"])
    t0 = time.time()
    acc = dict(sse=np.zeros(len(cfg)), sst=0.0, gram=None, dets=[[] for _ in cfg], rows=[[] for _ in cfg],
               out=[[None] * n for _ in cfg])
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_winit, initargs=(m, which, cfg, gram, one_by_one)) as pool:
        for j, r in enumerate(pool.imap_unordered(_wtask, range(n), chunksize=max(1, min(64, n // (4 * workers) or 1)))):
            if D["kind"] == "dronet_a21" and r["i"] == D["bad"]:
                continue
            acc["sse"] += r["sse"]
            acc["sst"] += r["sst"]
            if gram:
                acc["gram"] = r["gram"] if acc["gram"] is None else acc["gram"] + r["gram"]
                if "gram_a" in r:
                    acc["gram_a"] = r["gram_a"] + acc.get("gram_a", 0)
                    acc["n_a"] = acc.get("n_a", 0) + 1
            for c in range(len(cfg)):
                if "dets" in r:
                    acc["dets"][c] += r["dets"][c]
                if "rows" in r:
                    acc["rows"][c].append(r["rows"][c])
                if "out" in r:
                    acc["out"][c][r["i"]] = r["out"][c]
            if log and (j + 1) % max(1, n // 10) == 0:
                print(f"  {m} {j + 1}/{n} {time.time() - t0:.0f}s", file=log, flush=True)
    res = []
    for c, mix in enumerate(mixes):
        e = dict(mix=mix_str(mix, um, um.get("gran", "group")), units=sorted(mix),
                 rel_l2=float(np.sqrt(acc["sse"][c] / acc["sst"])), sse=float(acc["sse"][c]))
        e.update(task_metrics(m, D, acc, c))
        res.append(e)
    meta = dict(sst=acc["sst"], n=n, seconds=time.time() - t0)
    if gram:
        meta["gram"] = acc["gram"].tolist()
        if "gram_a" in acc:
            meta["gram_action"] = (acc["gram_a"] / acc["n_a"]).tolist()   # per-frame mean: E[du_i du_j]
    return res, meta


def task_metrics(m, D, acc, c):
    k = D["kind"]
    if k == "yolo":
        return coco_map(acc["dets"][c], D["meta"])
    if k == "fd":
        sys.path.insert(0, FDS)
        import fd_common as C
        a = C.aggregate(acc["rows"][c])
        return dict(d1=a["d1"], rel=a["rel"], rmse=a["rmse"])
    O = np.array([o for o in acc["out"][c] if o is not None]) if k == "dronet_a17" else None
    if k == "dronet_a17":
        R = np.asarray(D["ref"], np.float64)
        return dict(per_output_rel_l2=[float(np.linalg.norm(O[:, j] - R[:, j]) / np.linalg.norm(R[:, j])) for j in range(O.shape[1])])
    keep = np.ones(len(D["y"]), bool)
    keep[D["bad"]] = False
    O = np.array([acc["out"][c][i] for i in range(len(keep)) if keep[i]])
    y = D["y"][keep]
    s = O[:, 0]
    rmse = float(np.sqrt(np.mean((s - y) ** 2)))
    eva = float(1 - np.var(y - s) / np.var(y))
    fp = D["ref"][keep].astype(np.float64)
    return dict(steer_rmse=rmse, steer_eva=eva, steer_mse_vs_fp32=float(np.mean((s - fp[:, 0]) ** 2)),
                collision_agree_vs_fp32=float(np.mean((O[:, 1] > 0.5) == (fp[:, 1] > 0.5))))


# ------------------------------------------------------------------ bars (A17 / A21) as losses with budgets
def fp32_metrics(m):
    """fp32 task metric on the same data (cached in OUT/fp32.json)"""
    f = OUT / "fp32.json"
    F = json.load(open(f)) if f.exists() else {}
    if m in F:
        return F[m]
    k = net_kind(m)
    D = dataset(m)
    if k == "yolo":
        co = _Coco(D["size"])
        dets = []
        for i in range(len(D["ref"])):
            dets += co.dets(D["ref"][i], D["meta"][i])
        v = coco_map(dets, D["meta"])
    elif k == "fd":
        sys.path.insert(0, FDS)
        import fd_common as C
        gt = D["gt"]
        v = {kk: C.aggregate([C.per_image(np.asarray(D["ref"][i]).reshape(gt[i].shape), gt[i]) for i in range(len(gt))])[kk]
             for kk in ("d1", "rel", "rmse")}
    elif k == "dronet_a21":
        keep = np.ones(len(D["y"]), bool)
        keep[D["bad"]] = False
        y, s = D["y"][keep], D["ref"][keep, 0].astype(np.float64)
        v = dict(steer_rmse=float(np.sqrt(np.mean((s - y) ** 2))), steer_eva=float(1 - np.var(y - s) / np.var(y)))
    else:
        v = {}
    F[m] = v
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(F, open(f, "w"), indent=1)
    return v


def losses(m, e, fp=None):
    """bar terms of one evaluated mix -> {term: (loss, budget)}; pass iff every loss <= budget"""
    fp = fp if fp is not None else fp32_metrics(m)
    k = net_kind(m)
    if k == "yolo":
        return {"mAP_drop": (fp["mAP50_95"] - e["mAP50_95"], 1.0)}
    if k == "fd":
        return {"d1_drop": (fp["d1"] - e["d1"], 0.02)}
    if k == "dronet_a21":
        return {"rmse_ratio": (e["steer_rmse"] / fp["steer_rmse"] - 1.0, 0.05),
                "eva_drop": (fp["steer_eva"] - e["steer_eva"], 0.02)}
    return {"rel_l2": (e["rel_l2"], 0.05)}


# ------------------------------------------------------------------ stages
def _out(m, name):
    d = OUT / m
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def stage_sens(m, gran, workers, one_by_one=True):
    ir = load_ir_m(m)
    um = unit_map(m, ir, gran, one_by_one)
    um["gran"] = gran
    if not um["units"]:
        json.dump(dict(net=m, gran=gran, units=[], note="no dc16-eligible chains (dc_walk.chains is empty): dc16 does not apply"),
                  open(_out(m, f"sens_{gran}.json"), "w"), indent=1)
        print(m, "no dc16 chains")
        return
    U = len(um["units"])
    mixes = [frozenset(), parse_mix("all", um, gran)] + [frozenset([i]) for i in range(U)]
    res, meta = run(m, mixes, um, gram=True, workers=workers, one_by_one=one_by_one, log=sys.stdout)
    # the Gram matrix is over [r = y_base - y*, y_mix - y_base for each mix in order]; keep base/all/singles indices
    fp = fp32_metrics(m)
    for e in res:
        e["loss"] = {k: v[0] for k, v in losses(m, e, fp).items()}
    out = dict(net=m, gran=gran, one_by_one=one_by_one, groups=um["groups"], units=um["units"], straddle=um["straddle"],
               base=res[0], all=res[1], single=res[2:], fp32=fp, budgets={k: v[1] for k, v in losses(m, res[0], fp).items()},
               sst=meta["sst"], n=meta["n"], gram=meta["gram"], gram_order="[base-fp32, all-base, single_0-base, ...]",
               gram_action=meta.get("gram_action"),
               seconds=meta["seconds"])
    json.dump(out, open(_out(m, f"sens_{gran}.json"), "w"), indent=1)
    if net_kind(m) == "dronet_a21":   # also the A17 rel-L2 view (200 frames) for comparison with the seeded rungs
        res2, meta2 = run(m, mixes, um, which="a17", gram=True, workers=workers, one_by_one=one_by_one)
        json.dump(dict(net=m, gran=gran, base=res2[0], all=res2[1], single=res2[2:], sst=meta2["sst"], gram=meta2["gram"],
                       gram_action=meta2.get("gram_action")),
                  open(_out(m, f"sens_{gran}_a17.json"), "w"), indent=1)
    print(m, gran, "base", res[0]["rel_l2"], res[0].get("loss"), "all", res[1]["rel_l2"], res[1]["loss"],
          f"{meta['seconds']:.0f}s", flush=True)


def load_sens(m, gran="group"):
    return json.load(open(_out(m, f"sens_{gran}.json")))


# ---- predictors
def _terms(S):
    return list(S["budgets"])


def _d(S):
    """per-unit change of squared rel-L2 vs the all-int8 base (the P1 / linear-constraint coefficients)"""
    e0 = S["base"]["rel_l2"] ** 2
    return [s["rel_l2"] ** 2 - e0 for s in S["single"]]


def slopes(S):
    """beta per bar term: task-loss change per unit change of squared rel-L2, least squares through the origin on the
    sensitivity runs only (singles + all-dc16), so the joint-mix validation is out of sample"""
    e0 = S["base"]["rel_l2"] ** 2
    pts = S["single"] + [S["all"]]
    x = np.array([p["rel_l2"] ** 2 - e0 for p in pts])
    B = {}
    for t in _terms(S):
        y = np.array([p["loss"][t] - S["base"]["loss"][t] for p in pts])
        B[t] = float(x @ y / (x @ x)) if x @ x > 0 else 0.0
    return B


def predict(S, mix, kind="P1"):
    """predicted {rel_l2, loss (PA: additive per-unit task-loss changes), loss_pt (PT: through squared rel-L2)} of a mix.
    rel-L2 predictors: P0 additive in rel-L2; PL additive in log rel-L2; P1 additive in squared rel-L2 (linear in the
    per-unit choices); PI P1 plus one interaction term gamma x k(k-1)/2 for k switched units, gamma fitted on the
    all-dc16 run; P2 output superposition (Gram: P1 plus the pairwise output cross terms; fails on these networks
    because every upstream change re-rounds every downstream dynamic int8 quantiser, so the per-unit output
    perturbations are not additive vectors, only their energies are)."""
    mix = sorted(mix)
    g = np.asarray(S["gram"])
    sst = S["sst"]
    b = S["base"]
    e0 = b["rel_l2"]
    es = [s["rel_l2"] for s in S["single"]]
    if kind == "P0":
        rel = e0 + sum(es[i] - e0 for i in mix)
    elif kind == "PL":
        rel = float(np.exp(np.log(e0) + sum(np.log(es[i]) - np.log(e0) for i in mix)))
    elif kind == "P1":
        rel = float(np.sqrt(max(0.0, e0 ** 2 + sum(es[i] ** 2 - e0 ** 2 for i in mix))))
    elif kind == "PI":
        U = len(es)
        gam = ((S["all"]["rel_l2"] ** 2 - e0 ** 2 - sum(x ** 2 - e0 ** 2 for x in es)) / (U * (U - 1) / 2)) if U > 1 else 0.0
        k = len(mix)
        rel = float(np.sqrt(max(0.0, e0 ** 2 + sum(es[i] ** 2 - e0 ** 2 for i in mix) + gam * k * (k - 1) / 2)))
    else:
        idx = [0] + [2 + i for i in mix]
        w = np.ones(len(idx))
        rel = float(np.sqrt(max(0.0, w @ g[np.ix_(idx, idx)] @ w / sst)))
    L = {t: b["loss"][t] + sum(S["single"][i]["loss"][t] - b["loss"][t] for i in mix) for t in _terms(S)}
    bt = slopes(S)
    d1 = sum(_d(S)[i] for i in mix)          # PT uses the linear (P1) error change, so it stays a linear constraint
    LT = {t: b["loss"][t] + bt[t] * d1 for t in _terms(S)}
    return dict(rel_l2=rel, loss=L, loss_pt=LT)


def action_mse_units(S):
    """(base, [single-unit]) steering-action MSE vs fp32 (rad^2/s^2), from the steering-column Gram (DroNet)"""
    ga = S.get("gram_action")
    if not ga:
        return None
    ga = np.asarray(ga)
    return float(ga[0, 0]), [float(ga[0, 0] + 2 * ga[0, 2 + i] + ga[2 + i, 2 + i]) for i in range(len(S["units"]))]


def action_error(S, mix, h=1.0):
    """predicted action error h x E[(u - u*)^2] of a mix, energy-additive like P1 (u = steering command; h = the
    controller's cost Hessian on u, 1 = plain MSE)"""
    r = action_mse_units(S)
    if r is None:
        return None
    b, s = r
    return h * (b + sum(s[i] - b for i in mix))


def stage_valid(m, gran, workers, n_random, seed=0, one_by_one=True):
    S = load_sens(m, gran)
    U = len(S["units"])
    if not U:
        return
    um = dict(groups=S["groups"], units=S["units"], gran=gran)
    rng = np.random.default_rng(seed + U)
    mixes = []
    if U <= 1:
        print(m, "one unit: nothing to validate beyond base/all")
        return
    seen = {frozenset(), parse_mix("all", um, gran)} | {frozenset([i]) for i in range(U)}
    tries = 0
    while len(mixes) < n_random and tries < 10000:     # random mixes, uniform over mix size 2..U-1
        tries += 1
        k = int(rng.integers(2, U)) if U > 2 else 2
        x = frozenset(rng.choice(U, size=min(k, U), replace=False).tolist())
        if x not in seen and valid_mix(x, um):
            seen.add(x)
            mixes.append(("random", x))
    # greedy chains: add units in order of predicted rel-L2 benefit (best first) and of harm (worst first)
    d = _d(S)
    for lab, order in (("greedy_best", np.argsort(d)), ("greedy_worst", np.argsort(d)[::-1])):
        for k in range(2, U):
            x = frozenset(order[:k].tolist())
            if x not in seen and valid_mix(x, um):
                seen.add(x)
                mixes.append((lab, x))
    res, meta = run(m, [x for _, x in mixes], um, workers=workers, one_by_one=one_by_one, log=sys.stdout)
    fp = S["fp32"]
    for (lab, x), e in zip(mixes, res):
        e["set"] = lab
        e["loss"] = {k: v[0] for k, v in losses(m, e, fp).items()}
    json.dump(dict(net=m, gran=gran, mixes=res, seconds=meta["seconds"]), open(_out(m, f"valid_{gran}.json"), "w"), indent=1)
    print(m, gran, len(res), "mixes", f"{meta['seconds']:.0f}s", flush=True)


def _stats(err):
    err = np.asarray(err, float)
    return dict(mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))),
                max_under=float(max(0.0, -err.min())), max_over=float(max(0.0, err.max())))


def stage_fit(nets, gran):
    """out-of-sample validation of every predictor on the joint mixes (predictions recomputed from sens only)"""
    model = {}
    for m in nets:
        f = _out(m, f"valid_{gran}.json")
        if not f.exists():
            continue
        S, V = load_sens(m, gran), json.load(open(f))["mixes"]
        P = {kind: [predict(S, e["units"], kind) for e in V] for kind in ("P0", "P1", "PL", "PI", "P2")}
        ex = np.array([e["rel_l2"] for e in V])
        R = {kind: _stats((np.array([p["rel_l2"] for p in P[kind]]) - ex) / ex) for kind in P}
        T = {}
        for t in S["budgets"]:
            y = np.array([e["loss"][t] for e in V])
            T[t] = dict(PA=_stats(np.array([p["loss"][t] for p in P["P1"]]) - y),
                        PT=_stats(np.array([p["loss_pt"][t] for p in P["P1"]]) - y),
                        noise_floor=float(np.std(y)), budget=S["budgets"][t], slope=slopes(S)[t])
        ok = [e for e in [S["base"], S["all"]] + S["single"] + V
              if all(e["loss"][t] <= S["budgets"][t] for t in S["budgets"])]
        model[m] = dict(rel_l2=R, loss=T, n_valid=len(V), e_ref=max(e["rel_l2"] for e in ok) if ok else 0.0,
                        n_exact_pass=len(ok), n_exact=2 + len(S["single"]) + len(V))
    return model


def declare_margins(model):
    """declared margins from the joint-mix validation (rule fixed here, before any gate decision):
    task terms (PT predictor): max(2 x largest under-prediction, 3 x RMSE);
    output envelope: relative factor 1 + 2 x the largest relative under-prediction of P1 (the linear form), applied
    to E_ref = the largest exact rel-L2 among the evaluated builds (pure, single-unit, joint) that pass the bar, i.e.
    the predictor is trusted only inside the error range it was validated on."""
    M = {}
    for m, v in model.items():
        M[m] = dict(loss={t: max(2 * x["PT"]["max_under"], 3 * x["PT"]["rmse"]) for t, x in v["loss"].items()},
                    rel_l2_factor_p1=1 + 2 * v["rel_l2"]["P1"]["max_under"], e_ref=v["e_ref"])
    return M


def _margins(m, gran, margins=None):
    mf = OUT / ("model.json" if gran == "group" else f"model_{gran}.json")
    mg = (margins or (json.load(open(mf))["margins"] if mf.exists() else {})).get(m)
    return mg or dict(loss={}, rel_l2_factor_p1=1.0, undeclared=True)


def gate_linear(S, mg):
    """the gate as ONE linear row over per-unit binaries x_u (at most one option per group):
    sum_u d_u x_u <= D, d_u = rel_L2(u alone)^2 - rel_L2(base)^2. D is the tightest of
      envelope: (E_ref / f1)^2 - e0^2, E_ref = the largest exact rel-L2 of an evaluated build that passes the bar
                (declared with the margins; without them the larger of the two pure builds);
      task terms: (B_t - margin_t - L_t(base)) / beta_t for beta_t > 0 (beta_t <= 0: the term never binds; if the base
      itself fails the term, D = -inf)."""
    e0 = S["base"]["rel_l2"]
    Eref = mg.get("e_ref") or max(S["base"]["rel_l2"], S["all"]["rel_l2"])
    cand = {"envelope": (Eref / mg.get("rel_l2_factor_p1", 1.0)) ** 2 - e0 ** 2}
    bt = slopes(S)
    for t, B in S["budgets"].items():
        room = B - mg["loss"].get(t, 0.0) - S["base"]["loss"][t]
        if room < 0:
            cand[t] = -np.inf
        elif bt[t] > 0:
            cand[t] = room / bt[t]
    k = min(cand, key=cand.get)
    return dict(coef=_d(S), units=[u["label"] for u in S["units"]], rhs=float(cand[k]), binding=k,
                candidates={a: float(b) for a, b in cand.items()}, e_ref=Eref)


def check(m, spec, gran="group", exact=False, workers=16, margins=None):
    """(a) predicted gate (one linear row: P1 envelope + PT task terms) and (b) optionally the exact host evaluation of the mix"""
    S = load_sens(m, gran)
    if not S["units"]:
        return dict(net=m, mix=spec, applies=False, passed=True, note=S.get("note"))
    um = dict(groups=S["groups"], units=S["units"], gran=gran)
    mix = parse_mix(spec, um, gran)
    p = predict(S, mix, "P1")
    mg = _margins(m, gran, margins)
    G = gate_linear(S, mg)
    lhs = sum(G["coef"][i] for i in mix)
    terms = {t: dict(pred=p["loss_pt"][t], pred_additive=p["loss"][t], margin=mg["loss"].get(t, 0.0), budget=S["budgets"][t],
                     ok=p["loss_pt"][t] + mg["loss"].get(t, 0.0) <= S["budgets"][t]) for t in S["budgets"]}
    r = dict(net=m, mix=mix_str(mix, um, gran), dc16_units=[S["units"][i]["label"] for i in sorted(mix)],
             pred=dict(rel_l2_p1=p["rel_l2"], rel_l2_pi=predict(S, mix, "PI")["rel_l2"], e_ref=G["e_ref"],
                       envelope_factor=mg.get("rel_l2_factor_p1", 1.0),
                       linear=dict(lhs=lhs, rhs=G["rhs"], binding=G["binding"], ok=lhs <= G["rhs"]), terms=terms),
             margins_declared=not mg.get("undeclared", False))
    ae = action_error(S, mix)
    if ae is not None:
        r["pred"]["steer_action_mse"] = ae
    r["pred"]["passed"] = bool(r["pred"]["linear"]["ok"] and all(v["ok"] for v in terms.values()))
    if exact:
        res, meta = run(m, [mix], um, workers=workers)
        e = res[0]
        L = losses(m, e, S["fp32"])
        r["exact"] = dict(rel_l2=e["rel_l2"], terms={t: dict(loss=v[0], budget=v[1], passed=v[0] <= v[1]) for t, v in L.items()},
                          passed=all(v[0] <= v[1] for v in L.values()),
                          metrics={k: v for k, v in e.items() if k not in ("mix", "units", "sse")}, seconds=meta["seconds"])
        r["passed"] = r["exact"]["passed"]      # the final gate is the exact A17 / A21 bar on the host walk
    else:
        r["passed"] = r["pred"]["passed"]
    return r


def pareto(m, gran="group", speed=None, margins=None, max_units=20):
    """enumerate every mix (per group: int8 or one available option), keep those passing the linear gate row (it
    contains the P1 envelope and the PT task terms); with per-unit savings (ms) also the front (saving vs predicted rel-L2)"""
    S = load_sens(m, gran)
    U = len(S["units"])
    if not U or U > max_units:
        return dict(net=m, units=U, note="no units" if not U else "too many units to enumerate; use the linear row")
    mg = _margins(m, gran, margins)
    G = gate_linear(S, mg)
    by_g = {}
    for i, u in enumerate(S["units"]):
        by_g.setdefault(u["group"], []).append(i)
    allowed = []
    um = dict(groups=S["groups"], units=S["units"])
    for pick in itertools.product(*[[None] + v for v in by_g.values()]):
        mix = [i for i in pick if i is not None]
        if sum(G["coef"][i] for i in mix) > G["rhs"]:
            continue
        p = predict(S, mix, "P1")
        allowed.append(dict(mix=mix_str(frozenset(mix), um, gran), rel_l2=p["rel_l2"],
                            saving_ms=sum(speed[i] for i in mix) if speed else None))
    front = []
    if speed:
        best = np.inf
        for a in sorted(allowed, key=lambda a: (-a["saving_ms"], a["rel_l2"])):
            if a["rel_l2"] < best:
                front.append(a)
                best = a["rel_l2"]
    return dict(net=m, units=U, n_mixes=int(np.prod([len(v) + 1 for v in by_g.values()])), n_allowed=len(allowed),
                linear=G, allowed=allowed if U <= 10 else None, front=front)


# ------------------------------------------------------------------ speed (per-unit time saving)
MATRIX = os.environ.get("MIXCHECK_MATRIX", "/scratch2/dima/k3_dconv/results/matrix_tables.md")


def whole_times(m):
    """{width: (default int8 ms, dc16 ms)} on the A100 from the k3_dconv board matrix (k3ir_m4 default, dc16)"""
    T, cur = {}, None
    for line in open(MATRIX):
        if line.startswith("#### "):
            cur = line[5:].split(":")[0].strip()
        elif cur == m and line.startswith("| A"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if c[4] not in ("-", ""):
                T[c[0][1:]] = (float(c[2]), float(c[4]))
    return T


def unit_macs(ir, unit):
    tot = 0
    for k in unit["ops"]:
        sh = ir.ops[k]["shape"]
        tot += int(sh["M"]) * int(sh["N"]) * int(sh["K"]) if all(x in sh for x in "MNK") else 0
    return tot


def speed(m, S, width="1"):
    """per-unit saving (ms) at A100 width `width` and its source. Measured per-group profiles win when present
    ($MIXCHECK_SPEED json {net: {width: {"int8": [ms per Q458 group], "dc16": [...]}}}); otherwise an ESTIMATE: the
    whole-network A-width saving (board matrix, k3ir_m4 default vs dc16) spread over the groups that hold dc chains
    in proportion to their default A-width group time (A9 work/profile.json), and within a group by dc-chain MACs."""
    f = os.environ.get("MIXCHECK_SPEED")
    if f and os.path.exists(f):
        P = json.load(open(f)).get(m, {}).get(width)
        if P:
            return [P["int8"][u["group"]] - P["dc16"][u["group"]] if u.get("opt", 1) == 1 else None for u in S["units"]], "measured"
    T = whole_times(m).get(width)
    prof = json.load(open(f"{A9}/work/profile.json")).get(m, {}).get("A", {}).get(width)
    if not T or not prof:
        return None, "no dc16 timing"
    ir = load_ir_m(m)
    gs = sorted({u["group"] for u in S["units"] if u.get("opt", 1) == 1})
    r = (T[0] - T[1]) / sum(prof[g] for g in gs)
    gm = {}
    for u in S["units"]:
        gm[u["group"]] = gm.get(u["group"], 0) + unit_macs(ir, u)
    out = [r * prof[u["group"]] * unit_macs(ir, u) / (gm[u["group"]] or 1) if u.get("opt", 1) == 1 else None for u in S["units"]]
    return out, (f"estimate: whole-network A{width} saving {T[0] - T[1]:.3f} ms spread by default group time "
                 f"(saving = {100 * r:.0f} % of each dc group's A{width} time), within a group by MACs")


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prep", "sens", "valid", "fit", "check", "pareto", "lincon"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--gran", default="group", choices=["group", "chain"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--random", type=int, default=16)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--no-1x1", action="store_true", help="--dc-1x1 0 (1 x 1 convs stay on the default path)")
    a = ap.parse_args()
    obo = not a.no_1x1
    if a.stage == "prep":
        for m in a.args:
            prep(m)
    elif a.stage == "sens":
        for m in a.args:
            stage_sens(m, a.gran, a.workers, obo)
    elif a.stage == "valid":
        for m in a.args:
            stage_valid(m, a.gran, a.workers, a.random, one_by_one=obo)
    elif a.stage == "fit":
        nets = a.args or sorted(p.name for p in OUT.iterdir() if (p / f"valid_{a.gran}.json").exists())
        model = stage_fit(nets, a.gran)
        out = dict(gran=a.gran, validation=model, margins=declare_margins(model),
                   rule="task terms: PT predictor (loss = base + beta x change of squared rel-L2, beta fitted on the "
                        "single-unit and all-dc16 runs), margin = max(2 x largest under-prediction, 3 x RMSE) on the "
                        "joint validation mixes; output envelope: predicted rel-L2 x (1 + 2 x largest relative "
                        "under-prediction) <= E_ref, the largest exact rel-L2 of an evaluated build that passes the bar (P1, the "
                        "linear row); final gate: exact host walk of the deployed mix on the A17/A21 bar")
        fn = OUT / ("model.json" if a.gran == "group" else f"model_{a.gran}.json")
        json.dump(out, open(fn, "w"), indent=1)
        print(json.dumps(out["margins"], indent=1))
    elif a.stage == "check":
        m, spec = a.args
        print(json.dumps(check(m, spec, a.gran, a.exact, a.workers), indent=1))
    elif a.stage == "lincon":
        S = load_sens(a.args[0], a.gran)
        print(json.dumps(gate_linear(S, _margins(a.args[0], a.gran)) if S["units"] else {"applies": False}, indent=1))
    elif a.stage == "pareto":
        S = load_sens(a.args[0], a.gran)
        sv, src = speed(a.args[0], S) if S["units"] else (None, "")
        r = pareto(a.args[0], a.gran, speed=sv)
        r["speed_source"] = src
        print(json.dumps(r, indent=1)[:20000])


if __name__ == "__main__":
    main()
