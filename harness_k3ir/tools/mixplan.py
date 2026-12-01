#!/usr/bin/env python3
"""k3-mixcheck, compiled mixed-precision plans (Q490): per-layer precision on top of the static per-tensor int8 CNN
plan (Q481, k3-kern-m5 s8 path), chosen offline, one plan per network, boundary conversions compiled in.

Base graph: the A21 static int8 IR (per-channel weights, static per-tensor activation scales, int8 between layers) that
s8_pack.py lowers for the K3 (/scratch/dima/vsros_sweep_a21/build/k1/<net>/int8; host reference a21lib, = kern_s8_ref
on the K3: s8_a17 walker_diff 0). A unit is a conv with its fused activation (a21lib.units). Higher-precision options
for a unit (the A21 island transform, a21lib.promote, with casts i8 -> f16 at its input and f16 -> i8 at the static
scale of each int8 consumer):
  w8a16  dc16 numerics: binary16 activations x the unit's int8 per-channel weight codes, fp32 accumulation, y = acc x
         w_scale + bias, binary16 store (the K3 A100 vfwmadot direct conv); here accumulated in float32 by torch, so
         the K3 kernel's slab rounding order is not modelled (dc_walk models it; differences ~1 binary16 ulp).
  dyn8   int8_mixed numerics: per-patch (im2col row) dynamic int8 activations x int8 per-channel weights, binary16
         store (the default k3ir path's quantize_rows_s8 + linear_dq_s8).
  f16    the A21 fp16 island (binary16 weights from the fp32 stash): reference for the A21 codegen-board mixed builds.
Stages:
  sens NET [--n N] [--opts w8a16,dyn8]   per unit and option: pooled output rel-L2^2 vs fp32 on the first N A17
                                          images (prefix-cached walks) -> results/<net>/plan_sens.json
  steps NET [--opt w8a16]                 greedy prefix plans in benefit order, exact A17 (500 images: mAP, rel-L2)
                                          at k = 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, ...; predictor validation; PT fit
                                          (mAP drop vs predicted squared rel-L2); the smallest passing plan under the
                                          bar minus the declared margin -> results/<net>/plan_steps.json
  eval NET UNITSPEC                       exact A17 of one plan (UNITSPEC: 'opt:head,head,...' or a plan json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
A21S = "/scratch/dima/vsros_sweep_a21/scripts"
sys.path.insert(0, A21S)
os.environ.setdefault("A21_WALK_THREADS", "12")
import a21lib as L  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

A21 = "/scratch/dima/vsros_sweep_a21"
Y11 = "/scratch2/dima/vsros_sweep/a11_yolo"
OUT = Path(os.environ.get("MIXCHECK_OUT", "/scratch2/dima/k3_mixcheck/results"))
CACHE = Path(os.environ.get("MIXCHECK_CACHE", "/scratch2/dima/k3_mixcheck/cache"))
SIZE = {"yolov8_nano_sc": 128, "yolov8_nano": 160, "yolov8_nano_se": 192, "yolov8_nano_sf": 224, "yolov8_nano_sh": 320}
FP32_MAP = {"yolov8_nano_sc": 12.5233, "yolov8_nano": 16.9819, "yolov8_nano_se": 20.9249, "yolov8_nano_sf": 24.3722,
            "yolov8_nano_sh": 31.6294}     # measured here (mixcheck fp32.json) = A11 RESULTS to 2 decimals
BAR_DROP = 1.0


# ------------------------------------------------------------------ numerics of the higher-precision options
_REG = {}       # id(fp16 weight array of a promoted unit) -> (mode, int8 codes, per-oc scale, fp32 bias)


def _conv_mode(x, w16, b16, sh, dw):
    r = _REG.get(id(w16))
    if r is None:
        return _ORIG_CONV_F16(x, w16, b16, sh, dw)
    mode, codes, s, b32 = r
    N = x.shape[0]
    IC = sh["IC"]
    geom = L._conv_geom(sh, dw)
    xt = torch.from_numpy(np.asarray(x).astype(np.float32).reshape(N, IC, sh["IH"], sh["IW"]))
    wc = torch.from_numpy(codes.astype(np.float32).reshape(sh["OC"], IC, sh["KH"], sh["KW"]))
    if mode == "w8a16":
        xt = torch.where(xt.abs() < 2.0 ** -14, torch.zeros_like(xt), xt)     # the IME reads binary16 subnormals as 0
        acc = _dc16_acc(xt, wc, sh, geom) if EXACT_DC else F.conv2d(xt, wc, None, **geom)
    else:   # dyn8: per-patch dynamic int8 (round half away, absmax / 127), int32-exact accumulation
        KH, KW = sh["KH"], sh["KW"]
        cols = F.unfold(xt, (KH, KW), dilation=geom["dilation"], padding=geom["padding"], stride=geom["stride"])
        a = cols.abs().amax(1, keepdim=True)
        sc = torch.where(a > 0, a / 127.0, torch.ones_like(a))
        q = torch.sign(cols / sc) * torch.floor((cols / sc).abs() + 0.5)
        q = q.clamp(-127, 127)
        oh = (sh["IH"] + 2 * geom["padding"][0] - (KH - 1) - 1) // geom["stride"][0] + 1
        ow = (sh["IW"] + 2 * geom["padding"][1] - (KW - 1) - 1) // geom["stride"][1] + 1
        acc = (wc.reshape(sh["OC"], -1) @ q) * sc          # float32 (sums of int8 products; ~1e-7 relative)
        acc = acc.reshape(N, sh["OC"], oh, ow)
    OH = sh.get("OH", acc.shape[2])
    OW = sh.get("OW", acc.shape[3])
    y = acc[:, :, :OH, :OW] * torch.from_numpy(s.astype(np.float32)).reshape(1, -1, 1, 1)
    y = y + torch.from_numpy(b32.astype(np.float32)).reshape(1, -1, 1, 1)
    return y.numpy().astype(np.float16)


def _dc16_acc(xt, wc, sh, geom):
    """kern_dconv --dc 16 accumulation order (as tools/dc_walk.py): fp32 accumulator rounded once per 8-channel slab
    step, steps ordered (kh, slab, kw) for KW 3, else (tap, slab); slab sums exact (float64)"""
    N, IC = xt.shape[0], xt.shape[1]
    KH, KW = sh["KH"], sh["KW"]
    cols = F.unfold(xt.double(), (KH, KW), dilation=geom["dilation"], padding=geom["padding"], stride=geom["stride"])
    L_ = cols.shape[-1]
    cols = cols.reshape(N, IC, KH * KW, L_)
    w = wc.double().reshape(sh["OC"], IC, KH * KW)
    nsl = (IC + 7) // 8
    steps = ([(kh * KW + kw, sl) for kh in range(KH) for sl in range(nsl) for kw in range(KW)] if KW == 3 else
             [(t, sl) for t in range(KH * KW) for sl in range(nsl)])
    f = torch.zeros(N, sh["OC"], L_, dtype=torch.float32)
    for t, sl in steps:
        c0, c1 = sl * 8, min(IC, sl * 8 + 8)
        f = (f.double() + torch.einsum("oc,ncl->nol", w[:, c0:c1, t], cols[:, c0:c1, t, :])).float()
    oh = (sh["IH"] + 2 * geom["padding"][0] - (KH - 1) - 1) // geom["stride"][0] + 1
    ow = (sh["IW"] + 2 * geom["padding"][1] - (KW - 1) - 1) // geom["stride"][1] + 1
    return f.reshape(N, sh["OC"], oh, ow)


EXACT_DC = os.environ.get("MIXPLAN_EXACT_DC", "0") == "1"
_ORIG_CONV_F16 = L._conv_f16
L._conv_f16 = _conv_mode


class Net:
    def __init__(self, m):
        self.m = m
        self.g, self.W = L.load_ir(os.environ.get("MIXPLAN_IR", f"{A21}/build/k1/{m}/int8"))
        sp = os.environ.get("MIXPLAN_STASH", f"{A21}/work/{m}/stash_pc.npz")
        self.st = dict(np.load(sp)) if os.path.exists(sp) else {}    # fp32 weights: only the f16 option needs them
        self.units = [u for u in L.units(self.g) if u["head"] in {o["name"] for o in self.g["ops"] if o["op"].startswith("conv")}]
        self.by = {o["name"]: o for o in self.g["ops"]}
        self.S = SIZE[m]

    def wscale(self, op):
        """per-output-channel weight scale, from the requantize parameters (M 2^-shift = s_in s_w / s_out); equal to
        absmax / 127 of the fp32 stash where one exists (checked on yolov8_nano_se)"""
        q = op["quant"]
        T = self.g["tensors"]
        si = float(T[op["inputs"][0]]["quant"]["scale"])
        so = float(T[op["outputs"][0]]["quant"]["scale"])
        M = np.asarray(self.W[q["output_multiplier_per_oc_key"]], np.float64) / 2.0 ** 31
        sh = np.asarray(self.W[q["output_shift_per_oc_key"]], np.float64)
        return M * 2.0 ** -sh * so / si

    def bias32(self, op):
        if not op.get("bias"):
            return np.zeros(op["shape"]["OC"], np.float32)
        si = float(self.g["tensors"][op["inputs"][0]]["quant"]["scale"])
        return (np.asarray(self.W[op["bias"]], np.float64) * si * self.wscale(op)).astype(np.float32)

    def plan(self, choice):
        """choice: {unit head: option} -> (g2, W2) with the islands promoted and the numerics registered"""
        if not choice:
            return self.g, self.W
        names = [n for u in self.units if u["head"] in choice for n in u["ops"]]
        st = self.st
        if not st or any(self.by[h]["weight"] not in st for h in choice):
            st = dict(st)
            for h in choice:
                op0 = self.by[h]
                if op0["weight"] not in st:
                    if choice[h] == "f16":
                        raise RuntimeError("f16 islands need the fp32 stash (MIXPLAN_STASH)")
                    w = np.asarray(self.W[op0["weight"]], np.float32)
                    st[op0["weight"]] = w * self.wscale(op0).reshape(-1, *([1] * (w.ndim - 1))).astype(np.float32)
                    if op0.get("bias"):
                        st[op0["bias"]] = self.bias32(op0)
        g2, W2 = L.promote(self.g, self.W, st, names)
        for u in self.units:
            opt = choice.get(u["head"])
            if opt in (None, "f16"):
                continue
            op0 = self.by[u["head"]]
            key = op0["weight"]
            W2[key] = np.array(W2[key], copy=True)        # a distinct object per plan, registered by id
            _REG[id(W2[key])] = (opt, np.asarray(self.W[key]), self.wscale(op0), self.bias32(op0))
        return g2, W2


def first_diff(g, g2):
    """index in g2.ops of the first op that differs from the base graph (everything before it is shared)"""
    for i, (a, b) in enumerate(zip(g["ops"], g2["ops"])):
        if a["name"] != b["name"] or a["op"] != b["op"] or a["inputs"] != b["inputs"]:
            return i
    return min(len(g["ops"]), len(g2["ops"]))


def raw_out(g, A):
    return np.concatenate([a.reshape(len(a), -1) for a in L.outputs(g, A)], 1).astype(np.float32)


def walk(net, choice, X, base_cache=None):
    g2, W2 = net.plan(choice)
    if base_cache is None:
        A = L.run(g2, W2, X, keep=False)
        return raw_out(g2, A)
    i = first_diff(net.g, g2)
    A = dict(base_cache)
    A = L.exec_ops(g2, W2, g2["ops"][i:], A, keep=False)
    return raw_out(g2, A)


def data(m, n=None):
    X = np.load(CACHE / f"{m}_x.npy", mmap_mode="r")
    R = np.load(CACHE / f"{m}_fp32.npy", mmap_mode="r")
    n = n or len(X)
    S = SIZE[m]
    return np.asarray(X[:n], np.float32).reshape(n, 3, S, S), np.asarray(R[:n], np.float64)


def e2(Y, R):
    return float(((Y - R) ** 2).sum() / (R ** 2).sum())


def _out(m, name):
    d = OUT / m
    d.mkdir(parents=True, exist_ok=True)
    return d / name


# ------------------------------------------------------------------ exact A17 (500 images)
def exact(net, choice, bs=50):
    import mixcheck as MC
    X, R = data(net.m)
    meta = np.load(CACHE / f"{net.m}_meta.npy")
    co = MC._Coco(net.S)
    Y = np.concatenate([walk(net, choice, X[s:s + bs]) for s in range(0, len(X), bs)])
    dets = []
    for i in range(len(Y)):
        dets += co.dets(Y[i], meta[i])
    r = MC.coco_map(dets, meta)
    r["rel_l2"] = float(np.sqrt(e2(Y.astype(np.float64), R)))
    r["mAP_drop"] = FP32_MAP[net.m] - r["mAP50_95"]
    r["bar"] = FP32_MAP[net.m] - BAR_DROP
    r["passed"] = bool(r["mAP50_95"] >= r["bar"] and np.isfinite(Y).all())
    return r


# ------------------------------------------------------------------ stages
def stage_sens(m, n, opts):
    net = Net(m)
    X, R = data(m, n)
    t0 = time.time()
    base = L.run(net.g, net.W, X, keep=True)
    eb = e2(raw_out(net.g, base), R)
    rows = []
    for j, u in enumerate(net.units):
        row = dict(head=u["head"], ops=u["ops"], shape=net.by[u["head"]]["shape"])
        for o in opts:
            row[o] = e2(walk(net, {u["head"]: o}, X, base), R) - eb
        rows.append(row)
        if (j + 1) % 8 == 0:
            print(f"  {m} unit {j + 1}/{len(net.units)} {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(net=m, n=n, opts=opts, base_e2=eb, units=rows, seconds=time.time() - t0),
              open(_out(m, "plan_sens.json"), "w"), indent=1)
    print(m, "sens done", f"base rel-L2 {np.sqrt(eb):.4f}", f"{time.time() - t0:.0f}s", flush=True)


def order(S, opt):
    """units in benefit order for option `opt` ('best' = each unit's better option)"""
    rows = []
    for r in S["units"]:
        if opt == "best":
            o = min(S["opts"], key=lambda k: r[k])
        else:
            o = opt
        rows.append((r[o], r["head"], o))
    rows.sort()
    return rows


def pred_e2(S, choice):
    by = {r["head"]: r for r in S["units"]}
    return S["base_e2"] + sum(by[h][o] for h, o in choice.items())


def stage_steps(m, opt, n_val, ks=(0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32), n_random=6, seed=0):
    S = json.load(open(_out(m, "plan_sens.json")))
    net = Net(m)
    od = order(S, opt)
    Xs, Rs = data(m, S["n"])
    base = L.run(net.g, net.W, Xs, keep=True)
    steps = []
    t0 = time.time()
    for k in ks:
        if k > len(od):
            break
        ch = {h: o for _, h, o in od[:k]}
        r = exact(net, ch)
        r.update(k=k, choice=ch, pred_e2=pred_e2(S, ch), sub_e2=e2(walk(net, ch, Xs, base), Rs))
        steps.append(r)
        print(f"  {m} {opt} k={k} mAP {r['mAP50_95']:.3f} (bar {r['bar']:.2f}) rel {r['rel_l2']:.4f} "
              f"pred_sub {np.sqrt(r['pred_e2']):.4f} exact_sub {np.sqrt(r['sub_e2']):.4f} {time.time() - t0:.0f}s", flush=True)
    # random joint mixes (predictor validation on the sensitivity subset only: P1 in squared rel-L2)
    rng = np.random.default_rng(seed)
    rnd = []
    for _ in range(n_random):
        k = int(rng.integers(2, max(3, min(24, len(od)))))
        idx = rng.choice(len(od), size=k, replace=False)
        ch = {od[i][1]: od[i][2] for i in idx}
        rnd.append(dict(k=k, choice=ch, pred_e2=pred_e2(S, ch), sub_e2=e2(walk(net, ch, Xs, base), Rs)))
    json.dump(dict(net=m, opt=opt, steps=steps, random=rnd, order=od, seconds=time.time() - t0),
              open(_out(m, f"plan_steps_{opt}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sens", "steps", "eval"])
    ap.add_argument("net")
    ap.add_argument("spec", nargs="?")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--opts", default="w8a16,dyn8")
    ap.add_argument("--opt", default="w8a16")
    ap.add_argument("--ks", default="0,1,2,3,4,6,8,12,16,24,32")
    a = ap.parse_args()
    if a.stage == "sens":
        stage_sens(a.net, a.n, a.opts.split(","))
    elif a.stage == "steps":
        stage_steps(a.net, a.opt, a.n, ks=tuple(int(x) for x in a.ks.split(",")))
    else:
        net = Net(a.net)
        if a.spec.endswith(".json"):
            ch = json.load(open(a.spec))["choice"]
        else:
            o, hs = a.spec.split(":", 1)
            ch = {h: o for h in hs.split(",") if h}
        print(json.dumps(exact(net, ch), indent=1))


if __name__ == "__main__":
    main()
