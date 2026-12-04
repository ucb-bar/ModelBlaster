#!/usr/bin/env python3
"""Static W8A8 ViPlanner for the htp kind (opt-in plan variant; REPORT 16f, /scratch/dima/ventuno/vipl_w8a8/PREDECLARE.md).

Numerics (the definition the DSP kernels implement and htp --check verifies):
  * encoder: uint8 NHWC activations, per-tensor static scales, zero point 0 (every encoder tensor is post-ReLU); int8
    per-output-channel weights. Each conv is one implicit GEMM ending in the HMX int8 output convert, exponent word
    (24 - sh) << 10, bias ib = 2^(sh-1) (round half up): conv1 of a block and the stem in saturating mode,
    out = clamp((acc + ib) >> sh, 0, 255) (ReLU + uint8); conv2 and the 1x1 downsample as int16 v = (acc + ib) >> sh in
    units s_y / 2^KV (two wrap converts); the block output is clamp((v_conv2 + v_res + 2^(KV-1)) >> KV, 0, 255) on HVX,
    v_res = the downsample's int16 or the identity sat16((x R + 2^(q-1)) >> q). sh is per output channel: the weight
    scale is s_w = (unit / s_x) 2^-sh with the smallest sh-step covering max|w| / 127 (the convert's 10-bit mantissa
    is not exact on v75, probe 30, so only power-of-two ratios are used). Folding the residual into conv2's K columns
    was measured and dropped: the identity column dominates the per-channel weight scale (conv weights at 0-4 levels).
  * input quantize: q = min(255, trunc(fl(fl(x * inv_s) + 0.5))) in binary32 (x >= 0 for depth and the semantic image).
  * maxpool on uint8 (exact: monotonic quantization).
  * decoder (16-bit activations, as QAIRT's build): conv1 over the uint8 concat of the two encoders (each half with its
    own scale, folded into the weights), exact int32 accumulators; goal branch fg + expand folded analytically into a
    per-border-class bias  G[cls][n] = B[cls][n] + A[cls][n][0] g0 + A[cls][n][1] g1 + A[cls][n][2] g2;
    y = fl(fl(acc) * sA[n]) + G  (binary32), ReLU, u16 = min(65535, trunc(fl(fl(y * inv_s) + 0.5))).
    16-bit inputs enter the GEMMs as two uint8 planes (lo, hi): y = fl(fl(fl(acc_hi) * 256 + fl(acc_lo)) * sA) + b.
    fc3 (keypoints) and frc2 (fear logit) are binary32 outputs; the fear sigmoid is a standard fp32 sigmoid op.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MB = os.environ.get("MB", "/scratch2/dima/k3_stacks/modelblaster")
CKPT = os.environ.get("MB_VIPL_CKPT", "/scratch2/dima/k3_stacks/dl/viplanner/model.pt")
os.environ.setdefault("MB_VIPL_CKPT", CKPT)
f32 = np.float32


def load_model():
    sys.path.insert(0, MB + "/models")
    import viplanner as V
    return V.FoldedDual(V.reference_model()).eval()


ENC = ("d", "s")
LAYERS = [(1, 64, 1), (2, 128, 2), (3, 256, 2), (4, 512, 2)]


def enc_mod(m, e):
    return m.encoder_depth if e == "d" else m.encoder_sem


# ------------------------------------------------------------------ float forward with named activations
@torch.no_grad()
def fwd_float(m, depth, sem, goal, rec=None, q=None):
    """fp32 forward; rec(name, tensor) sees every activation that gets a static scale. q(name, tensor) -> tensor lets a
    fake-quant simulation replace activations (per-layer contributor analysis)."""
    R = rec or (lambda n, t: None)
    Q = q or (lambda n, t: t)
    feats = []
    for e, x in (("d", depth), ("s", sem)):
        enc = enc_mod(m, e)
        R(f"{e}.in", x); x = Q(f"{e}.in", x)
        x = F.relu(enc.conv1(x)); R(f"{e}.stem", x); x = Q(f"{e}.stem", x)
        x = enc.maxpool(x)
        for li, _, _ in LAYERS:
            for bi, blk in enumerate(getattr(enc, f"layer{li}")):
                idn = x if blk.downsample is None else blk.downsample(x)
                h = F.relu(blk.conv1(x)); R(f"{e}.l{li}.{bi}.h", h); h = Q(f"{e}.l{li}.{bi}.h", h)
                x = F.relu(blk.conv2(h) + idn); R(f"{e}.l{li}.{bi}.y", x); x = Q(f"{e}.l{li}.{bi}.y", x)
        feats.append(x)
    d = m.decoder
    if tuple(feats[1].shape[-2:]) != tuple(feats[0].shape[-2:]):      # (k1-vipl) ViPlanner-lite: smaller semantic image
        feats[1] = F.interpolate(feats[1], size=feats[0].shape[-2:], mode="nearest")
    x = torch.cat(feats, 1)
    g = d.fg(goal[:, 0:3])
    g = g[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
    x = torch.cat((x, g), 1)
    x = F.relu(d.conv1(x)); R("dc1", x); x = Q("dc1", x)
    x = F.relu(d.conv2(x)); R("dc2", x); x = Q("dc2", x)
    x = torch.flatten(x, 1)
    f = F.relu(d.fc1(x)); R("f", f); f = Q("f", f)
    x2 = F.relu(d.fc2(f)); R("x2", x2); x2 = Q("x2", x2)
    kp = d.fc3(x2).reshape(-1, 5, 3)
    r1 = F.relu(d.frc1(f)); R("r1", r1); r1 = Q("r1", r1)
    fear = torch.sigmoid(d.frc2(r1))
    return kp, fear


U8 = [f"{e}.in" for e in ENC] + [f"{e}.stem" for e in ENC] + \
     [f"{e}.l{li}.{bi}.{t}" for e in ENC for li, _, _ in LAYERS for bi in (0, 1) for t in ("h", "y")]
U16 = ["dc1", "dc2", "f", "x2", "r1"]


# ------------------------------------------------------------------ calibration
@torch.no_grad()
def calibrate(m, z, idx, nsamp=200000, seed=0):
    """per tensor: max over the calibration frames, and a value sample (for the percentile / MSE methods)"""
    rng = np.random.default_rng(seed)
    st = {n: {"max": 0.0, "samp": []} for n in U8 + U16}

    def rec(n, t):
        if n not in st:
            return
        a = t.detach().float().numpy().ravel()
        st[n]["max"] = max(st[n]["max"], float(a.max()))
        k = min(len(a), max(1, nsamp // len(idx)))
        st[n]["samp"].append(rng.choice(a, k, replace=False))

    for i in idx:
        fwd_float(m, torch.from_numpy(z["depth"][i:i + 1]), torch.from_numpy(z["sem"][i:i + 1]),
                  torch.from_numpy(z["goal"][i:i + 1]), rec)
    for n in st:
        st[n]["samp"] = np.concatenate(st[n]["samp"])
    return st


def scales_from(st, method="S1"):
    """S1: max x headroom (1.25 u8 / 1.5 u16); S2: 99.99th percentile, no headroom; S3: MSE-optimal clip"""
    sc = {}
    for n, s in st.items():
        L = 255 if n in U8 else 65535
        if method == "S1":
            r = s["max"] * (1.25 if n in U8 else 1.5)
        elif method == "S2":
            r = float(np.percentile(s["samp"], 99.99))
        elif method == "S3":
            x = s["samp"].astype(np.float64)
            best = None
            for frac in np.linspace(0.2, 1.0, 81):
                c = s["max"] * frac
                sc_ = c / L
                e = np.mean((x - np.clip(np.floor(x / sc_ + 0.5), 0, L) * sc_) ** 2)
                if best is None or e < best[0]:
                    best = (e, c)
            r = best[1]
        else:
            raise ValueError(method)
        sc[n] = max(r, 1e-8) / L
    return sc


# ------------------------------------------------------------------ the integer model (plan + bit-exact simulator)
def q_input(x, s):
    inv = f32(1.0 / s)
    t = (x.astype(f32) * inv).astype(f32)
    t = (t + f32(0.5)).astype(f32)
    return np.minimum(np.trunc(t), 255).astype(np.int64)


def pow2_wscale(wmax, ratio):
    """per output channel: shift sh in [0, 24] and weight scale ratio * 2^-sh >= wmax / 127 (smallest such step)"""
    with np.errstate(divide="ignore"):
        sh = np.floor(np.log2(ratio * 127.0 / np.maximum(wmax, 1e-30)))
    sh = np.clip(sh, 0, 24).astype(np.int64)
    return sh, ratio * np.exp2(-sh.astype(np.float64))


def qround(x):
    return np.where(x >= 0, np.floor(x + 0.5), -np.floor(-x + 0.5))


KV = 5                                    # 16-bit residual-branch units: s_y / 2^KV


def wrap16(v):
    return ((v + 32768) & 65535) - 32768


class Q8Conv:
    """encoder conv as one implicit GEMM on HMX.
    mode "u8":  out = clamp((acc + ib) >> sh, 0, 255)                   (saturating convert: ReLU + uint8)
    mode "v16": v = (acc + ib) >> sh as int16 in units s_y / 2^KV         (two wrap converts: lo byte, hi byte)"""

    def __init__(self, name, W, s_x, s_y, stride, pad, mode="u8"):
        self.name, self.stride, self.pad, self.mode = name, stride, pad, mode
        N, C, KH, KW = W.shape
        self.N, self.C, self.KH, self.KW = N, C, KH, KW
        We = W.transpose(0, 2, 3, 1).reshape(N, KH * KW * C).astype(np.float64)      # (kh, kw, c)
        unit = s_y if mode == "u8" else s_y / 2 ** KV
        wmax = np.abs(We).max(1)
        self.sh, sw = pow2_wscale(wmax, unit / s_x)
        if mode == "v16":
            self.sh = np.minimum(self.sh, 16)                                        # hi convert: E = 24 - (sh + 8) >= 0
            sw = (unit / s_x) * np.exp2(-self.sh.astype(np.float64))
        self.Wq = np.clip(qround(We / sw[:, None]), -127, 127).astype(np.int64)
        self.util = wmax / sw / 127.0                                                 # weight range used per channel
        self.ib = np.where(self.sh > 0, np.left_shift(1, np.maximum(self.sh - 1, 0)), 0).astype(np.int64)
        self.s_x, self.s_y = s_x, s_y
        self.K = KH * KW * C

    def acc(self, xq):
        """xq [C, H, W] ints (unpadded) -> acc [N, OH, OW] (exact: float64 conv of integers)"""
        Wm = self.Wq.reshape(self.N, self.KH, self.KW, self.C).transpose(0, 3, 1, 2)
        a = F.conv2d(torch.from_numpy(xq[None].astype(np.float64)), torch.from_numpy(Wm.astype(np.float64)),
                     stride=self.stride, padding=self.pad)[0]
        return a.numpy().astype(np.int64)

    def run(self, xq):
        v = (self.acc(xq) + self.ib[:, None, None]) >> self.sh[:, None, None]
        return np.clip(v, 0, 255) if self.mode == "u8" else wrap16(v)


class Q8Ident:
    """identity residual in units s_y / 2^KV: v = sat16((x R + 2^(q-1)) >> q), q in [8, 15]; on HVX this is the Q15
    rounding multiply vmpy(x << (15 - q), R):<<1:rnd:sat (x <= 255 so x << 7 still fits int16)"""

    def __init__(self, s_x, s_y):
        r = s_x / (s_y / 2 ** KV)
        self.q = min(15, int(np.floor(np.log2(32767.0 / r))))
        self.R = int(np.round(r * 2 ** self.q))
        assert 0 < self.R <= 32767 and 8 <= self.q <= 15, (self.R, self.q, r)

    def run(self, xq):
        return np.clip((xq * self.R + (1 << (self.q - 1))) >> self.q, -32768, 32767)


def block_out(vm, vs):
    """ReLU(conv2 + residual) in uint8: clamp((vm + vs + 2^(KV-1)) >> KV, 0, 255) (int16 sum)"""
    return np.clip((np.clip(vm + vs, -32768, 32767) + (1 << (KV - 1))) >> KV, 0, 255)


def requant16(y, inv):
    """ReLU + u16 of binary32 y (y >= 0 after the ReLU)"""
    y = np.maximum(y, f32(0))
    t = (y * f32(inv)).astype(f32)
    t = (t + f32(0.5)).astype(f32)
    return np.minimum(np.trunc(t), 65535).astype(np.int64)


def wq_perchannel(W2d):
    """[N, K] float -> int8 per output channel (max / 127), scale [N]"""
    s = np.maximum(np.abs(W2d).max(1), 1e-30) / 127.0
    return np.clip(qround(W2d / s[:, None]), -127, 127).astype(np.int64), s


class Q8Model:
    def __init__(self, m, sc):
        self.sc = sc
        self.convs, self.skips = {}, {}
        for e in ENC:
            enc = enc_mod(m, e)
            W = enc.conv1.weight.detach().numpy()
            self.convs[f"{e}.stem"] = Q8Conv(f"{e}.stem", W, sc[f"{e}.in"], sc[f"{e}.stem"], 2, 3)
            x_name = f"{e}.stem"                      # maxpool keeps the stem scale
            for li, _, st in LAYERS:
                for bi, blk in enumerate(getattr(enc, f"layer{li}")):
                    s_x = sc[x_name]
                    hn, yn = f"{e}.l{li}.{bi}.h", f"{e}.l{li}.{bi}.y"
                    stride = st if bi == 0 else 1
                    self.convs[hn] = Q8Conv(hn, blk.conv1.weight.detach().numpy(), s_x, sc[hn], stride, 1)
                    self.convs[yn] = Q8Conv(yn, blk.conv2.weight.detach().numpy(), sc[hn], sc[yn], 1, 1, mode="v16")
                    if blk.downsample is None:
                        self.skips[yn] = Q8Ident(s_x, sc[yn])
                    else:
                        ds = blk.downsample[0]
                        self.skips[yn] = Q8Conv(yn + ".ds", ds.weight.detach().numpy(), s_x, sc[yn], ds.stride[0], 0, mode="v16")
                    x_name = yn
        d = m.decoder
        # ---- decoder conv1: uint8 concat (two scales) + analytic goal term
        W1 = d.conv1.weight.detach().numpy().astype(np.float64)        # [512, 1040, 5, 5]
        cs = np.concatenate([np.full(512, sc["d.l4.1.y"]), np.full(512, sc["s.l4.1.y"])])
        We = (W1[:, :1024] * cs[None, :, None, None]).transpose(0, 2, 3, 1).reshape(512, -1)   # (kh, kw, c)
        self.c1_Wq, self.c1_sA = wq_perchannel(We)
        Wg = W1[:, 1024:]                                               # [512, 16, 5, 5]
        Fg, bfg = d.fg.weight.detach().numpy().astype(np.float64), d.fg.bias.detach().numpy().astype(np.float64)
        b1 = d.conv1.bias.detach().numpy().astype(np.float64)
        # border classes: rows {0, 1..8, 9} x cols {0, 1..16, 17} of the 10 x 18 output (pad 1, 12 x 20 input)
        A = np.zeros((9, 512, 3)); B = np.zeros((9, 512))
        for ry in range(3):
            khs = range(1, 5) if ry == 0 else (range(0, 5) if ry == 1 else range(0, 4))
            for rx in range(3):
                kws = range(1, 5) if rx == 0 else (range(0, 5) if rx == 1 else range(0, 4))
                T = sum(Wg[:, :, kh, kw] for kh in khs for kw in kws)     # [512, 16]
                A[ry * 3 + rx] = T @ Fg
                B[ry * 3 + rx] = b1 + T @ bfg
        self.c1_A, self.c1_B = A.astype(f32), B.astype(f32)
        self.c1_inv = f32(1.0 / sc["dc1"])
        # ---- decoder conv2 (16-bit in): weights per channel, sA = s_w * s_in
        W2 = d.conv2.weight.detach().numpy().astype(np.float64).transpose(0, 2, 3, 1).reshape(256, -1)
        self.c2_Wq, s2 = wq_perchannel(W2)
        self.c2_sA, self.c2_b = (s2 * sc["dc1"]).astype(f32), d.conv2.bias.detach().numpy().astype(f32)
        self.c2_inv = f32(1.0 / sc["dc2"])
        # ---- fc layers (16-bit in); fc1 columns permuted from torch's (c, y, x) flatten to our (y, x, c)
        Wf1 = d.fc1.weight.detach().numpy().astype(np.float64).reshape(1024, 256, 8, 16).transpose(0, 2, 3, 1).reshape(1024, -1)
        self.fc = {}
        for nm, Wt, lin, sin, sout in (("fc1", Wf1, d.fc1, "dc2", "f"),
                                       ("fc2", d.fc2.weight.detach().numpy().astype(np.float64), d.fc2, "f", "x2"),
                                       ("fc3", d.fc3.weight.detach().numpy().astype(np.float64), d.fc3, "x2", None),
                                       ("frc1", d.frc1.weight.detach().numpy().astype(np.float64), d.frc1, "f", "r1"),
                                       ("frc2", d.frc2.weight.detach().numpy().astype(np.float64), d.frc2, "r1", None)):
            Wq, s = wq_perchannel(Wt)
            self.fc[nm] = dict(Wq=Wq, sA=(s * sc[sin]).astype(f32), b=lin.bias.detach().numpy().astype(f32),
                               inv=None if sout is None else f32(1.0 / sc[sout]))

    # ---------------- bit-exact simulation of the plan
    def class_map(self):
        ry = np.array([0] + [1] * 8 + [2]); rx = np.array([0] + [1] * 16 + [2])
        return (ry[:, None] * 3 + rx[None, :]).reshape(-1)              # [180]

    def run(self, depth, sem, goal, trace=None):
        T = trace if trace is not None else {}
        feats = []
        for e, x in (("d", depth), ("s", sem)):
            q = q_input(x[0], self.sc[f"{e}.in"])                                     # [C, H, W]
            T[f"{e}.in"] = q
            q = self.convs[f"{e}.stem"].run(q)
            T[f"{e}.stem"] = q
            q = F.max_pool2d(torch.from_numpy(q[None].astype(np.float64)), 3, 2, 1)[0].numpy().astype(np.int64)
            T[f"{e}.pool"] = q
            for li, _, _ in LAYERS:
                for bi in (0, 1):
                    yn = f"{e}.l{li}.{bi}.y"
                    h = self.convs[f"{e}.l{li}.{bi}.h"].run(q)
                    T[f"{e}.l{li}.{bi}.h"] = h
                    vs = self.skips[yn].run(q)
                    vm = self.convs[yn].run(h)
                    T[yn + ".vm"], T[yn + ".vs"] = vm, vs
                    q = block_out(vm, vs)
                    T[yn] = q
            feats.append(q)
        if feats[1].shape[1:] != feats[0].shape[1:]:                                    # (k1-vipl) lite: nearest resize
            H, W = feats[0].shape[1:]; h, w = feats[1].shape[1:]
            iy = (np.arange(H) * h) // H; ix = (np.arange(W) * w) // W                  # torch nearest: floor(i * in / out)
            feats[1] = feats[1][:, iy][:, :, ix]
            T["s.up"] = feats[1]
        cat = np.concatenate(feats, 0)                                                  # [1024, 12, 20]
        Wm = self.c1_Wq.reshape(512, 5, 5, 1024).transpose(0, 3, 1, 2).astype(np.float64)
        acc = F.conv2d(torch.from_numpy(cat[None].astype(np.float64)), torch.from_numpy(Wm), padding=1)[0].numpy()
        acc = acc.reshape(512, -1).T.astype(np.int64)                                  # [180, 512]
        g = goal[0].astype(f32)
        G = (self.c1_B + self.c1_A[:, :, 0] * g[0]).astype(f32)
        G = (G + (self.c1_A[:, :, 1] * g[1]).astype(f32)).astype(f32)
        G = (G + (self.c1_A[:, :, 2] * g[2]).astype(f32)).astype(f32)                 # [9, 512]
        y = (acc.astype(f32) * self.c1_sA.astype(f32)[None]).astype(f32)
        y = (y + G[self.class_map()]).astype(f32)
        dc1 = requant16(y, self.c1_inv)                                                # [180, 512] (y, x, n)
        T["dc1"] = dc1
        # conv2 3x3 valid on [10, 18, 512] u16 as lo / hi planes
        x16 = dc1.reshape(10, 18, 512).transpose(2, 0, 1)
        Wm2 = self.c2_Wq.reshape(256, 3, 3, 512).transpose(0, 3, 1, 2).astype(np.float64)
        def cv(p):
            return F.conv2d(torch.from_numpy(p[None].astype(np.float64)), torch.from_numpy(Wm2))[0].numpy().reshape(256, -1).T.astype(np.int64)
        ah, al = cv(x16 >> 8), cv(x16 & 255)
        dc2 = requant16(self.y16(ah, al, self.c2_sA, self.c2_b), self.c2_inv)          # [128, 256]
        T["dc2"] = dc2
        f = self.fcrun("fc1", dc2.reshape(-1)); T["f"] = f
        x2 = self.fcrun("fc2", f); T["x2"] = x2
        kp = self.fcrun("fc3", x2)
        r1 = self.fcrun("frc1", f); T["r1"] = r1
        lg = self.fcrun("frc2", r1)
        fear = (f32(1) / (f32(1) + np.exp(-lg.astype(f32)))).astype(f32)
        return kp.reshape(1, 5, 3), fear.reshape(1, 1)

    @staticmethod
    def y16(ah, al, sA, b):
        t = (ah.astype(f32) * f32(256)).astype(f32)
        t = (t + al.astype(f32)).astype(f32)
        t = (t * sA[None] if t.ndim == 2 else t * sA).astype(f32)
        return (t + (b[None] if t.ndim == 2 else b)).astype(f32)

    def fcrun(self, nm, x16):
        p = self.fc[nm]
        Wq = p["Wq"]
        ah = (Wq @ (x16 >> 8)).astype(np.int64)
        al = (Wq @ (x16 & 255)).astype(np.int64)
        y = self.y16(ah, al, p["sA"], p["b"])
        return y if p["inv"] is None else requant16(y, p["inv"])


def metrics(kp, fe, rk, rf):
    e = np.linalg.norm(kp - rk, axis=-1)
    fm, fx = e.mean(1), e.max(1)
    return {"frames": int(len(kp)), "wp_mean_cm": 100 * float(fm.mean()), "wp_p95_cm": 100 * float(np.percentile(fm, 95)),
            "wp_max_cm": 100 * float(fx.max()), "n_over_5cm": int((fx > 0.05).sum()), "n_over_10cm": int((fx > 0.10).sum()),
            "fear_abs_err_max": float(np.abs(fe - rf).max())}
