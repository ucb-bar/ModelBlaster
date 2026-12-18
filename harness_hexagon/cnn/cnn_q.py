"""Static W8A8 quantisation of the cnn IR (cnn_ir.py) and its bit-exact integer model (the DSP kinds in
dsp/mbhtp_cnn.c compute exactly this; the plan builder cnn_plan.py packs the same integers).

Numerics (all integer except the fp32 input quantize and output dequantize):
  activations: uint8 q with per-channel scale s_c and zero point z_c (value s_c (q - z_c)); silu (LUT) outputs share
        one (s, z) per tensor, conv outputs without a LUT and add outputs may be per channel (opts pc=1);
  conv: int8 weights per output channel, acc = sum q' w (q' = max(q, T_c) for a folded BN+ReLU input, else q; pads
        hold the value whose contribution is zero), p = clamp((acc + ib) >> sh, 0, 255)  (the HMX output convert,
        power-of-two requant: the per-channel weight scale absorbs the fraction);
        act silu: q = LUT[p] (256-entry table); relu: z_p = 0 and the saturation is the relu; v16: int16 wrap of
        (acc + ib) >> sh (two converts), dequantised to fp32 by * s at the output;
  add: clamp((qa Ma_c + qb Mb_c + C_c) >> S, 0, 255) (per channel coefficients);  maxpool / up2: on q;
  concat / split: views (per-channel s, z).
"""
import numpy as np
import torch
import torch.nn.functional as F

SILU_LO = -8.0          # pre-activation clip for silu inputs (silu(-8) = -0.0027)


def silu(x):
    return x / (1.0 + np.exp(-x))


def uq(lo, hi):
    """uint8 scale / zero point covering [lo, hi] (0 included); scalars or per-channel arrays"""
    lo, hi = np.minimum(np.asarray(lo, np.float64), 0.0), np.maximum(np.asarray(hi, np.float64), 0.0)
    s = np.where(hi > lo, (hi - lo) / 255.0, 1.0)
    z = np.clip(np.round(-lo / s), 0, 255).astype(np.int64)
    return s, z


class QModel:
    def __init__(self, ir, rng, rngc, opts=None):
        """rng: name -> (lo, hi) per tensor, rngc: name -> (lo[C], hi[C]) per channel (calibration)"""
        self.ir, self.o = ir, dict(opts or {})
        hr = float(self.o.get("hr", 1.0))
        self.rng = {k: (lo * hr, hi * hr) for k, (lo, hi) in rng.items()}
        self.rngc = {k: (lo * hr, hi * hr) for k, (lo, hi) in rngc.items()}
        self.inp = ir[0]["src"]                 # graph input name ("input"; forest_dog export: "images")
        self.qp = {self.inp: (np.full(3, 1.0 / 255.0), np.zeros(3, np.int64))}
        self.byo = {d["out"]: d for d in ir if "out" in d}
        for d in ir:
            if d["op"] == "conv":
                self._conv(d)
            elif d["op"] == "add":
                C = d["shape"][1]
                if self.o.get("pc"):
                    s, z = uq(*self.rngc[d["out"]])
                else:
                    s, z = uq(*self.rng[d["out"]])
                    s, z = np.full(C, s), np.full(C, z, np.int64)
                self.qp[d["out"]] = (s, z)
            elif d["op"] in ("maxpool", "up2"):
                self.qp[d["out"]] = self.cq(d["src"])
            elif d["op"] == "concat":
                ss, zz = zip(*[self.cq(t) for t in d["srcs"]])
                self.qp[d["out"]] = (np.concatenate(ss), np.concatenate(zz))
            elif d["op"] == "split":
                s, z = self.cq(d["src"])
                self.qp[d["out"]] = (s[d["c0"]:d["c1"]], z[d["c0"]:d["c1"]])

    def cq(self, v):
        """per-channel (s, z) of a value"""
        return self.qp[v[1] if isinstance(v, tuple) else v]

    def _conv(self, d):
        W, b = d["W"], d["b"]
        N, C = W.shape[:2]
        src = d["src"]
        s_in, z_in = self.cq(src)
        if isinstance(src, tuple) and src[0] == "bnrelu":
            g, bb = src[2], src[3]
            assert (g > 0).all()
            Tstar = z_in - bb / (g * s_in)
            T = np.clip(np.round(Tstar), 0, 255).astype(np.int64)
            s_eff, z_eff = g * s_in, T
            d["T"] = T
        else:
            s_eff, z_eff = s_in, z_in
        lo, hi = self.rng[d["pre"]]
        pc = bool(self.o.get("pc"))
        if d["act"] == "silu":
            lo = max(lo, self.o.get("silu_lo", SILU_LO))
            sp, zp = uq(lo, hi)
            so, zo = uq(*self.rng[d["out"]])
            x = sp * (np.arange(256) - zp)
            d["lut"] = np.clip(np.round(silu(x) / so) + zo, 0, 255).astype(np.int64)
            self.qp[d["out"]] = (np.full(N, so), np.full(N, zo, np.int64))
            sp, zp = np.full(N, sp), np.full(N, zp, np.int64)
            d["mode"] = "lut"
        elif d.get("v16"):
            m = max(abs(lo), abs(hi)) * float(self.o.get("v16hr", 1.05))     # int16 output headroom (wraps past it)
            sp, zp = np.full(N, m / 32000.0), np.zeros(N, np.int64)
            self.qp[d["out"]] = (sp, zp)
            d["mode"] = "v16"
        else:
            if pc:
                clo, chi = self.rngc[d["pre"]]
                sp, zp = uq(np.zeros(N) if d["act"] == "relu" else clo, chi)
            else:
                sp, zp = uq(0.0 if d["act"] == "relu" else lo, hi)
                sp, zp = np.full(N, sp), np.full(N, zp, np.int64)
            self.qp[d["out"]] = (sp, zp)
            d["mode"] = "u8"
        Wr = W * s_eff[None, :, None, None] / sp[:, None, None, None]          # output LSB per input LSB
        mx = np.abs(Wr).reshape(N, -1).max(1)
        mx[mx == 0] = 1e-30
        wmax = float(self.o.get("wmax", 127))
        sh = np.clip(np.floor(np.log2(wmax / mx)).astype(np.int64), 0, 24 if wmax == 127 else 40)
        Wq = np.clip(np.round(Wr * (2.0 ** sh)[:, None, None, None]), -wmax, wmax).astype(np.int64)
        zsum = (Wq * z_eff[None, :, None, None]).reshape(N, -1).sum(1)
        half = 0.0 if d["mode"] == "v16" else 0.5
        ib = -zsum + np.round((b / sp + zp + half) * 2.0 ** sh).astype(np.int64)
        if d["mode"] == "v16":
            ib = ib + np.where(sh > 0, 2 ** np.maximum(sh - 1, 0), 0)
        d.update(Wq=Wq, sh=sh, ib=ib, sp=sp, zp=zp, s_eff=s_eff, z_eff=z_eff,
                 wlev=float(np.mean(np.abs(Wq).reshape(N, -1).max(1))))

    def add_coef(self, d):
        sa, za = self.cq(d["a"])
        sb, zb = self.cq(d["b"])
        so, zo = self.qp[d["out"]]
        S = 15 - int(np.ceil(np.log2(max((sa / so).max(), (sb / so).max()))))
        Ma, Mb = np.round(sa / so * 2.0 ** S).astype(np.int64), np.round(sb / so * 2.0 ** S).astype(np.int64)
        Cc = np.round((zo + 0.5) * 2.0 ** S).astype(np.int64) - za * Ma - zb * Mb
        d.update(S=S, Ma=Ma, Mb=Mb, C=Cc)

    # ---------------- integer simulation ----------------
    def run(self, x):
        """x [N, 3, H, W] float32 -> dict of outputs (float32 numpy)"""
        V = {}
        t = torch.from_numpy(np.asarray(x, np.float32))
        V[getattr(self, "inp", "input")] = torch.floor(t * np.float32(255.0) + np.float32(0.5)).clamp(0, 255).to(torch.int64)
        out = {}
        col = lambda a: torch.from_numpy(np.asarray(a)).view(1, -1, 1, 1)
        for d in self.ir:
            op = d["op"]
            if op == "conv":
                xq = self.get(V, d["src"])
                if "T" in d:
                    xq = torch.maximum(xq, col(d["T"]))
                    pad = d["T"]
                else:
                    pad = d["z_eff"]
                p = d["pad"]
                if p:
                    xp = col(pad).expand(xq.shape[0], -1, xq.shape[2] + 2 * p, xq.shape[3] + 2 * p).clone()
                    xp[:, :, p:-p, p:-p] = xq
                else:
                    xp = xq
                acc = F.conv2d(xp.double(), torch.from_numpy(d["Wq"]).double(), stride=d["stride"]).round().long()
                v = torch.div(acc + col(d["ib"]), 2 ** col(d["sh"]), rounding_mode="floor")
                if d["mode"] == "v16":
                    V[d["out"]] = ((v + 32768) % 65536) - 32768
                    continue
                v = v.clamp(0, 255)
                if d["mode"] == "lut":
                    v = torch.from_numpy(d["lut"])[v]
                V[d["out"]] = v
            elif op == "add":
                if "S" not in d:
                    self.add_coef(d)
                a, b = self.get(V, d["a"]), self.get(V, d["b"])
                V[d["out"]] = torch.div(a * col(d["Ma"]) + b * col(d["Mb"]) + col(d["C"]), 2 ** d["S"],
                                        rounding_mode="floor").clamp(0, 255)
            elif op == "concat":
                V[d["out"]] = torch.cat([self.get(V, t) for t in d["srcs"]], 1)
            elif op == "split":
                V[d["out"]] = self.get(V, d["src"])[:, d["c0"]:d["c1"]]
            elif op == "maxpool":
                V[d["out"]] = F.max_pool2d(self.get(V, d["src"]).double(), d["k"], d["s"], d["p"]).long()   # pads -inf
            elif op == "up2":
                V[d["out"]] = self.get(V, d["src"]).repeat_interleave(2, 2).repeat_interleave(2, 3)
            elif op == "gemm":
                src = d["src"]
                assert src[0] == "relu"
                xq = self.get(V, src[1])
                s, z = self.cq(src[1])
                HW = xq.shape[2] * xq.shape[3]
                xr = (torch.maximum(xq, col(z)) - col(z)).reshape(xq.shape[0], -1)       # max(q, z) - z, NCHW flatten
                if "Wq" not in d:
                    Wf = d["W"] * np.repeat(s, HW)[None]                                   # per input element scale
                    sc = np.abs(Wf).max(1) / 127.0
                    d["Wq"] = np.round(Wf / sc[:, None]).astype(np.int64)
                    d["alpha"] = sc.astype(np.float32)
                    d["beta"] = d["b"].astype(np.float32)
                acc = xr @ torch.from_numpy(d["Wq"]).T
                y = acc.numpy().astype(np.float32) * d["alpha"][None] + d["beta"][None]
                if d.get("sigmoid"):
                    y = (np.float32(1) / (np.float32(1) + np.exp(-y))).astype(np.float32)
                out[d.get("out_final", d["out"])] = y
        for d in self.ir:
            if d["op"] == "conv" and d["mode"] == "v16":
                out[d["out"]] = V[d["out"]].numpy().astype(np.float32) * d["sp"].astype(np.float32)[None, :, None, None]
        self.V = V
        return out

    def get(self, V, v):
        return V[v[1] if isinstance(v, tuple) else v]
