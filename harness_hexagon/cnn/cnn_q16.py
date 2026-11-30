"""W8A16 integer model of DroNet for the VTCM-resident cnn kinds (A2 task): the bit-exact reference of the board.

Activations: uint16 codes q, per-channel scale s_c and zero point z_c (value s (q - z)), stored as two byte planes (lo,
hi). Signed tensors (conv outputs without relu, adds, maxpool) use z = 32768; relu outputs z = 0 (15-bit range).
Weights: int8 per output channel; with 16-bit outputs the output scale is free, so each output channel takes
s_p = M_n 2^sh / 127 (M_n = max |W s_in|) and its weights use the full +-127 range (ideal per-channel 8-bit).
16-bit-input conv = two HMX groups over the lo and hi byte planes with the same weights:
  vL = floor((A_lo + ibL) / 2^sh) mod 2^16,  vH = floor((A_hi + ibH) / 2^(sh - 8)) mod 2^16,  p = vL + vH mod 2^16
  relu: q = max(int16(p), 0); none: q = p (offset 32768 folded into ibL).
8-bit-input conv (stem): q = floor((A + ib) / 2^sh) mod 2^16 (one group, offset in ib).
Add: q = clamp(floor((qa Ma + qb Mb + C) / 2^S), 0, 65535), 0 <= Ma, Mb < 2^14.
BN + ReLU before a conv: a threshold op q' = max(q, T_c) (value s g (q' - T)), folded with g into the weights.
Head: relu (threshold z) -> NCHW flatten -> int8 gemm, acc in int64, y = float32(acc) * alpha + beta [-> sigmoid]."""
import numpy as np
import torch
import torch.nn.functional as F

OFF = 32768


def col(a):
    return torch.from_numpy(np.asarray(a)).view(1, -1, 1, 1)


class QModel16:
    def __init__(self, ir, rng, rngc, opts=None):
        self.ir, self.o = ir, dict(opts or {})
        hr = float(self.o.get("hr", 4.0))
        self.rngc = {k: (np.minimum(lo, 0) * hr, np.maximum(hi, 0) * hr) for k, (lo, hi) in rngc.items()}
        self.qp = {"input": (np.full(3, 1.0 / 255.0), np.zeros(3, np.int64))}
        for d in ir:
            op = d["op"]
            if op == "conv":
                self._conv(d)
            elif op == "maxpool":
                self.qp[d["out"]] = self.qp[d["src"]]
            elif op == "add":
                lo, hi = self.rngc[d["out"]]
                s = np.maximum(np.maximum(-lo, hi), 1e-12) / 32767.0
                self.qp[d["out"]] = (s, np.full(len(s), OFF, np.int64))
                sa, za = self.qp[d["a"]]
                sb, zb = self.qp[d["b"]]
                r = max((sa / s).max(), (sb / s).max())
                S = 13 - int(np.ceil(np.log2(r)))
                S = min(S, 14)
                Ma = np.round(sa / s * 2.0 ** S).astype(np.int64)
                Mb = np.round(sb / s * 2.0 ** S).astype(np.int64)
                assert Ma.max() < 2 ** 14 and Mb.max() < 2 ** 14 and Ma.min() >= 0 and Mb.min() >= 0, (Ma.max(), Mb.max())
                C = np.round((OFF + 0.5) * 2.0 ** S).astype(np.int64) - za * Ma - zb * Mb
                d.update(S=S, Ma=Ma, Mb=Mb, C=C)

    def thr_of(self, src):
        """('bnrelu', v, g, bb) -> (T, s_eff); ('relu', v) -> (z, s)"""
        s, z = self.qp[src[1]]
        if src[0] == "relu":
            return z.copy(), s
        g, bb = src[2], src[3]
        assert (g > 0).all()
        T = np.clip(np.round(z - bb / (g * s)), 0, 65535).astype(np.int64)
        return T, g * s

    def _conv(self, d):
        W, b = d["W"], d["b"]
        N, C = W.shape[:2]
        src = d["src"]
        stem = src == "input"
        if isinstance(src, tuple):
            T, s_eff = self.thr_of(src)
            z_eff = T
            d["T"] = T
        else:
            s_eff, z_eff = self.qp[src]
        lo, hi = self.rngc[d["pre"]]
        relu = d["act"] == "relu"
        need = (hi if relu else np.maximum(-lo, hi)) / 32767.0
        need = np.maximum(need, 1e-12)
        M = np.abs(W * s_eff[None, :, None, None]).reshape(N, -1).max(1)
        M = np.maximum(M, 1e-30)
        sh = np.ceil(np.log2(127.0 * need / M)).astype(np.int64)
        lo_sh = 0 if stem else 8
        sh = np.clip(sh, lo_sh, 16)
        sp = M * 2.0 ** sh / 127.0
        assert (sp >= need * 0.999).all(), "output range does not fit at sh = 16"
        Wq = np.clip(np.round(W * s_eff[None, :, None, None] / sp[:, None, None, None] * (2.0 ** sh)[:, None, None, None]),
                     -127, 127).astype(np.int64)
        off = 0 if relu else OFF
        zl, zh = z_eff & 255, z_eff >> 8
        sl = (Wq * zl[None, :, None, None]).reshape(N, -1).sum(1)
        shh = (Wq * zh[None, :, None, None]).reshape(N, -1).sum(1)
        ibL = -sl + np.round((b / sp + off + 0.5) * 2.0 ** sh).astype(np.int64)
        ibH = -shh
        assert np.abs(ibL).max() < 2 ** 31 and np.abs(ibH).max() < 2 ** 31
        d.update(Wq=Wq, sh=sh, ibL=ibL, ibH=ibH, sp=sp, relu=relu, stem=stem, z_eff=z_eff, s_eff=s_eff, a16=not stem)
        self.qp[d["out"]] = (sp, np.zeros(N, np.int64) if relu else np.full(N, OFF, np.int64))

    # ---------------- integer simulation ----------------
    def run(self, x):
        V = {}
        t = torch.from_numpy(np.asarray(x, np.float32))
        V["input"] = torch.floor(t * np.float32(255.0) + np.float32(0.5)).clamp(0, 255).to(torch.int64)
        out = {}
        for d in self.ir:
            op = d["op"]
            if op == "conv":
                src = d["src"]
                xq = V[src[1] if isinstance(src, tuple) else src]
                if "T" in d:
                    xq = torch.maximum(xq, col(d["T"]))
                p = d["pad"]
                pad = d["z_eff"]
                if p:
                    xp = col(pad).expand(xq.shape[0], -1, xq.shape[2] + 2 * p, xq.shape[3] + 2 * p).clone()
                    xp[:, :, p:-p, p:-p] = xq
                else:
                    xp = xq
                Wt = torch.from_numpy(d["Wq"]).double()
                sh = col(d["sh"])
                if d["stem"]:
                    A = F.conv2d(xp.double(), Wt, stride=d["stride"]).round().long()
                    assert A.abs().max() < 2 ** 31
                    q = torch.remainder(torch.div(A + col(d["ibL"]), 2 ** sh, rounding_mode="floor"), 65536)
                else:
                    Al = F.conv2d((xp & 255).double(), Wt, stride=d["stride"]).round().long()
                    Ah = F.conv2d((xp >> 8).double(), Wt, stride=d["stride"]).round().long()
                    assert (Al + col(d["ibL"])).abs().max() < 2 ** 31 and (Ah + col(d["ibH"])).abs().max() < 2 ** 31
                    vL = torch.remainder(torch.div(Al + col(d["ibL"]), 2 ** sh, rounding_mode="floor"), 65536)
                    vH = torch.remainder(torch.div(Ah + col(d["ibH"]), 2 ** (sh - 8), rounding_mode="floor"), 65536)
                    q = torch.remainder(vL + vH, 65536)
                    if d["relu"]:
                        q = torch.where(q >= 32768, torch.zeros_like(q), q)
                V[d["out"]] = q
            elif op == "maxpool":
                V[d["out"]] = F.max_pool2d(V[d["src"]].double(), d["k"], d["s"], d["p"]).long()
            elif op == "add":
                a, b_ = V[d["a"]], V[d["b"]]
                v = a * col(d["Ma"]) + b_ * col(d["Mb"]) + col(d["C"])
                assert v.abs().max() < 2 ** 31
                V[d["out"]] = torch.div(v, 2 ** d["S"], rounding_mode="floor").clamp(0, 65535)
            elif op == "gemm":
                src = d["src"]
                xq = V[src[1]]
                z, s = self.thr_of(src)
                HW = xq.shape[2] * xq.shape[3]
                xr = (torch.maximum(xq, col(z)) - col(z)).reshape(xq.shape[0], -1)
                if "Wq" not in d:
                    Wf = d["W"] * np.repeat(s, HW)[None]
                    sc = np.abs(Wf).max(1) / 127.0
                    d["Wq"] = np.round(Wf / sc[:, None]).astype(np.int64)
                    d["alpha"] = sc.astype(np.float32)
                    d["beta"] = d["b"].astype(np.float32)
                    d["zh"] = z
                acc = xr @ torch.from_numpy(d["Wq"]).T
                y = acc.numpy().astype(np.float32) * d["alpha"][None] + d["beta"][None]
                if d.get("sigmoid"):
                    y = (np.float32(1) / (np.float32(1) + np.exp(-y))).astype(np.float32)
                out[d.get("out_final", d["out"])] = y
        self.V = V
        return out
