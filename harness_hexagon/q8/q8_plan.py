#!/usr/bin/env python3
"""Pack the static W8A8 ViPlanner (q8_model.Q8Model) into an htp plan (harness_k3ir/pack_ir.py format: OUT.plan,
OUT.wblob, OUT.cblob, OUT.names.json) using the opt-in q8 op kinds (src/htp_q8.h; kinds 100.. are unknown to every
other backend, so the plan only runs on htp).

  q8_plan.py STATS.pkl METHOD OUT_PREFIX      (METHOD S1 | S2 | S3; STATS from q8_eval.py calib)

Kinds (k3 op ip[0] = subkind; ip[30] = packed bytes, ip[31] = offset of the bank / constant part in the packed data):
  K_Q8 = 100 for all; subkinds 1 IN, 2 CONV, 3 POOL, 4 DCONV, 5 FC. Activation tensors are byte arrays (DT_I8):
  padded NHWC uint8 [H + 2p][W + 2p][C] (borders stay zero: the arena is zeroed and no kernel writes them), int16 NHWC
  [H][W][N], and 16-bit decoder tensors as two uint8 planes (lo, hi).
"""
import json, os, pickle, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q8_model as Q

MAGIC = 0x4D424B3349520001
NIN, NOUT, NW, NIP, NFP = 8, 4, 6, 40, 4
OPW = 3 + NIN + NOUT + NW + NIP + NFP
K_Q8, K_SIGMOID = 100, 36
SUB_IN, SUB_CONV, SUB_POOL, SUB_DCONV, SUB_FC, SUB_UP = 1, 2, 3, 4, 5, 6   # (k1-vipl) SUB_UP: nearest upsample (K1 only)
CV_U8, CV_V16, CV_ADDI, CV_ADDV = 0, 1, 2, 3


def f64bits(x):
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def w8_idx(k, n):
    return (k // 4) * 128 + n * 4 + k % 4


def pack_tiles(Wq):
    """Wq [N, K] int -> HMX weight tiles [nt][kt][1024] (s8), zero padded"""
    N, K = Wq.shape
    nt, kt = (N + 31) // 32, (K + 31) // 32
    Wp = np.zeros((nt * 32, kt * 32), np.int8)
    Wp[:N, :K] = Wq
    T = Wp.reshape(nt, 32, kt, 32).transpose(0, 2, 3, 1)            # [nt][kt][k][n]
    k = np.arange(32)[:, None]; n = np.arange(32)[None, :]
    idx = (k // 4) * 128 + n * 4 + k % 4
    out = np.zeros((nt, kt, 1024), np.int8)
    out[:, :, idx.ravel()] = T.reshape(nt, kt, 1024)
    return out, nt, kt


def banks(sh, ib, nt, two):
    """per column tile: bank lo {E << 10 x 32, ib x 32} [+ bank hi with E - 8]: int32 words"""
    Np = nt * 32
    shp = np.zeros(Np, np.int64); shp[:len(sh)] = sh
    ibp = np.zeros(Np, np.int64); ibp[:len(ib)] = ib
    nb = 2 if two else 1
    out = np.zeros((nt, nb, 64), np.int32)
    for t in range(nt):
        E = 24 - shp[t * 32:(t + 1) * 32]
        out[t, 0, :32] = E << 10
        out[t, 0, 32:] = ibp[t * 32:(t + 1) * 32]
        if two:
            out[t, 1, :32] = (E - 8) << 10
            out[t, 1, 32:] = ibp[t * 32:(t + 1) * 32]
    return out


def pack_fc(Wq):
    """GEMV weights [N, K] -> [Np/32][K/4][32][4] uint8 = W + 128 (vrmpy: 32 outputs x 4 consecutive k per vector;
    padded outputs hold 128 = weight 0)"""
    N, K = Wq.shape
    Np = (N + 31) // 32 * 32
    assert K % 4 == 0
    Wp = np.zeros((Np, K), np.int16); Wp[:N] = Wq
    Wp = (Wp + 128).astype(np.uint8)                                   # biased: vrmpy(Vu.ub, Rt.b) on the DSP
    return Wp.reshape(Np // 32, 32, K // 4, 4).transpose(0, 2, 1, 3).copy(), Np


class Plan:
    def __init__(self):
        self.t, self.names, self.ops, self.opnames = [], [], [], []
        self.blob = bytearray()

    def tensor(self, name, nbytes=None, nf32=None):
        if nf32 is not None:
            self.t.append([0, 0, int(nf32), 0, 0])
        else:
            self.t.append([1, 0, int(nbytes), 0, 0])
        self.names.append(name)
        return len(self.t) - 1

    def add(self, *parts):
        """append byte arrays contiguously (64-aligned start); returns (offset, [part offsets rel.], total bytes)"""
        pad = (-len(self.blob)) % 64
        self.blob += b"\0" * pad
        off = len(self.blob)
        rel = []
        for p in parts:
            pb = np.ascontiguousarray(p).tobytes()
            q = (-(len(self.blob) - off)) % 256
            self.blob += b"\0" * q
            rel.append(len(self.blob) - off)
            self.blob += pb
        return off, rel, len(self.blob) - off

    def op(self, name, kind, ins, outs, ip, fp=(), w=()):
        ipl = [0] * NIP; ipl[:len(ip)] = [int(x) for x in ip]
        fpl = [0.0] * NFP; fpl[:len(fp)] = list(fp)
        wl = [-1] * NW; wl[:len(w)] = list(w)
        rec = [kind, len(ins), len(outs)] + list(ins) + [-1] * (NIN - len(ins)) + list(outs) + [-1] * (NOUT - len(outs))
        rec += wl + ipl + [f64bits(x) for x in fpl]
        assert len(rec) == OPW
        self.ops.append(rec); self.opnames.append(name)
        return rec

    def packed(self, ip, *parts):
        off, rel, tot = self.add(*parts)
        ip[30] = tot
        ip[31] = rel[1] if len(rel) > 1 else 0
        return off

    def write(self, out, inputs, outputs, meta):
        words = [MAGIC, len(self.t), len(self.ops), len(inputs), len(outputs), len(self.blob), 64]
        for r in self.t:
            words += r
        words += inputs + outputs
        for r in self.ops:
            words += r
        np.asarray(words, dtype=np.int64).tofile(out + ".plan")
        open(out + ".wblob", "wb").write(bytes(self.blob))
        open(out + ".cblob", "wb").write(b"\0" * 64)
        meta.update({"tensors": self.names, "ops": self.opnames, "inputs": inputs, "outputs": outputs})
        open(out + ".names.json", "w").write(json.dumps(meta))


PHASE = [int(v) for v in os.environ.get("Q8_PHASE_LAYERS", "1").split(",") if v]   # stride-1 3x3 layers on the phase layout


def build(qm, out, meta, sem_hw=(360, 640)):
    """sem_hw (k1-vipl): the semantic image size; (180, 320) is ViPlanner-lite (its 6 x 10 feature map is nearest-upsampled
    into the concat by a SUB_UP op, which only the K1 / k3ir backend implements)"""
    P = Plan()
    SH, SW = sem_hw
    depth = P.tensor("depth", nf32=360 * 640)
    sem = P.tensor("sem", nf32=3 * SH * SW)
    goal = P.tensor("goal", nf32=3)
    cat = P.tensor("cat", nbytes=14 * 22 * 1024)
    for e, xin, C, Cs, H0, W0 in (("d", depth, 1, 1, 360, 640), ("s", sem, 3, 4, SH, SW)):
        # ---- input quantize -> padded NHWC (pad 3, Cs channels)
        X = P.tensor(f"{e}.in", nbytes=(H0 + 6) * (W0 + 6) * Cs)
        ip = [SUB_IN, C, H0, W0, 3, Cs]
        P.op(f"{e}.in", K_Q8, [xin], [X], ip, fp=[np.float32(1.0 / qm.sc[f"{e}.in"])])
        # ---- stem 7x7 s2 p3 -> padded (pad 1) [180][320][64]
        # K layout "stem32" (ip[22] = 1): per kernel row kh one 32-wide k-tile holding (kw, c) = 7 x Cs values, the rest
        # zero weights (the DSP builds one activation vector per input row and 4-pixel group, REPORT 16f)
        cv = qm.convs[f"{e}.stem"]
        Wq = cv.Wq.reshape(64, 7, 7, C)
        if Cs != C:
            Wq = np.concatenate([Wq, np.zeros((64, 7, 7, Cs - C), np.int64)], 3)
        W32 = np.zeros((64, 7, 32), np.int64)
        W32[:, :, :7 * Cs] = Wq.reshape(64, 7, 7 * Cs)
        tiles, nt, kt = pack_tiles(W32.reshape(64, -1))
        # stem 7x7 s2 p3 + fused maxpool 3x3 s2 p1 (ip[24] = 1) -> padded (pad 1) [90][160][64]
        Pl = P.tensor(f"{e}.pool", nbytes=(H0 // 4 + 2) * (W0 // 4 + 2) * 64)
        ip = [0] * NIP
        ip[:18] = [SUB_CONV, CV_U8, H0, W0, Cs, 3, 7, 7, 2, 3, H0 // 2, W0 // 2, 64, 64, 0, 1, kt * 32, kt]
        ip[22] = 1
        ip[24] = 1
        w0 = P.packed(ip, tiles, banks(cv.sh, cv.ib, nt, False))
        P.op(f"{e}.stem", K_Q8, [X], [Pl], ip, w=[w0])
        x, IH, IW, Cx = Pl, H0 // 4, W0 // 4, 64
        for li, N, st in Q.LAYERS:
            for bi in (0, 1):
                stride = st if bi == 0 else 1
                OH, OW = (IH - 1) // stride + 1, (IW - 1) // stride + 1
                hn, yn = f"{e}.l{li}.{bi}.h", f"{e}.l{li}.{bi}.y"
                # conv1 -> h (u8, padded 1)
                cv = qm.convs[hn]
                tiles, nt, kt = pack_tiles(cv.Wq)
                H = P.tensor(hn, nbytes=(OH + 2) * (OW + 2) * N)
                ip = [0] * NIP
                ip[:18] = [SUB_CONV, CV_U8, IH, IW, Cx, 1, 3, 3, stride, 1, OH, OW, N, N, 0, 1, kt * 32, kt]
                ip[23] = 1 if (stride == 1 and li in PHASE) else 0
                w0 = P.packed(ip, tiles, banks(cv.sh, cv.ib, nt, False))
                P.op(hn, K_Q8, [x], [H], ip, w=[w0])
                # residual: downsample (int16 NHWC [OH][OW][N]) or identity
                sk = qm.skips[yn]
                if isinstance(sk, Q.Q8Conv):
                    tiles, nt, kt = pack_tiles(sk.Wq)
                    V = P.tensor(yn + ".ds", nbytes=OH * OW * N * 2)
                    ip = [0] * NIP
                    ip[:18] = [SUB_CONV, CV_V16, IH, IW, Cx, 1, 1, 1, stride, 0, OH, OW, N, 2 * N, 0, 0, kt * 32, kt]
                    w0 = P.packed(ip, tiles, banks(sk.sh, sk.ib, nt, True))
                    P.op(yn + ".ds", K_Q8, [x], [V], ip, w=[w0])
                    skip, mode, R, q, spitch, spad = V, CV_ADDV, 0, 0, 2 * N, 0
                else:
                    skip, mode, R, q, spitch, spad = x, CV_ADDI, sk.R, sk.q, Cx, 1
                # conv2 (v16) + residual + ReLU -> y (u8); the last block of each encoder writes into the concat
                cv = qm.convs[yn]
                tiles, nt, kt = pack_tiles(cv.Wq)
                last = li == 4 and bi == 1 and (OH, OW) == (12, 20)
                if last:
                    Y, opitch, ocoff = cat, 1024, (0 if e == "d" else 512)
                else:
                    Y, opitch, ocoff = P.tensor(yn, nbytes=(OH + 2) * (OW + 2) * N), N, 0
                ip = [0] * NIP
                ip[:22] = [SUB_CONV, mode, OH, OW, N, 1, 3, 3, 1, 1, OH, OW, N, opitch, ocoff, 1, kt * 32, kt,
                           spitch, spad, R, q]
                ip[23] = 1 if li in PHASE else 0
                w0 = P.packed(ip, tiles, banks(cv.sh, cv.ib, nt, True))
                P.op(yn, K_Q8, [H, skip], [Y], ip, w=[w0])
                if li == 4 and bi == 1 and not last:   # (k1-vipl) lite: nearest upsample into the concat
                    ip = [0] * NIP
                    ip[:10] = [SUB_UP, OH, OW, N, 1, 12, 20, 1024, 0 if e == "d" else 512, 1]
                    P.op(yn + ".up", K_Q8, [Y], [cat], ip)
                x, IH, IW, Cx = Y, OH, OW, N
    # ---- decoder conv1: u8 concat (pad 1) 5x5 -> 10 x 18 x 512 u16 planes, goal term per border class
    tiles, nt, kt = pack_tiles(qm.c1_Wq)
    d1l, d1h = P.tensor("dc1.lo", nbytes=180 * 512), P.tensor("dc1.hi", nbytes=180 * 512)
    ip = [0] * NIP
    ip[:15] = [SUB_DCONV, 0, 12, 20, 1024, 1, 5, 5, 1, 10, 18, 512, kt * 32, kt, 1]
    cst = np.concatenate([qm.c1_sA.astype(np.float32), qm.c1_B.astype(np.float32).ravel(),
                          qm.c1_A.astype(np.float32).transpose(0, 2, 1).ravel()])     # sA[512] | B[9][512] | A[9][3][512]
    w0 = P.packed(ip, tiles, cst)
    P.op("dc1", K_Q8, [cat, cat, goal], [d1l, d1h], ip, fp=[qm.c1_inv], w=[w0])
    # ---- decoder conv2: 3x3 valid on the planes -> 8 x 16 x 256 u16 planes
    tiles, nt, kt = pack_tiles(qm.c2_Wq)
    d2l, d2h = P.tensor("dc2.lo", nbytes=128 * 256), P.tensor("dc2.hi", nbytes=128 * 256)
    ip = [0] * NIP
    ip[:15] = [SUB_DCONV, 1, 10, 18, 512, 0, 3, 3, 0, 8, 16, 256, kt * 32, kt, 0]
    w0 = P.packed(ip, tiles, np.concatenate([qm.c2_sA, qm.c2_b]).astype(np.float32))
    P.op("dc2", K_Q8, [d1l, d1h], [d2l, d2h], ip, fp=[qm.c2_inv], w=[w0])
    # ---- fc layers (GEMV on HVX)
    def fc(nm, lo, hi, K, N, outf=None):
        p = qm.fc[nm]
        Wp, Np = pack_fc(p["Wq"])
        sA = np.zeros(Np, np.float32); sA[:N] = p["sA"]
        b = np.zeros(Np, np.float32); b[:N] = p["b"]
        csum = np.zeros(Np, np.int32); csum[:N] = 128 * p["Wq"].sum(1) + 16384 * K    # DSP: biased-weight vrmpy correction
        ip = [0] * NIP
        if outf is None:
            ol, oh = P.tensor(nm + ".lo", nbytes=N), P.tensor(nm + ".hi", nbytes=N)
            ip[:5] = [SUB_FC, K, N, Np, 0]
            w0 = P.packed(ip, Wp, np.concatenate([sA, b, csum.view(np.float32)]))
            P.op(nm, K_Q8, [lo, hi], [ol, oh], ip, fp=[p["inv"]], w=[w0])
            return ol, oh
        ip[:5] = [SUB_FC, K, N, Np, 1]
        w0 = P.packed(ip, Wp, np.concatenate([sA, b, csum.view(np.float32)]))
        P.op(nm, K_Q8, [lo, hi], [outf], ip, w=[w0])
    fl, fh = fc("fc1", d2l, d2h, 32768, 1024)
    xl, xh = fc("fc2", fl, fh, 1024, 512)
    kp = P.tensor("keypoints", nf32=15)
    fc("fc3", xl, xh, 512, 15, kp)
    rl, rh = fc("frc1", fl, fh, 1024, 128)
    lg = P.tensor("fear_logit", nf32=1)
    fc("frc2", rl, rh, 128, 1, lg)
    fear = P.tensor("fear", nf32=1)
    P.op("fear", K_SIGMOID, [lg], [fear], [1])
    P.write(out, [depth, sem, goal], [kp, fear], meta)
    return P


def main():
    st = pickle.load(open(sys.argv[1], "rb"))
    method, out = sys.argv[2], sys.argv[3]
    sc = Q.scales_from(st, method)
    qm = Q.Q8Model(Q.load_model(), sc)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    P = build(qm, out, {"stats": sys.argv[1], "method": method})
    print(f"plan {out}: {len(P.ops)} ops, {len(P.t)} tensors, wblob {len(P.blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
