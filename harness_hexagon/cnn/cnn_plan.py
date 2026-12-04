#!/usr/bin/env python3
"""Pack a static W8A8 cnn model (cnn_q.QModel) into an htp plan of VTCM-resident cnn ops (opt-in kinds: K_Q8 = 100 with
q8 subkinds 32.., DSP side dsp/mbhtp_cnn.c, host side src/htp_cnn.c).

Design (REPORT 16g): the whole network lives in VTCM. Weights, LUTs, bias banks and every activation plane are laid out
here at build time (one VTCM image, loaded by the LOAD op once per process); ops reference VTCM offsets.
Activation plane = one 32-channel block of a tensor, uint8, row-major [padded pixel][32 lanes], padding 1, row pitch
Wp = W + 2 pixels; pixel p = (y + 1) Wp + (x + 1); A0 (= address of p = Wp + 1) is 2048-aligned so the HMX output tiles
of a stride-1 conv over the "o-space" o = y Wp + x land in place (o -> p = o + Wp + 1; the two garbage columns land on
the pads and are rewritten with the pad value). Every k-tile of a conv is one (plane, pixel shift) pair: the pack copies
64 shifted pixel rows of 32 bytes into the HMX activation tile layout (two byte shuffles per vector). Stride-2 convs read
space-to-depth phase planes (S2D op). Concat / split are views; per-channel scales of concat members are folded into
the consumer weights.

  cnn_plan.py yolo|dronet QM.pkl OUT_PREFIX [--dump] [--fold=s2d,...]  (default all folds; --fold= none)
  cnn_plan.py fdyolo QM.pkl OUT_PREFIX --live    forest_dog YOLOv8n (192 x 320, boxes / scores outputs)
  cnn_plan.py hwyolo QM.pkl OUT_PREFIX --live [--stream[=WB_KB]] [--ring=KB] [--hch=N] [--cm]
                                                 hw-suite YOLO rungs (yolov8{n,s,m,l} at 320, [1, 144, H, W] head outputs)

--live (vq-fd-small): activation planes, per-op pack / pool scratch and the input / output stages share VTCM by liveness
(first fit over op steps; constants stay resident), so networks whose planes do not fit at once still run from one VTCM
image. A plane's VTCM is then not pad-initialised by LOAD any more: a FILL op (subkind 46) before its producer rewrites
the pads the producer does not write (top pad row + left pad of row 1, bottom pad row) for every plane whose pads a
consumer reads. Rectangular inputs (IN d[9] = W), graph outputs as row-pitched [C, sum H W] tensors (OUTP, subkind 47:
the export's head reshape + concat).

vq-yolo-htp (format 4, opt-in; old plans keep format 3 and their bytes):
- 4D graph-output concats ([1, C, H, W]: the hw-suite wrappers' per-scale [box | cls]) are OUTP records under --live.
- --ring=KB: a conv whose pack scratch (MT x kt x 2 KB, every row tile's k-tiles) exceeds KB packs into a ring of R row
  tiles instead (R x kt x 2 KB; packers wait until HMX has finished row r - R). Conv ext block (d[13] bit 3).
- --stream[=WB_KB]: conv weight tiles stay in DDR (appended to the LOAD data after the constants image; LOAD copies the
  constants only) and stream into pool buffers allocated by liveness from their issue step to their conv. Issue rule:
  at the start of conv i, every not yet issued conv j > i whose weights, summed over the issued and not yet consumed
  convs after i, stay within WB_KB (default 2048) is issued; conv i + 1 is always issued by conv i at the latest. The
  first window is issued by a WPF op (subkind 48) before IN. Requests go on the executor's UDMA chain (the cnn body
  issues no other DMA between IN and the outputs) in plan order; a conv waits for its own request (the HMX thread,
  before its first tile; packing starts meanwhile).
- --hch=N: HMX instructions of up to N (<= 32) k-tiles, decoupled from the pack unit (8): probe atime puts :deep at ~31 ns
  per instruction + 3.4 ns per k-tile, so 8-tile instructions cost 7.3 ns / tile and 32-tile ones 4.4 (conv d[14]).
- --cm: k-tiles in natural row order ([64 px][32 ch], what HMX :deep:cm reads at a 2048-aligned address, probe 30d): the
  pack is a plain copy (no byte shuffles) and the output tiles need no row restore (conv d[15] bit 1). Same integers.
"""
import json, os, pickle, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MAGIC = 0x4D424B3349520001
NIN, NOUT, NW, NIP, NFP = 8, 4, 6, 40, 4
OPW = 3 + NIN + NOUT + NW + NIP + NFP
K_Q8 = 100
SUB_LOAD, SUB_IN, SUB_CONV, SUB_S2D, SUB_ADD, SUB_POOL, SUB_UP2, SUB_OUT, SUB_HEAD = 32, 33, 34, 35, 36, 37, 38, 39, 40
SUB_FILL, SUB_OUTP = 46, 47           # --live pad re-init; pitched graph output (mbhtp_cnn.c cnn_fill_op / cnn_outp)
SUB_WPF = 48                          # vq-yolo-htp: issue weight-stream requests (format 4)
SUB_SPILL, SUB_RESTORE = 49, 50       # vq-yolo-htp: group cuts (format 4, --cuts)
POOL_SCR = 8 * 65536                  # pool_one scratch: 64 KB per worker
MODE_U8, MODE_LUT, MODE_V16 = 0, 1, 2
FOLD_ALL = ()                # opt-in (--fold=s2d,add): measured slower on YOLOv8n (epilogue scatter lengthens the conv critical path)
VTCM_BYTES = 8 << 20
CNN_FMT = 3                 # descriptor format (LOAD ip[5]; mbhtp_cnn.c CNN_FMT): 3 = conv d[13] bit 1 phase scatter table
CNN_FMT4 = 4                # vq-yolo-htp: conv d[13] bit 3 = ext block (pack ring, weight-stream wait / issues), WPF op


def f64bits(x):
    return struct.unpack("<q", struct.pack("<d", float(x)))[0]


def al(x, a):
    return (x + a - 1) // a * a


def pack_w(Wk):
    """Wk [N, K] int (K = kt * 32) -> HMX weight tiles [nt][kt][1024] (s8): (k/4)*128 + n*4 + k%4"""
    N, K = Wk.shape
    nt, kt = (N + 31) // 32, K // 32
    Wp = np.zeros((nt * 32, K), np.int8)
    Wp[:N] = Wk
    T = Wp.reshape(nt, 32, kt, 32).transpose(0, 2, 3, 1)            # [nt][kt][k][n]
    k = np.arange(32)[:, None]; n = np.arange(32)[None, :]
    idx = ((k // 4) * 128 + n * 4 + k % 4).ravel()
    out = np.zeros((nt, kt, 1024), np.int8)
    out[:, :, idx] = T.reshape(nt, kt, 1024)
    return out


def lut_tables(lut):
    """256-entry byte LUT -> two 128-byte vlut32 table vectors (probed on hexagon-sim: segment s of table t holds
    entries 128 t + 32 s + j at byte (s & 1) * 64 + 2 j + (s >> 1))"""
    T = np.zeros((2, 128), np.uint8)
    for t in range(2):
        for s in range(4):
            for j in range(32):
                T[t, (s & 1) * 64 + 2 * j + (s >> 1)] = lut[128 * t + 32 * s + j]
    return T


class Plane:
    def __init__(self, name, H, W, Wp=None, rows=None):
        self.name, self.H, self.W = name, H, W
        self.Wp = Wp if Wp is not None else W + 2
        self.rows = rows if rows is not None else H + 2          # padded rows
        self.s = np.ones(32); self.z = np.zeros(32, np.int64)
        self.pv = np.zeros(32, np.int64)                         # pad value per lane
        self.p0 = self.A0 = None
        self.mt = 0                                              # o-space tiles written by a conv into it

    def npix(self):
        return self.rows * self.Wp


class VImg:
    """VTCM image builder (bump allocator)"""
    def __init__(self):
        self.buf = bytearray()

    def alloc(self, n, a=128, init=None):
        off = al(len(self.buf), a)
        self.buf += b"\0" * (off - len(self.buf))
        self.buf += (bytes(init) if init is not None else b"\0" * n)
        assert len(self.buf) == off + n
        return off

    def put(self, arr, a=128):
        b = np.ascontiguousarray(arr).tobytes()
        return self.alloc(len(b), a, b)


class Plan:
    def __init__(self):
        self.t, self.names, self.ops, self.opnames = [], [], [], []
        self.blob = bytearray()

    def tensor(self, name, nbytes=None, nf32=None):
        self.t.append([0, 0, int(nf32), 0, 0] if nf32 is not None else [1, 0, int(nbytes), 0, 0])
        self.names.append(name)
        return len(self.t) - 1

    def op(self, name, sub, ins, outs, ip, data, fp=()):
        pad = (-len(self.blob)) % 256
        self.blob += b"\0" * pad
        off = len(self.blob)
        b = bytes(data)
        self.blob += b
        ipl = [0] * NIP
        ipl[:len(ip)] = [int(x) for x in ip]
        ipl[0] = sub
        ipl[30] = len(b)
        ipl[31] = 0
        fpl = [0.0] * NFP; fpl[:len(fp)] = list(fp)
        wl = [-1] * NW; wl[0] = off
        rec = [K_Q8, len(ins), len(outs)] + list(ins) + [-1] * (NIN - len(ins)) + list(outs) + [-1] * (NOUT - len(outs))
        rec += wl + ipl + [f64bits(x) for x in fpl]
        assert len(rec) == OPW
        self.ops.append(rec); self.opnames.append(name)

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


def i32(*v):
    return np.asarray(v, np.int64).astype(np.int32).tobytes()


class Builder:
    def __init__(self, qm, net, dump=False, fold=None, live=False, stream=None, ring=None):
        self.qm, self.net, self.dump, self.live = qm, net, dump, live
        self.stream = stream             # None, or the issue window in bytes (--stream)
        self.ring = ring                 # None, or the pack scratch cap in bytes above which a conv packs into a ring
        self.hch = 0                     # format 4: k-tiles per HMX instruction (conv d[14]; 0 = the pack unit size)
        self.cuts = set()                # format 4: group cuts after these steps (--cuts=k,..; SPILL / LOAD / RESTORE)
        self.dpack = 0.0                 # format 4 + cm: share of each row's k-tiles copied by VTCM -> VTCM UDMA (--dpack=F)
        self.cm = False                  # format 4: natural [px][32] k-tiles read by HMX :deep:cm (conv d[15] bit 1; probe 30d)
        self.fold = set(FOLD_ALL if fold is None else fold)    # compile-time layout folds (see emit)
        self.ir = qm.ir
        self.V = VImg()
        self.P = Plan()
        self.planes = []                 # all planes, allocation order
        self.cmap = {}                   # value -> list of (plane, lane) per channel
        self.stats = []
        self.scr_need = 0
        self.dumps = []
        self.cons = {}
        for d in self.ir:
            for k in ("src", "a", "b"):
                if k in d and (k == "src" or d["op"] == "add"):
                    v = d[k][1] if isinstance(d[k], tuple) else d[k]
                    self.cons.setdefault(v, []).append(d)
            for v in d.get("srcs", []):
                self.cons.setdefault(v, []).append(d)

    # ---------------- planes ----------------
    def new_plane(self, name, H, W, s, z, Wp=None, rows=None):
        pl = Plane(name, H, W, Wp, rows)
        pl.s[:len(s)] = s; pl.z[:len(z)] = z
        pl.pv[:len(z)] = z
        self.planes.append(pl)
        return pl

    def alloc_planes(self):
        """A0 (address of p = Wp + 1) 2048-aligned; the plane holds its pad value everywhere at load"""
        for pl in self.planes:
            Wp = pl.Wp
            lead = (Wp + 1) * 32
            tail = (max(pl.npix() - (Wp + 1), pl.mt * 64) + 2 * Wp + 8) * 32
            A0 = al(len(self.V.buf) + lead, 2048)
            start = A0 - lead
            n = lead + tail
            self.V.buf += b"\0" * (start - len(self.V.buf))
            self.V.buf += np.tile(pl.pv.astype(np.uint8), (n + 31) // 32)[:n].tobytes()
            pl.p0, pl.A0 = start, A0

    def chans(self, v):
        if isinstance(v, tuple):
            v = v[1]
        return self.cmap[v]

    # ---------------- op emitters ----------------
    def conv(self, d, src_planes, phase=None):
        """d: IR conv; src lane map from cmap; emits CONV (+ S2D if stride 2)"""
        qm = self.qm
        Wq, sh, ib = d["Wq"], d["sh"], d["ib"]
        N, C, KH, KW = Wq.shape
        OH, OW = d["shape"][2:]
        cm = self.chans(d["src"]) if not d.get("stem") else [None] * C
        assert len(cm) == C
        Wpo = OW + 2
        # k items: (plane, shift, lane map)
        items = []
        if d.get("stem"):
            pl = self.stem_plane
            items.append((pl, pl.Wp + 1, None))
            Kfull = np.zeros((N, 32), np.int64)
            Kfull[:, :27] = Wq.transpose(0, 2, 3, 1).reshape(N, 27)      # (kh, kw, c)
            K = [Kfull]
        else:
            K = []
            planes_used = []
            for (pl, ln) in cm:
                if pl not in planes_used:
                    planes_used.append(pl)
            for kh in range(KH):
                for kw in range(KW):
                    for pl in planes_used:
                        if d["stride"] == 1:
                            assert pl.Wp == Wpo and pl.W == OW
                            if KH == 1:
                                shift = pl.Wp + 1
                            else:
                                shift = kh * pl.Wp + kw
                            src = pl
                        else:
                            if KH == 1:
                                ph = self.phases(pl, d)[(1, 1)]
                                shift = 0
                            else:
                                ph = self.phases(pl, d)[(kh & 1, kw & 1)]
                                shift = (kh >> 1) * ph.Wp + (kw >> 1)
                            src = ph
                        Wk = np.zeros((N, 32), np.int64)
                        for c, (pc, ln) in enumerate(cm):
                            if pc is pl:
                                Wk[:, ln] = Wq[:, c, kh, kw]
                        items.append((src, shift, pl))
                        K.append(Wk)
        kt = len(items)
        Wk = np.concatenate(K, 1)
        # output planes
        mode = {"lut": MODE_LUT, "u8": MODE_U8, "v16": MODE_V16}[d["mode"]]
        lane0 = d.get("lane0", 0)
        nct = (N + lane0 + 31) // 32
        Wfull = np.zeros((nct * 32, Wk.shape[1]), np.int64)
        Wfull[lane0:lane0 + N] = Wk
        ibf = np.zeros(nct * 32, np.int64); ibf[lane0:lane0 + N] = ib
        shf = np.zeros(nct * 32, np.int64); shf[lane0:lane0 + N] = sh
        so, zo = qm.qp[d["out"]]
        outs, cmo = [], []
        MT = -(-OH * Wpo // 64)
        for j in range(nct):
            ss = np.ones(32); zz = np.zeros(32, np.int64)
            for n in range(32):
                c = j * 32 + n - lane0
                if 0 <= c < N:
                    ss[n] = so[c]; zz[n] = zo[c]
            lo = self.new_plane(f"{d['out']}#{j}", OH, OW, ss, zz)
            lo.mt = MT
            hi = None
            if mode == MODE_V16:
                hi = self.new_plane(f"{d['out']}#{j}hi", OH, OW, ss, zz)
                hi.mt = MT
            outs.append((lo, hi))
        for c in range(N):
            cmo.append((outs[(c + lane0) // 32][0], (c + lane0) % 32))
        self.cmap[d["out"]] = cmo
        wt = pack_w(Wfull)
        nb = 2 if mode == MODE_V16 else 1
        bk = np.zeros((nct, nb, 64), np.int32)
        for t in range(nct):
            E = 24 - shf[t * 32:(t + 1) * 32]
            bk[t, 0, :32] = E << 10
            bk[t, 0, 32:] = ibf[t * 32:(t + 1) * 32]
            if nb == 2:
                bk[t, 1, :32] = (E - 8) << 10
                bk[t, 1, 32:] = ibf[t * 32:(t + 1) * 32]
        assert np.abs(ibf).max() < 2 ** 31
        rec = dict(kind="conv", d=d, items=items, wt=wt, bk=bk, nct=nct, kt=kt, MT=MT, Wpo=Wpo, OH=OH, OW=OW, mode=mode,
                   outs=outs, nb=nb)
        if mode == MODE_LUT:
            rec["lut"] = lut_tables(d["lut"])
        if "T" in d:
            rec["thr"] = d["T"]
        self.scr_need = max(self.scr_need, MT * kt * 2048)
        self.stats.append((d["out"], MT, kt, nct))
        return rec

    def phases(self, pl, d):
        """space-to-depth phase planes of a padded plane for stride-2 consumers (shared per source plane)"""
        if not hasattr(pl, "ph"):
            OH, OW = d["shape"][2:]
            pl.ph = {}
            pl.ph_geom = (OH, OW)
            for a in (0, 1):
                for b in (0, 1):
                    ph = self.new_plane(f"{pl.name}@{a}{b}", OH, OW, pl.s, pl.z, Wp=OW + 2, rows=OH + 2)
                    ph.pv = pl.pv.copy()
                    pl.ph[(a, b)] = ph
            self.ops_pending.append(dict(kind="s2d", src=pl))
        assert pl.ph_geom == tuple(d["shape"][2:]), (pl.name, pl.ph_geom, d["shape"])
        return pl.ph

    # ---------------- build ----------------
    def build(self):
        qm, ir = self.qm, self.ir
        self.recs = []
        self.ops_pending = []
        # input / stem
        first = ir[0]
        assert first["op"] == "conv" and first["src"] == getattr(qm, "inp", "input") and first["stride"] == 2 and first["k"] == 3
        S = 160 if self.net == "yolo" else 112
        OH, OW = first["shape"][2:]
        IH, IW = (S, S) if self.net in ("yolo", "dronet") else (2 * OH, 2 * OW)
        self.stem_plane = self.new_plane("stem_i2c", OH, OW, np.ones(32), np.zeros(32, np.int64))
        self.stem_plane.mt = -(-OH * (OW + 2) // 64)
        self.recs.append(dict(kind="in", S=S, H=IH, W=IW, pl=self.stem_plane, OH=OH, OW=OW))
        # lane offsets: a conv whose output is an add operand takes the partner's lanes
        for d in ir:
            if d["op"] == "add":
                pass
        for d in ir:
            op = d["op"]
            if op == "conv":
                if d is first:
                    d["stem"] = True
                # lane0: add partner alignment
                for a in [x for x in self.cons.get(d["out"], []) if x["op"] == "add"]:
                    other = a["b"] if a["a"] == d["out"] else a["a"]
                    if other in self.cmap:
                        d["lane0"] = self.cmap[other][0][1]
                self.ops_pending = []
                r = self.conv(d, None)
                self.recs += self.ops_pending
                self.recs.append(r)
            elif op == "add":
                ca, cb = self.chans(d["a"]), self.chans(d["b"])
                assert [l for _, l in ca] == [l for _, l in cb], "add lanes differ"
                if "S" not in d:
                    qm.add_coef(d)
                C = len(ca)
                so, zo = qm.qp[d["out"]]
                pa = []
                for p in ca:
                    if p[0] not in pa:
                        pa.append(p[0])
                outs = []
                cmo = []
                for i, pl in enumerate(pa):
                    ss = np.ones(32); zz = np.zeros(32, np.int64)
                    for c, (pc, ln) in enumerate(ca):
                        if pc is pl:
                            ss[ln] = so[c]; zz[ln] = zo[c]
                    op_ = self.new_plane(f"{d['out']}#{i}", pl.H, pl.W, ss, zz)
                    outs.append(op_)
                for c, (pc, ln) in enumerate(ca):
                    cmo.append((outs[pa.index(pc)], ln))
                self.cmap[d["out"]] = cmo
                pb = [cb[[k for k, (pc, _) in enumerate(ca) if pc is pl][0]][0] for pl in pa]
                self.recs.append(dict(kind="add", d=d, pa=pa, pb=pb, outs=outs, ca=ca))
            elif op == "concat":
                cm = []
                for t in d["srcs"]:
                    cm += self.chans(t)
                self.cmap[d["out"]] = cm
                if d.get("graph_out") and self.live:          # vq-yolo-htp: [1, C, H, W] output -> one OUTP, pitch H W
                    OH_, OW_ = d["shape"][2:]
                    self.recs.append(dict(kind="outp", d=dict(out=d["out"], shape=(1, len(cm), OH_ * OW_)), src=d["out"],
                                          cm=cm, OH=OH_, OW=OW_, col=0))
                elif d.get("graph_out"):
                    self.recs.append(dict(kind="out", d=d, cm=cm))
            elif op == "split":
                self.cmap[d["out"]] = self.chans(d["src"])[d["c0"]:d["c1"]]
            elif op in ("maxpool", "up2"):
                cm = self.chans(d["src"])
                pa = []
                for p in cm:
                    if p[0] not in pa:
                        pa.append(p[0])
                OH, OW = d["shape"][2:]
                outs = []
                for i, pl in enumerate(pa):
                    o = self.new_plane(f"{d['out']}#{i}", OH, OW, pl.s, pl.z)
                    o.pv = pl.pv.copy()
                    outs.append(o)
                self.cmap[d["out"]] = [(outs[pa.index(pc)], ln) for pc, ln in cm]
                self.recs.append(dict(kind=op, d=d, pa=pa, outs=outs))
            elif op == "flatout":
                C0, ncol = 0, 0
                for t in d["srcs"]:
                    cm = self.chans(t)
                    sh_ = [x for x in ir if x.get("out") == t][0]["shape"]
                    self.recs.append(dict(kind="outp", d=d, src=t, cm=cm, OH=sh_[2], OW=sh_[3], col=ncol))
                    ncol += sh_[2] * sh_[3]
                assert ncol == d["shape"][2], (ncol, d["shape"])
            elif op == "gemm":
                if not any(r["kind"] == "head" for r in self.recs):
                    gs = [x for x in ir if x["op"] == "gemm"]
                    self.recs.append(dict(kind="head", gs=gs))
        # bnrelu consumers want pad 0 on their source planes (T >= 0); maxpool sources too (pads must never win)
        for r in self.recs:
            if r["kind"] == "conv" and "thr" in r:
                for (src, sh_, pl) in r["items"]:
                    src.pv[:] = 0
                    pl.pv[:] = 0
            if r["kind"] == "maxpool":
                for pl in r["pa"]:
                    # pool kernel bounds pads explicitly; nothing needed
                    pass
        if "add" in self.fold:
            self.fold_adds()
        outs_r = [r for r in self.recs if r["kind"] == "out"]
        for i, r in enumerate(outs_r):
            r["oi"], r["nout"] = i, len(outs_r)
        if self.live:
            assert not self.fold, "--live: layout folds not supported"
            self.alloc_live()
        else:
            self.alloc_all()
        self.emit()

    def fold_adds(self):
        """residual add whose one operand is a conv output read by nothing else -> computed in that conv's epilogue
        (format 3, conv d[13] bit 2); the add output planes then take the conv's o-space tile count"""
        prod = {}
        for r in self.recs:
            if r["kind"] == "conv" and r["mode"] in (MODE_U8, MODE_LUT):
                for j, (lo, hi) in enumerate(r["outs"]):
                    prod[id(lo)] = (r, j)
        for r in self.recs:
            if r["kind"] != "add":
                continue
            d = r["d"]
            for side, planes in (("b", r["pb"]), ("a", r["pa"])):
                v = d[side]
                if isinstance(v, tuple) or len(self.cons.get(v, [])) != 1:
                    continue
                if not all(id(p) in prod for p in planes):
                    continue
                cr = prod[id(planes[0])][0]
                if any(prod[id(p)][0] is not cr for p in planes) or cr["d"]["out"] != v:
                    continue
                cr["adds"] = {}
                for i, (pa, pb, po) in enumerate(zip(r["pa"], r["pb"], r["outs"])):
                    j = prod[id(pa if side == "a" else pb)][1]
                    cr["adds"][j] = (r, i, side == "a")
                    po.mt = max(po.mt, cr["MT"])
                r["folded"] = True
                break

    def alloc_all(self):
        V = self.V
        # constants first: weights, banks, luts, thresholds, pad patterns
        for r in self.recs:
            if r["kind"] == "conv":
                r["wt_off"] = V.put(r["wt"], 2048)
                r["bk_off"] = V.put(r["bk"], 256)
                r["lut_off"] = V.put(r["lut"], 128) if "lut" in r else 0
        for pl in self.planes:
            pl.pat_off = V.put(np.tile(pl.pv.astype(np.uint8), 4), 128)
        self.alloc_planes()
        self.scr_off = V.alloc(max(self.scr_need, 1 << 16) + 65536, 2048)
        # input staging for the stem: fp32 image + quantized padded channels
        S = self.recs[0]["S"]
        in_bytes = 3 * S * S * 4
        q_bytes = 3 * (S + 2) * al(S + 2 + 128, 128)
        oc0 = [len(r["cm"]) * r["d"]["shape"][2] * (r["d"]["shape"][3] + 2) * 4 + 256 for r in self.recs if r["kind"] == "out"]
        self.in_stage = V.alloc(max(al(in_bytes, 2048) + q_bytes, oc0[0] if oc0 else 0), 2048)   # also output 0 stage
        self.in_q = self.in_stage + al(in_bytes, 2048)
        self.out_stages = [self.in_stage] + [V.alloc(n, 2048) for n in oc0[1:]]
        self.tscr = V.alloc(4 * 32768, 2048)                  # per-thread VTCM scratch (transposes)
        V.alloc(65536, 2048)                                 # slack: reads past the last plane stay inside VTCM
        assert len(V.buf) <= VTCM_BYTES - (64 << 10), f"VTCM image {len(V.buf)} B too large"

    def steps(self):
        """execution step per rec: consecutive recs that emit() merges into one multi op (s2d of any planes, the items
        of one add / pool / up2) run as one op and get one step"""
        st, k, prev = [], -1, None
        for r in self.recs:
            key = r["kind"], (None if r["kind"] == "s2d" else id(r.get("d")))
            if not (prev is not None and r["kind"] in ("s2d", "add", "maxpool", "up2") and key == prev):
                k += 1
            st.append(k)
            prev = key
        return st

    def alloc_live(self):
        """--live: constants resident; planes / scratch / stages placed first fit by their step intervals"""
        V = self.V
        self.sblob = bytearray()                             # --stream: conv weight tiles in DDR (after the constants)
        for r in self.recs:
            assert r["kind"] not in ("out", "head"), "--live: graph outputs as flatout (OUTP) only"
            if r["kind"] == "conv":
                if self.stream is not None:
                    self.sblob += b"\0" * ((-len(self.sblob)) % 2048)
                    r["wt_src"] = len(self.sblob)
                    self.sblob += r["wt"].tobytes()
                else:
                    r["wt_off"] = V.put(r["wt"], 2048)
                r["bk_off"] = V.put(r["bk"], 256)
                r["lut_off"] = V.put(r["lut"], 128) if "lut" in r else 0
        for pl in self.planes:
            pl.pat_off = V.put(np.tile(pl.pv.astype(np.uint8), 4), 128)
        self.tscr = V.alloc(4 * 32768, 2048)
        for r in self.recs:                                  # add coefficient vectors: constants too (before the pool)
            if r["kind"] == "add":
                for i in range(len(r["pa"])):
                    self.add_coef_off(r, i)
        base = al(len(V.buf), 2048)
        self.load_bytes = base                               # LOAD copies the constants only; the pool needs no image
        st = self.steps()
        last = st[-1]
        prod, used = {}, {}
        objs = []                                            # [size, lead, s, e, setter]

        def rd(pl, i):
            used[id(pl)] = max(used.get(id(pl), -1), st[i])

        def wr(pl, i):
            assert id(pl) not in prod, pl.name
            prod[id(pl)] = st[i]

        for i, r in enumerate(self.recs):
            k = r["kind"]
            if k == "in":
                wr(r["pl"], i)
                H_, W_ = r["H"], r["W"]
                r["qpitch"] = al(W_ + 2 + 128, 128)
                n = al(3 * H_ * W_ * 4, 2048) + 3 * (H_ + 2) * r["qpitch"]
                objs.append([n, 0, st[i], st[i], lambda o, r=r: r.update(stage=o, q=o + al(3 * r["H"] * r["W"] * 4, 2048))])
            elif k == "s2d":
                rd(r["src"], i)
                for ph in r["src"].ph.values():
                    wr(ph, i)
            elif k == "conv":
                for (src, shift, pl) in r["items"]:
                    rd(src, i)
                for lo, hi in r["outs"]:
                    wr(lo, i)
                    if hi is not None:
                        wr(hi, i)
                R = r["MT"]
                if self.ring is not None and r["MT"] * r["kt"] * 2048 > self.ring:
                    R = max(2, min(r["MT"], self.ring // (r["kt"] * 2048)))
                r["R"] = R
                objs.append([R * r["kt"] * 2048 + 2048, 0, st[i], st[i], lambda o, r=r: r.update(scr_off=o)])
            elif k == "add":
                for pl in r["pa"] + r["pb"]:
                    rd(pl, i)
                for pl in r["outs"]:
                    wr(pl, i)
            elif k in ("maxpool", "up2"):
                assert not self.needs_pads(r["d"]["out"]), f"--live: {k} output pads are read ({r['d']['out']})"
                for pl in r["pa"]:
                    rd(pl, i)
                for pl in r["outs"]:
                    wr(pl, i)
                if k == "maxpool":
                    objs.append([POOL_SCR, 0, st[i], st[i], lambda o, r=r: r.update(scr_off=o)])
            elif k == "outp":
                for pl, _ in r["cm"]:
                    rd(pl, i)
                    rd([p for p in self.planes if p.name == pl.name + "hi"][0], i)
                n = len(r["cm"]) * r["OH"] * r["OW"] * 4
                objs.append([n + 256, 0, st[i], last, lambda o, r=r: r.update(stage=o)])
        if self.stream is not None:                          # weight buffers: issue step .. conv step (module docstring)
            convs = [(i, r) for i, r in enumerate(self.recs) if r["kind"] == "conv"]
            wb = [r["wt"].nbytes for _, r in convs]
            i_in = [i for i, r in enumerate(self.recs) if r["kind"] == "in"][0]
            self.wpf0, nxt = [], 0
            for ci in range(-1, len(convs)):
                if ci >= 0:
                    convs[ci][1]["pf"] = []
                held = sum(wb[ci + 1:nxt])
                while nxt < len(convs) and (nxt == ci + 1 or held + wb[nxt] <= self.stream):
                    (self.wpf0 if ci < 0 else convs[ci][1]["pf"]).append(convs[nxt][1])
                    convs[nxt][1]["ticket"] = nxt
                    s_is = st[i_in] if ci < 0 else st[convs[ci][0]]
                    convs[nxt][1].update(issue_step=s_is, conv_step=st[convs[nxt][0]])
                    objs.append([wb[nxt], 0, s_is, st[convs[nxt][0]], lambda o, r=convs[nxt][1]: r.update(wt_off=o)])
                    held += wb[nxt]
                    nxt += 1
            self.stream_stats = dict(convs=len(convs), bytes=int(sum(wb)), first_window=len(self.wpf0),
                                     lookahead=[len(r["pf"]) for _, r in convs])
        for pl in self.planes:
            assert id(pl) in prod, f"plane {pl.name} has no producer"
            Wp = pl.Wp
            lead = (Wp + 1) * 32
            tail = (max(pl.npix() - (Wp + 1), pl.mt * 64) + 2 * Wp + 8) * 32
            s0 = prod[id(pl)]
            pl.iv = (s0, max(s0, used.get(id(pl), s0)), lead + tail)      # step interval (cut planning: live planes)
            objs.append([lead + tail, lead, s0, max(s0, used.get(id(pl), s0)), lambda o, pl=pl: setattr(pl, "p0", o)])
        objs.sort(key=lambda o: (o[2], -o[0]))
        placed = []
        for n, lead, s0, e0, setter in objs:
            conf = [(lo, hi) for lo, hi, s1, e1 in placed if s1 <= e0 and s0 <= e1]
            at = base
            while True:
                start = (al(at + lead, 2048) - lead) if lead else al(at, 2048)
                hit = [hi for lo, hi in conf if start < hi and start + n > lo]
                if not hit:
                    break
                at = max(hit)
            placed.append((start, start + n, s0, e0))
            setter(start)
        top = max(hi for _, hi, _, _ in placed)
        for pl in self.planes:
            pl.A0 = pl.p0 + (pl.Wp + 1) * 32
            assert pl.A0 % 2048 == 0
        V.buf += b"\0" * (al(top, 2048) - len(V.buf))
        V.alloc(65536, 2048)                                 # slack: over-reads past the last region stay inside VTCM
        self.pool = (base, top)
        self.scr_off = 0
        # pad re-init: planes whose pads a consumer reads, produced by conv / add (they write o-space + the pad fix):
        # [p0, A0) (top pad row, left pad of row 1) and the bottom pad row
        for r in self.recs:
            if r["kind"] not in ("conv", "add"):
                continue
            outs = [lo for lo, _ in r["outs"]] if r["kind"] == "conv" else r["outs"]
            if not self.needs_pads(r["d"]["out"]):
                continue
            f = []
            for pl in outs:
                f.append((pl.p0, pl.pat_off, pl.A0 - pl.p0))
                b0 = pl.A0 + pl.H * pl.Wp * 32
                b1 = pl.A0 + (pl.npix() - (pl.Wp + 1)) * 32
                f.append((b0, pl.pat_off, b1 - b0))
            r["fills"] = f
        print(f"live VTCM: constants {base / 1e6:.2f} MB, pool {(top - base) / 1e6:.2f} MB (sum of planes "
              f"{sum(o[0] for o in objs) / 1e6:.2f} MB), steps {last + 1}"
              + (f", streamed weights {len(self.sblob) / 1e6:.2f} MB" if self.stream is not None else ""))
        self.placed = placed
        self.step_of = st

    # ---------------- descriptors ----------------
    def emit(self):
        P, V = self.P, self.V
        S = self.recs[0]["S"]
        IH, IW = self.recs[0]["H"], self.recs[0]["W"]
        x_in = P.tensor(getattr(self.qm, "inp", "input"), nf32=3 * IH * IW)
        flat_t = {}
        outs_t = []
        ops = []
        pend = []

        def flush():
            if pend:
                name, sub = pend[0][0], pend[0][1]
                ws = [len(pend)]
                for _, _, w in pend:
                    ws += w
                ops.append(((name + (f" x{len(pend)}" if len(pend) > 1 else ""), sub, [], [], [], i32(*ws)), {}))
                pend.clear()

        def multi(name, sub, ws):
            if pend and (pend[0][1] != sub or (sub != SUB_S2D and pend[0][0] != name)):
                flush()
            pend.append((name, sub, ws))
        # layout folds (format 3): S2D of a conv output plane -> scatter in the producer's epilogue
        prod = {}
        for r in self.recs:
            if r["kind"] == "conv" and r["mode"] in (MODE_U8, MODE_LUT):
                for j, (lo, hi) in enumerate(r["outs"]):
                    prod[id(lo)] = (r, j)
        if "s2d" in self.fold:
            for r in self.recs:
                if r["kind"] == "s2d" and id(r["src"]) in prod:
                    cr, j = prod[id(r["src"])]
                    cr.setdefault("phs", {})[j] = r["src"]
                    r["folded"] = True
        self.fmt4 = self.stream is not None or self.ring is not None
        self.dump_t = []
        self.sbase = al(getattr(self, "load_bytes", len(V.buf)), 4096)     # streamed weights: LOAD data offset
        P_op = P.op
        def collect(*a, **k):
            flush()
            ops.append((a, k))
        P.op = collect                                       # collect: constants put into V while emitting go into the image
        self.cut_info = []
        for ri, r in enumerate(self.recs):
            k = r["kind"]
            if self.cuts and ri > 0 and self.step_of[ri - 1] in self.cuts and self.step_of[ri] != self.step_of[ri - 1]:
                self.emit_cut(P, self.step_of[ri - 1])
            if r.get("fills"):
                ws = [len(r["fills"])]
                for f in r["fills"]:
                    ws += list(f)
                P.op(f"fill {r['d']['out']}", SUB_FILL, [], [], [], i32(*ws))
            if k == "in":
                if self.stream is not None:                  # first window of the weight stream, before the input
                    P.op("wpf", SUB_WPF, [], [], [], i32(*self.pf_words(self.wpf0)))
                pl = r["pl"]
                if self.live or IH != IW:
                    desc = i32(IH, r["OH"], r["OW"], pl.Wp, pl.A0, r["stage"], r["q"], r["qpitch"], pl.mt, IW)
                else:
                    desc = i32(S, r["OH"], r["OW"], pl.Wp, pl.A0, self.in_stage, self.in_q, al(S + 2 + 128, 128), pl.mt)
                P.op("in", SUB_IN, [x_in], [], [], desc)
            elif k == "s2d":
                if r.get("folded"):
                    continue
                src = r["src"]
                ws = [src.p0, src.Wp, src.rows, src.H, src.W, src.pat_off]
                for a in (0, 1):
                    for b in (0, 1):
                        ph = src.ph[(a, b)]
                        ws += [ph.p0, ph.Wp, ph.rows + 1]
                multi(f"s2d {src.name}", SUB_S2D, ws)
            elif k == "conv":
                d = r["d"]
                hdr = [r["MT"], r["kt"], r["nct"], r["mode"], r["Wpo"], r["OH"], r["OW"], r["wt_off"], r["bk_off"],
                       r["lut_off"], r["nb"], 1 if "thr" in r else 0, r.get("scr_off", self.scr_off),
                       (0 if self.needs_pads(d["out"]) else 1) | (2 if r.get("phs") else 0) | (4 if r.get("adds") else 0)
                       | (8 if self.fmt4 else 0), self.hch if self.fmt4 else 0, ((2 if self.cm else 0) | ((4 | (self.dma_kd(r) << 8)) if self.cm and self.dpack else 0)) if self.fmt4 else 0]
                ws = list(hdr)
                for lo, hi in r["outs"]:
                    ws += [lo.A0, hi.A0 if hi is not None else 0, lo.pat_off, hi.pat_off if hi is not None else 0]
                for (src, shift, pl) in r["items"]:
                    thr = 0
                    if "thr" in r:
                        thr = self.thr_pattern(r, pl)
                    ws += [src.p0 + shift * 32, thr]
                if r.get("phs"):
                    for j in range(r["nct"]):
                        src = r["phs"].get(j)
                        ws += [src.ph[(a, b)].p0 for a in (0, 1) for b in (0, 1)] + [src.ph[(0, 0)].Wp] if src is not None else [0] * 5
                if r.get("adds"):
                    for j in range(r["nct"]):
                        if j not in r["adds"]:
                            ws += [0] * 7
                            continue
                        ar, i, conv_is_a = r["adds"][j]
                        co, S1, S2 = self.add_coef_off(ar, i)
                        po = ar["outs"][i]
                        sc = ar["pb"][i] if conv_is_a else ar["pa"][i]
                        ws += [sc.A0, po.A0, po.pat_off, co, S1, S2, 1 if conv_is_a else 0]
                if self.fmt4:                                # ext block: ring rows, own stream ticket, issues
                    ws += [r.get("R", r["MT"]), r.get("ticket", -1)] + self.pf_words(r.get("pf", []))
                P.op(f"conv {d['out']}", SUB_CONV, [], [], [], i32(*ws))
            elif k == "add":
                d = r["d"]
                S_ = d["S"]
                S2 = 7; S1 = S_ - S2
                assert S1 >= 0
                for i, (pa, pb, po) in enumerate(zip(r["pa"], r["pb"], r["outs"])):
                    Ma = np.zeros(32, np.int64); Mb = np.zeros(32, np.int64); Cc = np.zeros(32, np.int64)
                    for c, (pc, ln) in enumerate(r["ca"]):
                        if pc is pa:
                            Ma[ln], Mb[ln], Cc[ln] = d["Ma"][c], d["Mb"][c], d["C"][c]
                    assert np.abs(Ma).max() < 32768 and np.abs(Mb).max() < 32768
                    co = self.add_coef_off(r, i)[0]
                    ws = [pa.A0, pb.A0, po.A0, po.H, po.W, po.Wp, co, S1, S2, po.pat_off]
                    if not r.get("folded"):
                        multi(f"add {d['out']}", SUB_ADD, ws)
            elif k in ("maxpool", "up2"):
                d = r["d"]
                for i, (pa, po) in enumerate(zip(r["pa"], r["outs"])):
                    if k == "maxpool":
                        ws = [pa.p0, pa.H, pa.W, pa.Wp, po.A0, po.H, po.W, po.Wp, d["k"], d["s"], d["p"], r.get("scr_off", self.scr_off),
                              po.pat_off]
                        multi(f"pool {d['out']}", SUB_POOL, ws)
                    else:
                        ws = [pa.A0, pa.H, pa.W, pa.Wp, po.A0, po.Wp, po.pat_off, po.H, po.W]
                        multi(f"up2 {d['out']}", SUB_UP2, ws)
            elif k == "out":
                d = r["d"]
                cm = r["cm"]
                OH, OW = d["shape"][2:]
                C = len(cm)
                t = P.tensor(d["out"], nf32=C * OH * OW)
                outs_t.append(t)
                ws = [OH, OW, OH * OW, self.out_stages[r["oi"]]]
                items = []
                c = 0
                while c < C:
                    pl, ln = cm[c]
                    n = 1
                    while c + n < C and cm[c + n][0] is pl and cm[c + n][1] == ln + n:
                        n += 1
                    hi = [p for p in self.planes if p.name == pl.name + "hi"][0]
                    items.append([pl.A0, hi.A0, pl.Wp, c, ln, n, pl.s.astype(np.float32)])
                    c += n
                ws += [len(items)]
                base_w = len(ws) + 7 * len(items) + 1
                for k_, it in enumerate(items):
                    ws += it[:6] + [base_w + 32 * k_]
                ws += [1 if r["oi"] == r["nout"] - 1 else 0]
                for it in items:
                    ws += list(it[6].view(np.int32))
                P.op(f"out {d['out']}", SUB_OUT, [], [t], [], i32(*ws))
            elif k == "outp":
                # d: OH OW Wp stage nitems pitch col last {lo_A0 hi_A0 cbase lane0 n scale_word} x nitems, scales
                d = r["d"]
                if d["out"] not in flat_t:
                    flat_t[d["out"]] = P.tensor(d["out"], nf32=d["shape"][1] * d["shape"][2])
                    outs_t.append(flat_t[d["out"]])
                cm = r["cm"]
                items, c = [], 0
                while c < len(cm):
                    pl, ln = cm[c]
                    n = 1
                    while c + n < len(cm) and cm[c + n][0] is pl and cm[c + n][1] == ln + n:
                        n += 1
                    hi = [p for p in self.planes if p.name == pl.name + "hi"][0]
                    items.append([pl.A0, hi.A0, c, ln, n, pl.s.astype(np.float32)])
                    c += n
                lastp = r is [x for x in self.recs if x["kind"] == "outp"][-1]
                ws = [r["OH"], r["OW"], cm[0][0].Wp, r["stage"], len(items), d["shape"][2], r["col"], 1 if lastp else 0]
                base_w = len(ws) + 6 * len(items)
                for k_, it in enumerate(items):
                    ws += it[:5] + [base_w + 32 * k_]
                for it in items:
                    ws += list(it[5].view(np.int32))
                P.op(f"outp {d['out']} {r['src']}", SUB_OUTP, [], [flat_t[d["out"]]], [], i32(*ws))
            elif k == "head":
                gs = r["gs"]
                src = gs[0]["src"][1]
                cm = self.chans(src)
                d0 = [x for x in self.ir if x.get("out") == src][0]
                C, H, W = d0["shape"][1:]
                pls = []
                for p, _ in cm:
                    if p not in pls:
                        pls.append(p)
                ws = [len(pls), H, W, pls[0].Wp]
                for p in pls:
                    ws += [p.A0, self.zpat(p)]
                ws += [len(gs)]
                hdr_n = len(ws) + 5 * len(gs)
                woff = al(hdr_n * 4, 128)
                blob = bytearray()
                tens = []
                for g in gs:
                    Wq = g["Wq"].reshape(C, H, W)          # NCHW flatten order
                    arr = np.zeros((len(pls), H, W, 32), np.int8)
                    zsum = 0
                    for c, (p, ln) in enumerate(cm):
                        arr[pls.index(p), :, :, ln] = Wq[c]
                        zsum += int(Wq[c].sum()) * int(p.z[ln])
                    ws += [woff + len(blob), zsum, struct.unpack("<i", struct.pack("<f", float(g["alpha"][0])))[0],
                           struct.unpack("<i", struct.pack("<f", float(g["beta"][0])))[0], 1 if g.get("sigmoid") else 0]
                    blob += arr.tobytes()
                    blob += b"\0" * ((-len(blob)) % 128)
                    tens.append(P.tensor(g.get("out_final", g["out"]), nf32=1))
                data = i32(*ws)
                data += b"\0" * (woff - len(data)) + bytes(blob)
                P.op("head", SUB_HEAD, [], tens, [], data)
                outs_t += tens
            if self.dump and self.live:                      # --live: dump each plane right after its producer (VTCM is reused)
                made = ([p for lo, hi in r["outs"] for p in (lo, hi) if p is not None] if k == "conv" else
                        r["outs"] if k in ("add", "maxpool", "up2") else
                        list(r["src"].ph.values()) if k == "s2d" and not r.get("folded") else [])
                for pl in made:
                    t = P.tensor("dump:" + pl.name, nbytes=pl.npix() * 32)
                    P.op(f"dump {pl.name}", SUB_LOAD, [], [t], [0, -1, pl.p0, pl.npix() * 32], b"\0" * 64)
                    self.dump_t.append(t)
        flush()
        P.op = P_op
        assert len(V.buf) <= VTCM_BYTES - (64 << 10), f"VTCM image {len(V.buf)} B too large"
        plan_id = int(np.random.default_rng(len(V.buf)).integers(1, 2 ** 31 - 1))
        nload = getattr(self, "load_bytes", len(V.buf))
        if self.live:
            assert len(V.buf) == al(self.pool[1], 2048) + 65536, "--live: a constant was placed after the pool"
        ldata = bytes(V.buf[:nload])
        if self.stream is not None:
            assert nload <= self.sbase
            ldata += b"\0" * (self.sbase - nload) + bytes(self.sblob)
        gl = [i for i, (a, k) in enumerate(ops) if a[1] == SUB_LOAD and a[4] == ["LOADG"]]   # group LOADs (--cuts)
        P.op("load", SUB_LOAD, [], [], [0, plan_id & 0x7FFFFFFF, nload, self.tscr, gl[0] if gl else len(ops),
                                        CNN_FMT4 if self.fmt4 else CNN_FMT], ldata)   # ip[5] = descriptor format (mbhtp_cnn.c CNN_FMT)
        load_rec = P.ops[-1]
        self.group_first_op = [0]
        for i, (a, k) in enumerate(ops):
            if i in gl:                                      # same constants image / weight data as op 0 (shared offset)
                nxt = [g for g in gl if g > i]
                self.group_first_op.append(len(P.ops))
                P.op(a[0], SUB_LOAD, [], [], [0, plan_id & 0x7FFFFFFF, nload, self.tscr, (nxt[0] if nxt else len(ops)) - i - 1,
                                              CNN_FMT4, 2], b"")
                P.ops[-1][15] = load_rec[15]
                continue
            P.op(*a, **k)
        if self.dump and self.live:
            outs_t += self.dump_t
        elif self.dump:
            for pl in self.planes:
                t = P.tensor("dump:" + pl.name, nbytes=pl.npix() * 32)
                P.op(f"dump {pl.name}", SUB_LOAD, [], [t], [0, -1, pl.p0, pl.npix() * 32], b"\0" * 64)
                outs_t.append(t)
        self.outputs = outs_t
        self.x_in = x_in

    def emit_cut(self, P, kst):
        """group cut after step kst: SPILL of the planes live across it (async), then the next group's LOAD (constants;
        ip[6] = 2), RESTORE (planes + re-issue of the weights already requested for later convs; only if VTCM was taken)"""
        live = [pl for pl in self.planes if pl.iv[0] <= kst < pl.iv[1]]
        sp, off = [], 0
        for pl in live:
            n = pl.iv[2]
            sp.append((pl.p0, off, n))
            off += al(n, 2048)
        t = P.tensor(f"spill@{kst}", nbytes=max(off, 2048))
        ws = [len(sp)]
        for x in sp:
            ws += list(x)
        P.op(f"spill @{kst}", SUB_SPILL, [], [t], [], i32(*ws))
        P.op(f"load @{kst}", SUB_LOAD, [], [], ["LOADG"], b"")   # placeholder: filled in with the real LOAD fields at the end
        re = [c for c in self.recs if c["kind"] == "conv" and "ticket" in c and c["issue_step"] <= kst < c["conv_step"]]
        ws = [len(sp)]
        for x in sp:
            ws += list(x)
        ws += [len(re)]
        for c in re:
            ws += [c["wt_off"], self.sbase + c["wt_src"], c["wt"].nbytes, c["ticket"]]
        ws += [sum(1 for c in self.recs if c["kind"] == "conv" and "ticket" in c and c["issue_step"] <= kst)]   # requests so far
        P.op(f"restore @{kst}", SUB_RESTORE, [t], [], [], i32(*ws))
        self.cut_info.append(dict(after_step=kst, live_planes=len(sp), spill_bytes=off, reissue=len(re)))

    def dma_kd(self, r):
        """k-tiles of a row copied by UDMA (--dpack share of kt, rounded; 0 for thresholded / single-row convs)"""
        if "thr" in r or r["MT"] < 2:
            return 0
        return max(0, min(r["kt"], int(round(self.dpack * r["kt"]))))

    def pf_words(self, convs):
        """npf {VTCM dst, LOAD-data src offset, bytes} x npf (format 4 weight-stream issues, in ticket order)"""
        ws = [len(convs)]
        for c in convs:
            ws += [c["wt_off"], self.sbase + c["wt_src"], c["wt"].nbytes]
        return ws

    def add_coef_off(self, r, i):
        """VTCM offset of the coefficient vectors of add item i (+ S1, S2), allocated once"""
        key = (id(r), i)
        if not hasattr(self, "_coef"):
            self._coef = {}
        if key not in self._coef:
            d = r["d"]
            pa = r["pa"][i]
            Ma = np.zeros(32, np.int64); Mb = np.zeros(32, np.int64); Cc = np.zeros(32, np.int64)
            for c, (pc, ln) in enumerate(r["ca"]):
                if pc is pa:
                    Ma[ln], Mb[ln], Cc[ln] = d["Ma"][c], d["Mb"][c], d["C"][c]
            assert np.abs(Ma).max() < 32768 and np.abs(Mb).max() < 32768
            S2 = 7; S1 = d["S"] - S2
            assert S1 >= 0
            self._coef[key] = (self.V.put(self.add_coef_vectors(Ma, Mb, Cc), 128), S1, S2)
        return self._coef[key]

    def needs_pads(self, v):
        """True if some consumer reads the pads of v's planes (3x3 / stride-2 convs, through split / concat views)"""
        for d in self.cons.get(v, []):
            if d["op"] == "conv" and (d["k"] > 1 or d["stride"] > 1):
                return True
            if d["op"] in ("split", "concat") and self.needs_pads(d["out"]):
                return True
        return False

    def thr_pattern(self, r, pl):
        key = ("thr", id(r), id(pl))
        if not hasattr(self, "_thr"):
            self._thr = {}
        if key not in self._thr:
            T = np.zeros(32, np.uint8)
            cm = self.chans(r["d"]["src"])
            for c, (pc, ln) in enumerate(cm):
                if pc is pl:
                    T[ln] = r["thr"][c]
            self._thr[key] = self.V.put(np.tile(T, 4), 128)
        return self._thr[key]

    def zpat(self, p):
        return self.V.put(np.tile(p.z.astype(np.uint8), 4), 128)

    @staticmethod
    def add_coef_vectors(Ma, Mb, Cc):
        """HVX add (dsp cnn_add): bytes zero-extended into even / odd halfword vectors (vzxt: lane of halfword i in the
        even vector = byte 2i, odd = byte 2i + 1; byte j belongs to lane j % 32); products and C as words of the vmpy
        even / odd split: word i of the even-halfword product pair: v0 = halfword 2i, v1 = halfword 2i + 1."""
        hl = np.arange(64)
        MAe = Ma[(2 * hl) % 32]; MAo = Ma[(2 * hl + 1) % 32]
        MBe = Mb[(2 * hl) % 32]; MBo = Mb[(2 * hl + 1) % 32]
        wl = np.arange(32)
        # byte index of (even/odd byte vector e, halfword h): 2h + e; word i of v0 -> halfword 2i, v1 -> 2i + 1
        Cee = Cc[(2 * (2 * wl) + 0) % 32]; Ceo = Cc[(2 * (2 * wl + 1) + 0) % 32]
        Coe = Cc[(2 * (2 * wl) + 1) % 32]; Coo = Cc[(2 * (2 * wl + 1) + 1) % 32]
        return np.concatenate([MAe.astype(np.int16), MAo.astype(np.int16), MBe.astype(np.int16), MBo.astype(np.int16)]).tobytes() + \
            np.concatenate([Cee, Ceo, Coe, Coo]).astype(np.int32).tobytes()


def main():
    net, qmp, out = sys.argv[1], sys.argv[2], sys.argv[3]
    qm = pickle.load(open(qmp, "rb"))
    fold = None
    for a in sys.argv:
        if a.startswith("--fold="):
            fold = [x for x in a[7:].split(",") if x]
    if "--live" in sys.argv and fold is None:
        fold = []
    stream = ring = None
    for a in sys.argv:
        if a.startswith("--stream"):
            stream = int(a.split("=")[1]) * 1024 if "=" in a else 2048 * 1024
        if a.startswith("--ring="):
            ring = int(a.split("=")[1]) * 1024
    B = Builder(qm, net, dump="--dump" in sys.argv, fold=fold, live="--live" in sys.argv, stream=stream, ring=ring)
    for a in sys.argv:
        if a.startswith("--hch="):
            B.hch = int(a.split("=")[1])
        if a == "--cm":
            B.cm = True
        if a.startswith("--dpack="):
            B.dpack = float(a.split("=")[1])
        if a.startswith("--cuts="):
            B.cuts = {int(x) for x in a.split("=")[1].split(",") if x}
    B.build()
    meta = {"net": net, "qm": qmp, "vtcm_image": len(B.V.buf)}
    if stream is not None or ring is not None:
        meta.update(stream_kb=None if stream is None else stream // 1024, ring_kb=None if ring is None else ring // 1024,
                    stream_stats=getattr(B, "stream_stats", None), pool=list(getattr(B, "pool", ())),
                    rings={r["d"]["out"]: [r["R"], r["MT"], r["kt"]] for r in B.recs if r["kind"] == "conv" and r.get("R", r["MT"]) < r["MT"]},
                    hch=B.hch, cm=B.cm, cuts=sorted(B.cuts), group_first_op=getattr(B, "group_first_op", [0]),
                    cut_info=getattr(B, "cut_info", []))
    B.P.write(out, [B.x_in], B.outputs, meta)
    pickle.dump({pl.name: dict(p0=pl.p0, A0=pl.A0, Wp=pl.Wp, rows=pl.rows, H=pl.H, W=pl.W) for pl in B.planes},
                open(out + ".planes.pkl", "wb"))
    print(f"plan {out}: {len(B.P.ops)} ops, VTCM image {len(B.V.buf) / 1e6:.2f} MB, planes {len(B.planes)}, "
          f"pack scratch {B.scr_need / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
