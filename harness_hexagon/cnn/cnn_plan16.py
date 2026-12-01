#!/usr/bin/env python3
"""W8A16 DroNet plan (cnn_q16.QModel16) for the VTCM-resident cnn kinds: 16-bit activations as (lo, hi) byte planes.
Ops: LOAD, IN (stem im2col), CONV mode 2 (8-bit input, 16-bit output), POOL16, THR16 (BN+ReLU threshold), S2D,
CONV mode 3 (16-bit input: two HMX groups + HVX combine), ADD16, HEAD16.
  cnn_plan16.py QM16.pkl OUT_PREFIX [--dump]"""
import os, pickle, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_plan import Plan, Plane, VImg, pack_w, i32, al, VTCM_BYTES, SUB_LOAD, SUB_IN, SUB_CONV, SUB_S2D, CNN_FMT

SUB_ADD16, SUB_THR16, SUB_POOL16, SUB_HEAD16 = 42, 43, 44, 45


def bytes_pat(v16):
    v16 = np.asarray(v16, np.int64)
    return np.tile((v16 & 255).astype(np.uint8), 4), np.tile((v16 >> 8).astype(np.uint8), 4)


class B16:
    def __init__(self, qm, dump=False, fold=None):
        self.qm, self.ir, self.dump = qm, qm.ir, dump
        self.fold = set(() if fold is None else fold)       # opt-in (--fold=s2d): measured slower (DroNet spin 0.103 -> 0.119 ms)
        self.V, self.P = VImg(), Plan()
        self.planes, self.blk = [], {}            # value -> list of (lo, hi) plane pairs (32 channels each)
        self.recs, self.scr_need, self.gscr_need = [], 1 << 16, 1 << 12

    def pair(self, name, H, W, pv16, Wp=None, rows=None):
        lo, hi = Plane(name + ".lo", H, W, Wp, rows), Plane(name + ".hi", H, W, Wp, rows)
        lo.pv[:] = np.asarray(pv16) & 255
        hi.pv[:] = np.asarray(pv16) >> 8
        self.planes += [lo, hi]
        return (lo, hi)

    def phases(self, pr, OH, OW, extra=()):
        """phase planes of pair pr (and of the pairs in extra, in the same S2D op)"""
        lo, hi = pr
        if not hasattr(lo, "ph"):
            srcs = []
            for pl in [lo, hi] + [p_ for e in extra for p_ in e if not hasattr(p_, "ph")]:
                srcs.append(pl)
                pl.ph = {}
                for a in (0, 1):
                    for b in (0, 1):
                        ph = Plane(f"{pl.name}@{a}{b}", OH, OW, OW + 2, OH + 2)
                        ph.pv = pl.pv.copy()
                        self.planes.append(ph)
                        pl.ph[(a, b)] = ph
            self.recs.append(dict(kind="s2d", srcs=srcs))
        return lo.ph, hi.ph

    def build(self):
        qm, ir = self.qm, self.ir
        d0 = ir[0]
        OH, OW = d0["shape"][2:]
        self.stem = Plane("stem_i2c", OH, OW)
        self.stem.mt = -(-OH * (OW + 2) // 64)
        self.planes.append(self.stem)
        self.recs.append(dict(kind="in", OH=OH, OW=OW))
        thr_cache = {}
        for d in ir:
            op = d["op"]
            if op == "conv":
                self.conv(d, thr_cache)
            elif op == "maxpool":
                OH, OW = d["shape"][2:]
                outs = [self.pair(f"{d['out']}#{i}", OH, OW, qm.qp[d["out"]][1][32 * i:32 * i + 32])
                        for i in range(len(self.blk[d["src"]]))]
                self.blk[d["out"]] = outs
                self.recs.append(dict(kind="pool", d=d, src=self.blk[d["src"]], outs=outs))
            elif op == "add":
                C, OH, OW = d["shape"][1:]
                z = qm.qp[d["out"]][1]
                outs = [self.pair(f"{d['out']}#{i}", OH, OW, z[32 * i:32 * i + 32]) for i in range(C // 32)]
                self.blk[d["out"]] = outs
                self.recs.append(dict(kind="add", d=d, a=self.blk[d["a"]], b=self.blk[d["b"]], outs=outs))
            elif op == "gemm":
                if not any(r["kind"] == "head" for r in self.recs):
                    gs = [x for x in ir if x["op"] == "gemm"]
                    src = gs[0]["src"]
                    tb, T = self.thr(src, thr_cache)
                    self.recs.append(dict(kind="head", gs=gs, blocks=tb, src=src[1]))
        self.alloc()
        self.emit()

    def thr(self, src, cache):
        key = (src[0], src[1])
        if key not in cache:
            T, _ = self.qm.thr_of(src)
            v = src[1]
            pr = self.blk[v]
            outs = [self.pair(f"{v}^thr{len(cache)}#{i}", p[0].H, p[0].W, T[32 * i:32 * i + 32]) for i, p in enumerate(pr)]
            self.recs.append(dict(kind="thr", src=pr, outs=outs, T=T))
            cache[key] = (outs, T)
        return cache[key]

    def conv(self, d, thr_cache):
        Wq = d["Wq"]
        N, C, KH, KW = Wq.shape
        OH, OW = d["shape"][2:]
        Wpo = OW + 2
        MT = -(-OH * Wpo // 64)
        nct = N // 32
        if d["stem"]:
            items = [(self.stem, self.stem.Wp + 1)]
            Wk = np.zeros((N, 32), np.int64)
            Wk[:, :27] = Wq.transpose(0, 2, 3, 1).reshape(N, 27)
            Ws = [Wk]
            mode = 2
        else:
            src = d["src"]
            pairs = self.thr(src, thr_cache)[0] if isinstance(src, tuple) else self.blk[src]
            lo_items, hi_items, Ws = [], [], []
            for kh in range(KH):
                for kw in range(KW):
                    for bi, (lo, hi) in enumerate(pairs):
                        if d["stride"] == 1:
                            assert lo.Wp == Wpo
                            shift = lo.Wp + 1 if KH == 1 else kh * lo.Wp + kw
                            sl, sh_ = lo, hi
                        else:
                            raw = self.blk[src[1]][bi] if isinstance(src, tuple) else ()
                            pl_, ph_ = self.phases((lo, hi), OH, OW, extra=(raw,) if raw else ())
                            key = (1, 1) if KH == 1 else (kh & 1, kw & 1)
                            sl, sh_ = pl_[key], ph_[key]
                            shift = 0 if KH == 1 else (kh >> 1) * sl.Wp + (kw >> 1)
                        lo_items.append((sl, shift))
                        hi_items.append((sh_, shift))
                        Wk = np.zeros((N, 32), np.int64)
                        Wk[:, :] = Wq[:, 32 * bi:32 * bi + 32, kh, kw]
                        Ws.append(Wk)
            items = lo_items + hi_items
            mode = 3
        wt = pack_w(np.concatenate(Ws, 1))
        z = self.qm.qp[d["out"]][1]
        outs = [self.pair(f"{d['out']}#{j}", OH, OW, z[32 * j:32 * j + 32]) for j in range(nct)]
        for lo, hi in outs:
            lo.mt = hi.mt = MT
        self.blk[d["out"]] = outs
        sh = d["sh"]
        if mode == 2:
            bk = np.zeros((nct, 2, 64), np.int32)
            for t in range(nct):
                E = 24 - sh[32 * t:32 * t + 32]
                ib = d["ibL"][32 * t:32 * t + 32]
                bk[t, 0, :32], bk[t, 0, 32:] = E << 10, ib
                bk[t, 1, :32], bk[t, 1, 32:] = (E - 8) << 10, ib
        else:
            bk = np.zeros((nct, 4, 64), np.int32)
            for t in range(nct):
                s_ = sh[32 * t:32 * t + 32]
                EL, EH = 24 - s_, 32 - s_
                bL, bH = d["ibL"][32 * t:32 * t + 32], d["ibH"][32 * t:32 * t + 32]
                bk[t, 0, :32], bk[t, 0, 32:] = EL << 10, bL
                bk[t, 1, :32], bk[t, 1, 32:] = (EL - 8) << 10, bL
                bk[t, 2, :32], bk[t, 2, 32:] = EH << 10, bH
                bk[t, 3, :32], bk[t, 3, 32:] = (EH - 8) << 10, bH
        kt = len(items)
        self.scr_need = max(self.scr_need, MT * kt * 2048)
        if mode == 3:
            self.gscr_need = max(self.gscr_need, MT * nct * 4 * 2048)
        self.recs.append(dict(kind="conv", d=d, items=items, wt=wt, bk=bk, nct=nct, kt=kt, MT=MT, Wpo=Wpo, OH=OH, OW=OW,
                              mode=mode, outs=outs, nb=bk.shape[1], relu=1 if d["relu"] and mode == 3 else 0))

    def alloc(self):
        V = self.V
        for r in self.recs:
            if r["kind"] == "conv":
                r["wt_off"] = V.put(r["wt"], 2048)
                r["bk_off"] = V.put(r["bk"], 256)
        for pl in self.planes:
            pl.pat_off = V.put(np.tile(pl.pv.astype(np.uint8), 4), 128)
        for pl in self.planes:                      # A0 2048-aligned, pad value everywhere
            Wp = pl.Wp
            lead = (Wp + 1) * 32
            tail = (max(pl.npix() - (Wp + 1), pl.mt * 64) + 2 * Wp + 8) * 32
            A0 = al(len(V.buf) + lead, 2048)
            V.buf += b"\0" * (A0 - lead - len(V.buf))
            n = lead + tail
            V.buf += np.tile(pl.pv.astype(np.uint8), (n + 31) // 32)[:n].tobytes()
            pl.p0, pl.A0 = A0 - lead, A0
        self.scr_off = V.alloc(max(self.scr_need, 4 * 131072), 2048)
        self.gscr_off = V.alloc(self.gscr_need, 2048)
        S = 112
        self.S = S
        self.in_stage = V.alloc(3 * S * S * 4, 2048)
        self.in_q = V.alloc(3 * (S + 2) * al(S + 2 + 128, 128), 2048)
        self.tscr = V.alloc(4 * 32768, 2048)
        V.alloc(65536, 2048)

    def fold_s2d(self):
        """format 3: an S2D whose sources are add16 / pool16 output pairs (raw) or their THR16 outputs is computed in the
        producer's epilogue (thresholded values made there); a THR16 whose planes nobody else reads is dropped"""
        prod, thr_of = {}, {}
        for r in self.recs:
            if r["kind"] in ("add", "pool"):
                for i, pr in enumerate(r["outs"]):
                    prod[id(pr[0])] = (r, i)
            if r["kind"] == "thr":
                for i, pr in enumerate(r["outs"]):
                    thr_of[id(pr[0])] = (r, i)
        direct = set()                              # planes read at full resolution by convs / head
        for r in self.recs:
            if r["kind"] == "conv":
                direct |= {id(sl) for sl, _ in r["items"]}
            if r["kind"] == "head":
                direct |= {id(lo) for lo, _ in r["blocks"]} | {id(hi) for _, hi in r["blocks"]}
        for r in self.recs:
            if r["kind"] != "s2d":
                continue
            plan = []
            for k in range(0, len(r["srcs"]), 2):
                lo, hi = r["srcs"][k], r["srcs"][k + 1]
                if id(lo) in thr_of:
                    tr, i = thr_of[id(lo)]
                    raw = tr["src"][i]
                    if id(raw[0]) not in prod:
                        break
                    plan.append((prod[id(raw[0])], "thr", (lo, hi), tr, i))
                elif id(lo) in prod:
                    plan.append((prod[id(lo)], "raw", (lo, hi), None, 0))
                else:
                    break
            else:
                for (pr_, i), kind, pair, tr, ti in plan:
                    f = pr_.setdefault("fold", {}).setdefault(i, {})
                    f[kind] = pair
                    if tr is not None:
                        f["T"] = tr["T"][32 * ti:32 * ti + 32]
                        tr.setdefault("folded_planes", set()).add(id(pair[0]))
                r["folded"] = True
        for r in self.recs:                         # head16 applies the threshold itself (reads the raw pairs)
            if r["kind"] == "head" and id(r["blocks"][0][0]) in thr_of:
                tr = thr_of[id(r["blocks"][0][0])][0]
                if all(thr_of.get(id(lo), (None,))[0] is tr for lo, _ in r["blocks"]):
                    r["raw"], r["T"] = tr["src"], tr["T"]
                    direct -= {id(lo) for lo, _ in r["blocks"]}
                    tr.setdefault("folded_planes", set()).update(id(lo) for lo, _ in tr["outs"])
        for r in self.recs:
            if r["kind"] == "thr" and all(id(lo) in r.get("folded_planes", ()) and id(lo) not in direct for lo, _ in r["outs"]):
                r["folded"] = True

    def fold_words(self, r, n):
        """trailing fold section of an add16 / pool16 descriptor: flag, then per item pWp tvec raw lo/hi x4 thr lo/hi x4"""
        fo = r.get("fold")
        if not fo:
            return [0]
        ws = [1]
        for i in range(n):
            f = fo.get(i, {})
            src = f.get("raw") or f.get("thr")
            if src is None:
                ws += [0] * 18
                continue
            ws += [src[0].ph[(0, 0)].Wp, self.V.put(np.tile(f["T"].astype(np.uint16), 2), 128) if "T" in f else 0]
            for kind in ("raw", "thr"):
                for q in (0, 1):
                    pr = f.get(kind)
                    ws += [pr[q].ph[(a, b)].p0 for a in (0, 1) for b in (0, 1)] if pr is not None else [0] * 4
        return ws

    def emit(self):
        if "s2d" in self.fold:
            self.fold_s2d()
        P, V, S = self.P, self.V, self.S
        x_in = P.tensor("input", nf32=3 * S * S)
        ops, outs_t = [], []
        for r in self.recs:
            k = r["kind"]
            if k == "in":
                pl = self.stem
                ops.append(("in", SUB_IN, [x_in], [], i32(S, r["OH"], r["OW"], pl.Wp, pl.A0, self.in_stage, self.in_q,
                                                           al(S + 2 + 128, 128), pl.mt)))
            elif k == "s2d":
                if r.get("folded"):
                    continue
                ws = [len(r["srcs"])]
                for src in r["srcs"]:
                    ws += [src.p0, src.Wp, src.rows, src.H, src.W, src.pat_off]
                    for a in (0, 1):
                        for b in (0, 1):
                            ph = src.ph[(a, b)]
                            ws += [ph.p0, ph.Wp, ph.rows + 1]
                ops.append((f"s2d {r['srcs'][0].name}", SUB_S2D, [], [], i32(*ws)))
            elif k == "conv":
                d = r["d"]
                ws = [r["MT"], r["kt"], r["nct"], r["mode"], r["Wpo"], r["OH"], r["OW"], r["wt_off"], r["bk_off"], 0,
                      r["nb"], 0, self.scr_off, 1 if r["mode"] == 2 else 0, self.gscr_off, r["relu"]]
                for lo, hi in r["outs"]:
                    ws += [lo.A0, hi.A0, lo.pat_off, hi.pat_off]
                for (src, shift) in r["items"]:
                    ws += [src.p0 + shift * 32, 0]
                ops.append((f"conv {d['out']}", SUB_CONV, [], [], i32(*ws)))
            elif k == "pool":
                d = r["d"]
                ws = [len(r["src"])]
                for (sl, sh_), (ol, oh) in zip(r["src"], r["outs"]):
                    ws += [sl.p0, sh_.p0, sl.H, sl.W, sl.Wp, ol.A0, oh.A0, ol.H, ol.W, ol.Wp, d["k"], d["s"], d["p"], self.scr_off]
                ws += self.fold_words(r, len(r["outs"]))
                ops.append((f"pool16 {d['out']}", SUB_POOL16, [], [], i32(*ws)))
            elif k == "thr":
                if r.get("folded"):
                    continue
                ws = [len(r["src"])]
                for i, ((sl, sh_), (ol, oh)) in enumerate(zip(r["src"], r["outs"])):
                    T = r["T"][32 * i:32 * i + 32]
                    tv = V.put(np.tile(T.astype(np.uint16), 2), 128)
                    ws += [sl.A0, sh_.A0, ol.A0, oh.A0, sl.H, sl.W, sl.Wp, tv, ol.pat_off, oh.pat_off]
                ops.append((f"thr16 {r['src'][0][0].name}", SUB_THR16, [], [], i32(*ws)))
            elif k == "add":
                d = r["d"]
                ws = [len(r["outs"])]
                for i, ((al_, ah), (bl, bh), (ol, oh)) in enumerate(zip(r["a"], r["b"], r["outs"])):
                    Ma, Mb, C = (d[x][32 * i:32 * i + 32] for x in ("Ma", "Mb", "C"))
                    h = np.arange(64)
                    w_ = np.arange(32)
                    coef = np.concatenate([Ma[h % 32].astype(np.uint16), Mb[h % 32].astype(np.uint16)]).tobytes() + \
                        np.concatenate([C[(2 * w_) % 32], C[(2 * w_ + 1) % 32]]).astype(np.int32).tobytes()
                    co = V.put(np.frombuffer(coef, np.uint8), 128)
                    ws += [al_.A0, ah.A0, bl.A0, bh.A0, ol.A0, oh.A0, ol.H, ol.W, ol.Wp, co, d["S"], ol.pat_off, oh.pat_off]
                ws += self.fold_words(r, len(r["outs"]))
                ops.append((f"add16 {d['out']}", SUB_ADD16, [], [], i32(*ws)))
            elif k == "head":
                gs, pr = r["gs"], r["blocks"]
                d0 = [x for x in self.ir if x.get("out") == r["src"]][0]
                C, H, W = d0["shape"][1:]
                ws = [len(pr), H, W, pr[0][0].Wp]
                for i, (lo, hi) in enumerate(r.get("raw", pr)):      # format 3: {lo hi tvec} per block (tvec 0: none)
                    ws += [lo.A0, hi.A0, V.put(np.tile(r["T"][32 * i:32 * i + 32].astype(np.uint16), 2), 128) if "raw" in r else 0]
                ws += [len(gs)]
                woff = al((len(ws) + 6 * len(gs)) * 4, 128)
                blob, tens = bytearray(), []
                for g in gs:
                    Wq = g["Wq"].reshape(C, H, W)
                    arr = np.zeros((len(pr), H, W, 32), np.int8)
                    zs = 0
                    for c in range(C):
                        arr[c // 32, :, :, c % 32] = Wq[c]
                        zs += int(Wq[c].sum()) * int(g["zh"][c])
                    zu = zs & ((1 << 64) - 1)
                    ws += [woff + len(blob), zu & 0xFFFFFFFF, zu >> 32,
                           struct.unpack("<I", struct.pack("<f", float(g["alpha"][0])))[0],
                           struct.unpack("<I", struct.pack("<f", float(g["beta"][0])))[0], 1 if g.get("sigmoid") else 0]
                    blob += arr.tobytes()
                    tens.append(P.tensor(g.get("out_final", g["out"]), nf32=1))
                data = i32(*ws)
                data += b"\0" * (woff - len(data)) + bytes(blob)
                ops.append(("head16", SUB_HEAD16, [], tens, data))
                outs_t += tens
        assert len(V.buf) <= VTCM_BYTES - (64 << 10)
        P.op("load", SUB_LOAD, [], [], [0, 4242 + len(V.buf) % 100000, len(V.buf), self.tscr, len(ops), CNN_FMT], bytes(V.buf))   # ip[5] = descriptor format (mbhtp_cnn.c CNN_FMT)
        for name, sub, ins, outs, data in ops:
            P.op(name, sub, ins, outs, [], data)
        if self.dump:
            for pl in self.planes:
                t = P.tensor("dump:" + pl.name, nbytes=pl.npix() * 32)
                P.op(f"dump {pl.name}", SUB_LOAD, [], [t], [0, -1, pl.p0, pl.npix() * 32], b"\0" * 64)
                outs_t.append(t)
        self.outputs, self.x_in = outs_t, x_in


def main():
    qm = pickle.load(open(sys.argv[1], "rb"))
    fold = None
    for a in sys.argv:
        if a.startswith("--fold="):
            fold = [x for x in a[7:].split(",") if x]
    B = B16(qm, dump="--dump" in sys.argv, fold=fold)
    B.build()
    B.P.write(sys.argv[2], [B.x_in], B.outputs, {"net": "dronet16", "qm": sys.argv[1], "vtcm_image": len(B.V.buf)})
    print(f"plan {sys.argv[2]}: {len(B.P.ops)} ops, VTCM image {len(B.V.buf) / 1e6:.2f} MB, planes {len(B.planes)}")


if __name__ == "__main__":
    main()
