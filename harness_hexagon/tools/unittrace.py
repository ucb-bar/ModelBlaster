"""unittrace.py: HTP_UNITTRACE dumps of our htp runtime (ModelBlaster vq-unittrace; dsp/mbhtp_ut.h, src/htp_rt.c) ->
unit states per DSP hardware thread, and QNN-optrace-style Chrome traces that Kris's hmx_hvx.py / plot_hmx_hvx.py read
unchanged (XPU-RT main 40e3e737 sims/forest_dog/walker/optrace).

  python3 unittrace.py optrace PREFIX TAG OUTDIR NAME [--upper] [--range K]
      one range of graph TAG (default: the last one = the last inference / denoiser step) ->
      OUTDIR/trace_NAME.json (traceEvents: pid 0, tid 256 = HMX, 512..515 = HVX threads 0..3, ts / dur in DSP
      cycles from the first event) + OUTDIR/trace_NAME_runtrace.json (one "Graph Execute": the range's qtimer ticks and
      pcycles, so her clock formula gives the DSP clock). --upper: tid 256 = the executor's whole non-HVX busy time
      (HMX spans + UDMA / prefetch waits + scalar / setup code: the data movement feeding HMX), the analogue of QNN's
      HMX-thread row (an upper bound, as hers); HVX rows = each thread's whole task time (its spin and UDMA waits included,
      as a QNN HVX op's duration includes its internal waits).
  python3 unittrace.py summary PREFIX               per graph: ranges, events, state totals of the last range

Unit states (innermost open event of a thread wins): executor (thread 0) HMX | HVX (task code) | DMA (UDMA / prefetch
wait) | WAIT (spinning on another thread) | OTHER (inside an op or range, none of these: scalar setup, descriptor
issue, cache maintenance, VTCM owner reloads); workers (threads 1..3) HVX | DMA | WAIT | idle. Extra rows in the
trace (ignored by hmx_hvx.py, which keeps tids 256 / 512..515): tid 1 executor OTHER, tid 2 DMA waits (any thread),
tids 640..643 WAIT per thread.
"""
import json, os, struct, sys
import numpy as np

HDR = struct.Struct("<8I4I4I4I4QQ4Q")
RNG = np.dtype([("qt0", "<u8"), ("pc0", "<u8"), ("qt1", "<u8"), ("pc1", "<u8"), ("slot", "<u4"), ("i0", "<u4"), ("i1", "<u4"), ("seq", "<u4")])
EV = np.dtype([("t0", "<u8"), ("dur", "<u4"), ("op", "<u2"), ("type", "u1"), ("slot", "u1")])
T_OP, T_TASK, T_HMX, T_WAIT, T_DMAW = 1, 2, 3, 4, 5
STATE = {T_OP: "OTHER", T_TASK: "HVX", T_HMX: "HMX", T_WAIT: "WAIT", T_DMAW: "DMA", 0: "OTHER"}
QT_HZ = 19.2e6


def load(prefix):
    meta = json.load(open(prefix + ".json"))
    raw = open(prefix + ".bin", "rb").read()
    h = HDR.unpack_from(raw, 0)
    magic, ver, nthr, ev_size, rng_size, cap_rng, n_rng, drop_rng = h[:8]
    n_ev = h[12:16]
    drop_ev = h[16:20]
    assert magic == 0x54554248 and ev_size == 16 and rng_size == 48, (hex(magic), ev_size, rng_size)
    off = 4096
    rng = np.frombuffer(raw, RNG, n_rng, off)
    off += n_rng * 48
    ev = []
    for w in range(4):
        ev.append(np.frombuffer(raw, EV, n_ev[w], off))
        off += n_ev[w] * 16
    return {"meta": meta, "rng": rng, "ev": ev, "drop_ev": drop_ev, "drop_rng": drop_rng, "qt_pc": (h[-4], h[-3], h[-2], h[-1])}


def flatten(evs, base=None):
    """evs: iterable of (t0, t1, type) of one thread (properly nested); base: (t0, t1, type) under everything.
    -> [(s, e, type)] of the innermost open event, adjacent equal states merged."""
    ev = sorted([e for e in evs if e[1] > e[0]], key=lambda x: (x[0], -x[1]))
    if base:
        ev = [base] + ev
    out, stack, t = [], [], None
    def emit(s, e, ty):
        if e <= s:
            return
        if out and out[-1][2] == ty and out[-1][1] >= s:
            out[-1] = (out[-1][0], max(out[-1][1], e), ty)
        else:
            out.append((s, e, ty))
    for s, e, ty in ev:
        while stack and stack[-1][0] <= s:
            end, typ = stack.pop()
            emit(t, end, typ)
            t = max(t, end)
        if stack:
            emit(t, s, stack[-1][1])
            e = min(e, stack[-1][0])
        t = s
        stack.append((e, ty))
    while stack:
        end, typ = stack.pop()
        emit(t, end, typ)
        t = max(t, end)
    return out


def graph(D, tag):
    for g in D["meta"]["graphs"]:
        if g["tag"] == tag:
            return g
    raise SystemExit(f"no graph {tag} in the dump: {[g['tag'] for g in D['meta']['graphs']]}")


def window_states(D, a, b, slot=None):
    """unit states of the 4 threads in DSP cycles [a, b] (events of graph slot `slot` only, if given).
    -> {w: [(s, e, state)]}; executor segments outside any event inside [a, b] are not reported (range gaps)."""
    S = {}
    for w in range(4):
        E = D["ev"][w]
        t0 = E["t0"].astype(np.int64)
        t1 = t0 + E["dur"].astype(np.int64)
        m = (t1 > a) & (t0 < b)
        if slot is not None:
            m &= E["slot"] == slot
        idx = np.nonzero(m)[0]
        evs = [(max(int(t0[i]), a), min(int(t1[i]), b), int(E["type"][i])) for i in idx]
        S[w] = [(s, e, STATE[ty]) for s, e, ty in flatten(evs)]
    return S


def ops_of(D, w, a, b, slot):
    """op index active at each executor segment (from OP events)"""
    E = D["ev"][0]
    m = (E["type"] == T_OP) & (E["slot"] == slot)
    t0 = E["t0"][m].astype(np.int64)
    return t0, t0 + E["dur"][m].astype(np.int64), E["op"][m]


def opt_trace(D, tag, outdir, name, upper=False, k=-1):
    g = graph(D, tag)
    R = D["rng"][D["rng"]["slot"] == g["slot"]]
    if not len(R):
        raise SystemExit(f"{tag}: no ranges")
    r = R[k]
    a, b = int(r["pc0"]), int(r["pc1"])
    S = window_states(D, a, b, g["slot"])
    ot0, ot1, oop = ops_of(D, 0, a, b, g["slot"])
    def opname(s):
        i = np.searchsorted(ot0, s, side="right") - 1
        if i >= 0 and ot1[i] > s:
            o = int(oop[i])
            k3, impl, npu, mk = g["ops"][o]
            return o, f"op{o} {k3}" + (f" ({impl})" if impl else "")
        return -1, "range (no op)"
    rows = []
    for w in range(4):
        for s, e, st in S[w]:
            if w == 0:
                if upper and st in ("HMX", "DMA", "OTHER"):
                    tid = 256
                elif upper and st == "WAIT":
                    tid = 512
                else:
                    tid = {"HMX": 256, "HVX": 512, "OTHER": 1, "DMA": 2, "WAIT": 640}[st]
            elif upper:     # a worker's time inside its task (its spin / UDMA waits included), like a QNN HVX op
                tid = 512 + w
            else:
                tid = {"HVX": 512 + w, "DMA": 2, "WAIT": 640 + w}.get(st)
                if tid is None:
                    continue
            rows.append((s, e, tid, st, w))
    if upper:   # merge adjacent pieces of a row (executor HMX + DMA + OTHER; HVX task + waits)
        mg = []
        for s, e, tid, st, w in sorted(rows, key=lambda x: (x[2], x[0])):
            if mg and mg[-1][2] == tid and s <= mg[-1][1]:
                mg[-1] = (mg[-1][0], max(e, mg[-1][1]), tid, "HMX+DMA+OTHER" if tid == 256 else "HVX+WAIT+DMA", w)
            else:
                mg.append((s, e, tid, st, w))
        rows = mg
    t0 = min(x[0] for x in rows if x[2] in (256, 512, 513, 514, 515))
    tev = []
    for s, e, tid, st, w in sorted(rows):
        o, nm = opname(s)
        tev.append({"name": nm, "ph": "X", "tid": tid, "pid": 0, "ts": s - t0, "dur": e - s,
                    "args": {"state": st, "thread": w, "op": o, "Start Cycle": s, "Duration (cycles)": e - s}})
    names = {256: "Type: HMX" + (" (executor: HMX + DMA wait + scalar)" if upper else " (executor HMX issue span)"),
             512: "Type: HVX t0 (executor)", 513: "Type: HVX t1", 514: "Type: HVX t2", 515: "Type: HVX t3",
             1: "executor other (scalar / setup)", 2: "DMA wait", 640: "wait t0", 641: "wait t1", 642: "wait t2", 643: "wait t3"}
    for tid, n in names.items():
        tev.append({"cat": "__metadata", "pid": 0, "tid": tid, "ph": "M", "name": "thread_name", "args": {"name": n}})
    hdr = {"source": "ModelBlaster htp HTP_UNITTRACE (vq-unittrace)", "graph": tag, "range_seq": int(r["seq"]),
           "ops": [int(r["i0"]), int(r["i1"])], "upper": upper, "core_clk_hz": D["meta"].get("core_clk_hz")}
    os.makedirs(outdir, exist_ok=True)
    json.dump({"header": hdr, "traceEvents": tev}, open(os.path.join(outdir, f"trace_{name}.json"), "w"))
    us = (int(r["qt1"]) - int(r["qt0"])) / QT_HZ * 1e6
    ge = {"name": "Graph Execute", "ph": "X", "tid": 0, "pid": 0, "ts": 0, "dur": int(r["qt1"] - r["qt0"]),
          "args": {"graph_name": tag, "stat_start_ticks": int(r["qt0"]), "stat_end_ticks": int(r["qt1"]),
                   "stat_start_cycles": a, "stat_end_cycles": b,
                   "summary_htp_frequency_ghz": (b - a) / (us * 1e-6) / 1e9, "summary_time_us": us}}
    json.dump({"header": hdr, "traceEvents": [ge]}, open(os.path.join(outdir, f"trace_{name}_runtrace.json"), "w"))
    return S, r


def summary(D):
    print("drops", D["drop_ev"], D["drop_rng"], "ranges", len(D["rng"]), "events", [len(e) for e in D["ev"]])
    for g in D["meta"]["graphs"]:
        R = D["rng"][D["rng"]["slot"] == g["slot"]]
        if not len(R):
            continue
        r = R[-1]
        a, b = int(r["pc0"]), int(r["pc1"])
        S = window_states(D, a, b, g["slot"])
        tot = {}
        for w in S:
            for s, e, st in S[w]:
                tot[(w, st)] = tot.get((w, st), 0) + e - s
        ghz = (b - a) / ((int(r["qt1"]) - int(r["qt0"])) / QT_HZ) / 1e9
        print(f"{g['tag']}: ranges {len(R)} last [{r['i0']},{r['i1']}) {(b - a) / ghz / 1e6:.3f} ms @ {ghz:.3f} GHz;",
              " ".join(f"t{w}.{st}={v / ghz / 1e6:.3f}" for (w, st), v in sorted(tot.items())))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "optrace":
        D = load(sys.argv[2])
        k = int(sys.argv[sys.argv.index("--range") + 1]) if "--range" in sys.argv else -1
        opt_trace(D, sys.argv[3], sys.argv[4], sys.argv[5], upper="--upper" in sys.argv, k=k)
    elif cmd == "summary":
        summary(load(sys.argv[2]))
