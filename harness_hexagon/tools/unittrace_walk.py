"""unittrace_walk.py: HMX / HVX occupancy of the NPU inside XPU-RT walker runs (HTP_UNITTRACE dumps of our htp kind).

  python3 unittrace_walk.py OUTDIR ARM:TABLE:RUNPREFIX [ARM:TABLE:RUNPREFIX ...] [--frames 100,3] [--zoom 100]

RUNPREFIX = the walker's --out / --dump prefix (RUNPREFIX.0.csv: per job start_ns / end_ns, CLOCK_MONOTONIC; t0_ns =
release of frame 0) with RUNPREFIX.ut.{bin,json} (the htp runtime's dump). DSP time -> walker time: each event's
pcycle stamp is mapped through its range record (qtimer + pcycle at range start / end; the qtimer is the ARM generic
counter, cntvct), then by the host clock pair in the JSON (cntvct <-> CLOCK_MONOTONIC at dump time).

Writes OUTDIR/walk_frames.json (per arm and frame: NPU range-busy ms, HMX ms, HVX ms (any thread), HVX thread-ms,
both, per network) + walk_summary.json (medians over frames >= warm) + gantt_unit_frames<a>-<b>.png (Kris's plot.py
style: the walker lanes measured, then the NPU split into an HMX row and four HVX thread rows, coloured by network) and
gantt_unit_frame<z>.png (one-frame zoom).
"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness_k3ir"))
import unittrace as ut          # noqa: E402
import mm_tools as mt           # noqa: E402

NODE_OF = {"clip@H": "clipseg", "da2@H": "da2", "vipl@H": "viplanner", "yolo@H": "yolo", "loco@H": "loco"}
NETS = ["yolo", "clipseg", "da2", "viplanner", "loco"]
LABEL = {"loco": "Diffusion policy (5 steps)", "yolo": "YOLOv8n", "clipseg": "CLIPSeg", "da2": "Depth Anything V2", "viplanner": "ViPlanner"}
SHORT = {"loco": "DP", "yolo": "YOLO", "clipseg": "CLIPSeg", "da2": "DA-V2", "viplanner": "ViPl"}
COLOR = {"loco": "#6a4ce2", "clipseg": "#257de0", "da2": "#f47230", "viplanner": "#00b894", "yolo": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TITLE = {"base5": "Baseline: our NPU kernels, whole networks, one NPU lane each, released with the frame",
         "proto5": "XPU-RT: our NPU kernels cut into op groups on one serial NPU, policy between groups"}


def union(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def inter_len(a, b):
    i = j = 0
    t = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            t += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return t


def load_run(table, prefix):
    T = mt.read_table(table)
    nodes = [n for n, _, P, D in T["nodes"]]
    lane_of = {nodes[e["node"]]: e["cpus"][0] for e in T["ents"]}
    R = list(csv.DictReader(open(prefix + ".0.csv")))
    t0 = int(R[0]["t0_ns"])
    jobs = [{"epoch": int(r["epoch"]), "node": r["node"], "s": (int(r["start_ns"]) - t0) / 1e6, "e": (int(r["end_ns"]) - t0) / 1e6}
            for r in R]
    D = ut.load(prefix + ".ut")
    m = D["meta"]
    tag_of_slot = {g["slot"]: g["tag"] for g in m["graphs"]}
    rng = D["rng"]
    # qtimer -> ms from the release of frame 0
    q2ms = lambda q: (m["host_mono_ns"] + (q.astype(np.float64) - m["host_cntvct"]) * (1e9 / ut.QT_HZ) - t0) / 1e6
    order = np.argsort(rng["pc0"])
    rng = rng[order]
    pc0 = rng["pc0"].astype(np.int64); pc1 = rng["pc1"].astype(np.int64)
    ms0 = q2ms(rng["qt0"]); ms1 = q2ms(rng["qt1"])
    rate = (ms1 - ms0) / np.maximum(pc1 - pc0, 1)          # ms per cycle inside each range
    def c2ms(c):
        c = np.asarray(c, dtype=np.int64)
        k = np.clip(np.searchsorted(pc0, c, side="right") - 1, 0, len(pc0) - 1)
        return ms0[k] + (c - pc0[k]) * rate[k], k
    ranges = [{"node": NODE_OF.get(tag_of_slot.get(int(r["slot"]), ""), "?"), "s": float(a), "e": float(b)}
              for r, a, b in zip(rng, ms0, ms1)]
    # unit states per thread over the whole run (events never span two ranges)
    segs = {}
    for w in range(4):
        E = D["ev"][w]
        t0c = E["t0"].astype(np.int64)
        evs = list(zip(t0c.tolist(), (t0c + E["dur"].astype(np.int64)).tolist(), E["type"].tolist()))
        fl = ut.flatten(evs)
        if not fl:
            segs[w] = []
            continue
        S = np.array([f[0] for f in fl], dtype=np.int64)
        Ee = np.array([f[1] for f in fl], dtype=np.int64)
        sm, k = c2ms(S)
        em, _ = c2ms(Ee)
        segs[w] = [(float(a), float(b), ut.STATE[ty], ranges[kk]["node"]) for a, b, (_, _, ty), kk in zip(sm, em, fl, k)]
    return {"T": T, "H": T["hyper_ms"], "warm": T["warm"], "lane_of": lane_of, "jobs": jobs, "ranges": ranges,
            "segs": segs, "drops": [int(x) for x in D["drop_ev"]] + [int(D["drop_rng"])], "meta": m}


def frames_fast(run):
    """per-frame stats without the O(frames x segments) scans: bin the (already disjoint per thread) segments"""
    H = run["H"]
    nf = max(j["epoch"] for j in run["jobs"]) + 1
    def per_frame(iv):
        out = np.zeros(nf)
        for s, e in iv:
            k0, k1 = int(s // H), int(e // H)
            for k in range(max(k0, 0), min(k1, nf - 1) + 1):
                out[k] += max(0.0, min(e, (k + 1) * H) - max(s, k * H))
        return out
    hmx = union([(s, e) for s, e, st, n in run["segs"][0] if st == "HMX"])
    hvx_t = {w: [(s, e) for s, e, st, n in run["segs"][w] if st == "HVX"] for w in range(4)}
    hvx = union([iv for w in hvx_t for iv in hvx_t[w]])
    npu = union([(r["s"], r["e"]) for r in run["ranges"]])
    both = []
    i = j = 0
    while i < len(hmx) and j < len(hvx):
        s, e = max(hmx[i][0], hvx[j][0]), min(hmx[i][1], hvx[j][1])
        if s < e:
            both.append((s, e))
        if hmx[i][1] < hvx[j][1]:
            i += 1
        else:
            j += 1
    cols = {"npu_ms": per_frame(npu), "hmx_ms": per_frame(hmx), "hvx_ms": per_frame(hvx), "both_ms": per_frame(both),
            "hvx_thread_ms": sum(per_frame(hvx_t[w]) for w in range(4))}
    per_net = {}
    for n in NETS:
        per_net[n] = {"npu_ms": per_frame(union([(r["s"], r["e"]) for r in run["ranges"] if r["node"] == n])),
                      "hmx_ms": per_frame(union([(s, e) for s, e, st, nn in run["segs"][0] if st == "HMX" and nn == n])),
                      "hvx_ms": per_frame(union([(s, e) for w in range(4) for s, e, st, nn in run["segs"][w] if st == "HVX" and nn == n]))}
    F = []
    for k in range(nf):
        f = {"frame": k}
        f.update({c: round(float(v[k]), 4) for c, v in cols.items()})
        f["per_net"] = {n: {c: round(float(v[k]), 4) for c, v in per_net[n].items()} for n in NETS}
        F.append(f)
    return F


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def gantt(runs, frames, out, title, zoom=False):
    hr = []
    for a, run in runs:
        nl = len(set(run["lane_of"].values()))
        hr += [0.5 + 0.38 * (nl + 5)]
    fig, axs = plt.subplots(len(hr), 1, figsize=(10.5, 1.0 + sum(hr) * 0.95), sharex=not zoom, gridspec_kw={"height_ratios": hr, "hspace": 0.55})
    axs = np.atleast_1d(axs)
    for ax, (a, run) in zip(axs, runs):
        H = run["H"]
        f0 = frames[0] * H
        lo, hi = f0, (frames[-1] + 1) * H
        lanes = sorted(set(run["lane_of"].values()))
        rows = {}
        y = 0
        for t in (3, 2, 1, 0):
            rows[("hvx", t)] = y; y += 1
        rows["hmx"] = y; y += 1
        for l in reversed(lanes):
            rows[("lane", l)] = y; y += 1
        for k in frames:
            ax.axvline(k * H - f0, color=INK2, lw=0.8, ls=(0, (2, 2)))
        for j in run["jobs"]:
            if j["e"] > lo and j["s"] < hi:
                ax.barh(rows[("lane", run["lane_of"][j["node"]])], j["e"] - j["s"], left=j["s"] - f0, height=0.62, color=COLOR[j["node"]],
                        edgecolor="white", linewidth=0.6 if not zoom else 0.3)
                if (j["e"] - j["s"]) >= (9 if not zoom else 3):
                    ax.text((j["s"] + j["e"]) / 2 - f0, rows[("lane", run["lane_of"][j["node"]])], SHORT[j["node"]], ha="center",
                            va="center", fontsize=6.5, color=INK)
        for w in range(4):
            for s, e, st, n in run["segs"][w]:
                if e <= lo or s >= hi or n not in COLOR:
                    continue
                if st == "HMX" and w == 0:
                    ax.barh(rows["hmx"], e - s, left=s - f0, height=0.7, color=COLOR[n], linewidth=0)
                elif st == "HVX":
                    ax.barh(rows[("hvx", w)], e - s, left=s - f0, height=0.7, color=COLOR[n], linewidth=0)
        names = {rows["hmx"]: "NPU HMX"}
        names.update({rows[("hvx", t)]: f"NPU HVX t{t}" for t in range(4)})
        names.update({rows[("lane", l)]: f"lane {l}" for l in lanes})
        ax.set_yticks(list(names.keys()))
        ax.set_yticklabels(list(names.values()), fontsize=7.5, color=INK2)
        ax.axhline(rows["hmx"] + 0.5, color=GRID, lw=0.8)
        ax.set_ylim(-0.6, y - 0.4)
        ax.set_xlim(-1 if zoom else -3, len(frames) * H + (1 if zoom else 3))
        style(ax)
        F = run["F"]
        fs = [F[k] for k in frames if k < len(F)]
        hm = np.mean([f["hmx_ms"] / f["npu_ms"] for f in fs if f["npu_ms"]]) * 100
        hv = np.mean([f["hvx_ms"] / f["npu_ms"] for f in fs if f["npu_ms"]]) * 100
        nb = np.mean([f["npu_ms"] for f in fs])
        ax.set_title(f"{TITLE.get(a, a)}\nNPU busy {nb:.1f} ms / frame; inside it HMX {hm:.0f}%, HVX (any thread) {hv:.0f}%   "
                     f"(run {os.path.basename(run['prefix'])}, unit trace on)", loc="left", fontsize=8.5, color=INK, pad=6)
    axs[-1].set_xlabel(f"ms from the release of frame {frames[0]} (dashed lines: a new camera frame every 100 ms)", fontsize=8.5, color=INK2)
    hs = [plt.Rectangle((0, 0), 1, 1, color=COLOR[n]) for n in NETS]
    fig.legend(hs, [LABEL[n] for n in NETS], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK, y=1.0 + 0.25 / fig.get_figheight())
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    args = [a for a in sys.argv[2:] if ":" in a]
    fr = sys.argv[sys.argv.index("--frames") + 1] if "--frames" in sys.argv else "100,3"
    z = int(sys.argv[sys.argv.index("--zoom") + 1]) if "--zoom" in sys.argv else 100
    f0, nfr = map(int, fr.split(","))
    runs, FJ, SJ = [], {}, {}
    for spec in args:
        arm, table, prefix = spec.split(":")
        run = load_run(table, prefix)
        run["prefix"] = prefix
        run["F"] = frames_fast(run)
        runs.append((arm, run))
        FJ[arm] = run["F"]
        W = [f for f in run["F"] if f["frame"] >= run["warm"]]
        med = lambda key: round(float(np.median([f[key] for f in W])), 3)
        frac = lambda key: round(float(np.median([f[key] / f["npu_ms"] for f in W if f["npu_ms"]])), 4)
        SJ[arm] = {"frames": len(W), "drops": run["drops"], "npu_ms": med("npu_ms"), "hmx_ms": med("hmx_ms"), "hvx_ms": med("hvx_ms"),
                   "both_ms": med("both_ms"), "hvx_thread_ms": med("hvx_thread_ms"),
                   "hmx_of_frame": round(float(np.median([f["hmx_ms"] / run["H"] for f in W])), 4),
                   "hvx_of_frame": round(float(np.median([f["hvx_ms"] / run["H"] for f in W])), 4),
                   "hmx_of_npu": frac("hmx_ms"), "hvx_of_npu": frac("hvx_ms"), "both_of_npu": frac("both_ms"),
                   "hvx_threads_avg": round(float(np.median([f["hvx_thread_ms"] / f["hvx_ms"] for f in W if f["hvx_ms"]])), 3),
                   "hmx_of_npu_p10_p90": [round(float(np.percentile([f["hmx_ms"] / f["npu_ms"] for f in W if f["npu_ms"]], q)), 4) for q in (10, 90)],
                   "hvx_of_npu_p10_p90": [round(float(np.percentile([f["hvx_ms"] / f["npu_ms"] for f in W if f["npu_ms"]], q)), 4) for q in (10, 90)],
                   "per_net": {n: {c: round(float(np.median([f["per_net"][n][c] for f in W])), 3) for c in ("npu_ms", "hmx_ms", "hvx_ms")} for n in NETS}}
        print(arm, json.dumps(SJ[arm]))
    json.dump(FJ, open(os.path.join(OUT, "walk_frames.json"), "w"))
    json.dump(SJ, open(os.path.join(OUT, "walk_summary.json"), "w"), indent=1)
    frames = list(range(f0, f0 + nfr))
    gantt(runs, frames, os.path.join(OUT, f"gantt_unit_frames{frames[0]}-{frames[-1]}.png"),
          "forest_dog + 50 Hz policy on the VENTUNO Q through the XPU-RT walker: NPU split into HMX and HVX (our unit trace)")
    gantt(runs, [z], os.path.join(OUT, f"gantt_unit_frame{z}.png"), f"One frame ({z}) zoomed: NPU split into HMX and HVX (our unit trace)", zoom=True)
