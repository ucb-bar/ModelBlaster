"""action_breakdown.py: where a 5-step student action's time goes, from an HTP_UNITTRACE dump (vq-unittrace).

  python3 action_breakdown.py PREFIX [--steps 5] [--tag step] [--json OUT]

Ranges of graph TAG are grouped into actions of STEPS consecutive ranges (warm-up actions dropped: the first 3).
Per action: wall (first range start -> last range end, qtimer), sum of DSP ranges, host gaps between ranges
(output fetch + DDPM glue on the CPU + input write + dispatch). Per range: executor (thread 0) states split by op
implementation family (HMX issue span, HVX task, DMA wait, WAIT spin, OTHER scalar) and the range time outside any
op (run_range bookkeeping), worker HVX busy, and the union of HMX / HVX busy. Medians over actions."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from unittrace import load, window_states, graph, T_OP, QT_HZ   # noqa: E402


def fam(impl):
    if impl.startswith("hmx16_lin"):
        return "linear(HMX)"
    if impl.startswith("hvx_attn"):
        return "attention"
    if impl == "udma_copy":
        return "copy/concat"
    if impl == "hvx_ew":
        return "elementwise"
    return impl or "other"


def main():
    pre = sys.argv[1]
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 5
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "step"
    warm = int(sys.argv[sys.argv.index("--warm") + 1]) if "--warm" in sys.argv else 3
    D = load(pre)
    g = graph(D, tag)
    R = D["rng"][D["rng"]["slot"] == g["slot"]]
    R = R[np.argsort(R["qt0"])]
    clk = D["meta"]["core_clk_hz"]
    # a range may be a whole step [0, n_ops) or (fused builds) several ranges per action; group by range count
    na = len(R) // steps
    acts = []
    E0 = D["ev"][0]
    m = (E0["type"] == T_OP) & (E0["slot"] == g["slot"])
    ot0 = E0["t0"][m].astype(np.int64); ot1 = ot0 + E0["dur"][m].astype(np.int64); oop = E0["op"][m]
    for a in range(warm, na):
        rr = R[a * steps:(a + 1) * steps]
        wall = (int(rr["qt1"][-1]) - int(rr["qt0"][0])) / QT_HZ * 1e3
        dsp = [(int(r["qt1"]) - int(r["qt0"])) / QT_HZ * 1e3 for r in rr]
        gaps = [(int(rr["qt0"][k + 1]) - int(rr["qt1"][k])) / QT_HZ * 1e3 for k in range(steps - 1)]
        cat = {}
        busy = {"HMX": 0, "HVX_any": 0, "HMX_or_HVX": 0, "workers_HVX": 0}
        for r in rr:
            pa, pb = int(r["pc0"]), int(r["pc1"])
            S = window_states(D, pa, pb, g["slot"])
            # executor states by op family
            i0 = np.searchsorted(ot0, pa, side="left"); i1 = np.searchsorted(ot0, pb, side="left")
            for s, e, st in S[0]:
                j = np.searchsorted(ot0[i0:i1], s, side="right") - 1 + i0
                if j >= i0 and ot1[j] > s:
                    f = fam(g["ops"][int(oop[j])][1])
                else:
                    f = "range(no op)"
                cat[(f, st)] = cat.get((f, st), 0) + (e - s)
            # unit busy (union over threads) on a 1-cycle-exact interval union
            def union(iv):
                iv = sorted(iv); tot = 0; cs = ce = None
                for s, e in iv:
                    if cs is None or s > ce:
                        if cs is not None: tot += ce - cs
                        cs, ce = s, e
                    else:
                        ce = max(ce, e)
                return tot + (ce - cs if cs is not None else 0)
            hmx = [(s, e) for s, e, st in S[0] if st == "HMX"]
            hvx = [(s, e) for w in S for s, e, st in S[w] if st == "HVX"]
            busy["HMX"] += union(hmx); busy["HVX_any"] += union(hvx); busy["HMX_or_HVX"] += union(hmx + hvx)
            busy["workers_HVX"] += sum(e - s for w in (1, 2, 3) for s, e, st in S[w] if st == "HVX")
        acts.append({"wall": wall, "dsp": dsp, "gaps": gaps,
                     "cat": {f"{k[0]}|{k[1]}": v / clk * 1e3 for k, v in cat.items()},
                     "busy": {k: v / clk * 1e3 for k, v in busy.items()}})
    med = lambda xs: float(np.median(xs))
    out = {"prefix": pre, "actions": len(acts), "clk_hz": clk,
           "wall_ms": med([a["wall"] for a in acts]),
           "dsp_sum_ms": med([sum(a["dsp"]) for a in acts]),
           "dsp_per_step_ms": [med([a["dsp"][k] for a in acts]) for k in range(steps)],
           "gap_sum_ms": med([sum(a["gaps"]) for a in acts]),
           "gap_per_step_ms": [med([a["gaps"][k] for a in acts]) for k in range(steps - 1)],
           "busy_ms": {k: med([a["busy"][k] for a in acts]) for k in acts[0]["busy"]}}
    keys = sorted({k for a in acts for k in a["cat"]})
    out["executor_ms"] = {k: med([a["cat"].get(k, 0.0) for a in acts]) for k in keys}
    print(f"{pre}: {len(acts)} actions, clk {clk/1e9:.3f} GHz")
    print(f"  action wall {out['wall_ms']:.3f} ms = DSP ranges {out['dsp_sum_ms']:.3f} + host gaps {out['gap_sum_ms']:.3f}")
    print("  DSP per step", " ".join(f"{x:.3f}" for x in out["dsp_per_step_ms"]), "| gaps", " ".join(f"{x:.3f}" for x in out["gap_per_step_ms"]))
    print("  busy (per action, ms):", " ".join(f"{k}={v:.3f}" for k, v in out["busy_ms"].items()))
    print("  executor thread per action (ms), by op family | state:")
    fams = sorted({k.split("|")[0] for k in keys})
    sts = ["HMX", "HVX", "DMA", "WAIT", "OTHER"]
    print("    " + "family".ljust(16) + "".join(s.rjust(8) for s in sts) + "   total")
    for f in fams:
        row = [out["executor_ms"].get(f"{f}|{s}", 0.0) for s in sts]
        print("    " + f.ljust(16) + "".join(f"{x:8.3f}" for x in row) + f"   {sum(row):.3f}")
    tot = [sum(out["executor_ms"].get(f"{f}|{s}", 0.0) for f in fams) for s in sts]
    print("    " + "TOTAL".ljust(16) + "".join(f"{x:8.3f}" for x in tot) + f"   {sum(tot):.3f}")
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
