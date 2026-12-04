#!/usr/bin/env python3
"""memctn_var.py (k3_kernopt10, C456): cheap memctn check of the CLIPSeg attention variants in stack A.

Per arm: CLIPSeg X4 group times from the --prof runs (work/cp{1,2}_ARM.prof, op -> group by the memctn unit
groups), scaled to the arm's measured alone median; memctn (mcm_params_v2) gives the student's (loco, X 0-3)
expected slowdown over the stack's states (CLIPSeg group g active / idle x ViPlanner A8 active / idle, duties from
the co-run medians), predicted student time = T_iso E[s]. Fits (a) one global pi_clip to the measured student p50
of all arms, (b) pi_clip per arm; ranks the arms by predicted slowdown vs measured p50, miss % and p99.
  memctn_var.py VARSUM_TABLE.md [--tiso MS]
"""
import json, re, sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import spearmanr
sys.path.insert(0, "/scratch2/dima/k3_kernopt10/XPU-RT/xpu-rt")
import memctn  # noqa: E402

S = "/scratch2/dima/k3_kernopt10"
P = json.load(open(f"{S}/XPU-RT/data/xpurt_memctn/params/mcm_params_v2.json"))
G = json.load(open("/scratch2/dima/k3_mmkopt/work/groups.json"))["clip"]["groups"]
U = json.load(open("/scratch2/dima/k3_mmkopt/work/units.json"))["clip"]["units"]
TISO = float(sys.argv[sys.argv.index("--tiso") + 1]) if "--tiso" in sys.argv else 8.443   # r9 alone action_ms
TV, PV = 52.0, 200.0           # ViPlanner co-run p50 / period (stack A)
PC = 500.0                     # CLIPSeg period

def group_us(path):
    us = {}
    for l in open(path):
        m = re.match(r"PROF_OP graph (\d+) \S+ .*us=([\d.]+)", l)
        if m: us[int(m.group(1))] = us.get(int(m.group(1)), 0.0) + float(m.group(2))
    out = []
    for a, b in G:
        out.append(sum(us.get(U[u]["op"], 0.0) for u in range(a, b) if U[u]["type"] == "op"))
    return np.array(out)

def table(md):
    rows = {}
    for l in open(md):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) < 10 or not re.match(r"^[0-9.]+ \(", c[1] or ""): continue
        rows[c[0]] = dict(alone=float(c[1].split()[0]), corun=float(c[2]), miss=float(c[5].split()[0]),
                          p50=float(c[6]), p99=float(c[7]), vp50=float(c[9]))
    return rows

def pred(params, gt, clip_corun, vp50):
    M = memctn.MemModel(params)
    st = M.demand("loco", 0, "X", range(0, 4), TISO)
    vs = [M.demand("vipl", g, "A", range(8, 16), vp50 / 8) for g in range(8)]
    cs = [M.demand("clip", g, "X", range(4, 8), gt[g]) for g in range(8)]
    dc, dv = clip_corun / PC, vp50 / PV
    fg = gt / gt.sum()
    es = 0.0
    for vi in (0, 1):
        pv = dv if vi else 1 - dv
        for v in (vs if vi else [None]):
            wv = pv / (8 if vi else 1)
            es += wv * (1 - dc) * M.slowdown(st, [v] if v else [])
            for g in range(8):
                es += wv * dc * fg[g] * M.slowdown(st, ([v] if v else []) + [cs[g]])
    return TISO * es

def main():
    rows = table(sys.argv[1])
    arms = list(rows)
    gts = {}
    for a in arms:
        g = (group_us(f"{S}/work/cp1_{a}.prof") + group_us(f"{S}/work/cp2_{a}.prof")) / 2
        gts[a] = g / g.sum() * rows[a]["alone"]
    def with_pi(pi):
        q = json.loads(json.dumps(P)); q["pi"]["clip"]["X"] = pi; return q
    pi0 = P["pi"]["clip"]["X"]
    def sse(pi):
        q = with_pi(pi); return sum((pred(q, gts[a], rows[a]["corun"], rows[a]["vp50"]) - rows[a]["p50"]) ** 2 for a in arms)
    fit = minimize_scalar(sse, bounds=(0.0, 20.0), method="bounded").x
    print(f"T_iso {TISO} ms; pi_clip,X fitted (v2) {pi0:.3f}; refit on the arms' student p50 {fit:.3f}")
    print("| arm | CLIPSeg alone ms | group ms (8) | pred student ms (pi v2) | pred (pi refit) | measured p50 | pi per arm | miss % | p99 |")
    print("|---|---|---|---|---|---|---|---|---|")
    pv2, prf, pa = {}, {}, {}
    for a in arms:
        r = rows[a]
        pv2[a] = pred(P, gts[a], r["corun"], r["vp50"]); prf[a] = pred(with_pi(fit), gts[a], r["corun"], r["vp50"])
        f = lambda pi: pred(with_pi(pi), gts[a], r["corun"], r["vp50"]) - r["p50"]
        try: pa[a] = brentq(f, 0.0, 50.0)
        except ValueError: pa[a] = float("nan")
        print(f"| {a} | {r['alone']:.1f} | {' '.join(f'{x:.1f}' for x in gts[a])} | {pv2[a]:.3f} | {prf[a]:.3f} | {r['p50']:.2f} | "
              f"{pa[a]:.2f} | {r['miss']:.2f} | {r['p99']:.1f} |")
    # deltas against arm O (all attention flags off): the ViPlanner / idle baseline cancels
    ref = "O" if "O" in arms else arms[0]
    def dpred(pi):
        q = with_pi(pi); b0 = pred(q, gts[ref], rows[ref]["corun"], rows[ref]["vp50"])
        return {a: pred(q, gts[a], rows[a]["corun"], rows[a]["vp50"]) - b0 for a in arms}
    meas = {a: rows[a]["p50"] - rows[ref]["p50"] for a in arms}
    dsse = lambda pi: sum((dpred(pi)[a] - meas[a]) ** 2 for a in arms)
    dfit = minimize_scalar(dsse, bounds=(0.0, 20.0), method="bounded").x
    d0, d1 = dpred(pi0), dpred(dfit)
    print(f"\nstudent p50 deltas vs arm {ref} (ms): pi_clip refit on the deltas {dfit:.2f} (v2 {pi0:.3f})")
    print("| arm | measured d p50 | memctn d (pi v2) | memctn d (pi refit) |")
    print("|---|---|---|---|")
    for a in arms: print(f"| {a} | {meas[a]:+.3f} | {d0[a]:+.4f} | {d1[a]:+.3f} |")
    res = sum((d1[a] - meas[a]) ** 2 for a in arms); tot = sum((meas[a] - np.mean(list(meas.values()))) ** 2 for a in arms)
    print(f"R^2 of the refit deltas {1 - res / tot:.2f}")
    for nm, key in (("student p50", "p50"), ("miss %", "miss"), ("student p99", "p99")):
        rho, p = spearmanr([pv2[a] for a in arms], [rows[a][key] for a in arms])
        print(f"Spearman(memctn predicted student time, {nm}) = {rho:+.2f} (p {p:.2f}, n {len(arms)})")
    rho, p = spearmanr([rows[a]["alone"] for a in arms], [rows[a]["miss"] for a in arms])
    print(f"Spearman(CLIPSeg alone ms, miss %) = {rho:+.2f} (p {p:.2f})")

if __name__ == "__main__":
    main()
