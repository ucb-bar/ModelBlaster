"""roofline16.py PLAN PROF [PEAK_GMACS BW_GBS]: per-op roofline of the student's fp16 plan on 4 A78 vs a --prof run.
Bound per op = max(MAC / peak, bytes / bw); bytes = binary16 weights + activations in and out. Average step = (first step
+ 4 steady steps) / 5: on the steady steps the DDPM hoist (rowinv) skips the cond-only ops (1-7) and runs the cond
encoder (9-14) and the cross-attention K / V projections on the timestep row only (1 of 17 rows). Attention = the fused
chain (two bmm). --prof times are the same average (window 0, iters x 5 steps)."""
import json, re, sys
from collections import defaultdict
import numpy as np
plan, prof = sys.argv[1], sys.argv[2]
PEAK = float(sys.argv[3]) if len(sys.argv) > 3 else 142.2   # GMAC/s: fp16 FMLA 2 x 33.6 + 2 x 37.5 (cpu0-1 2.11, cpu2-3 2.36 GHz)
BW = float(sys.argv[4]) if len(sys.argv) > 4 else 24.9      # GB/s: 4 A78 streaming read (ubench/bw)
names = json.load(open(plan.replace(".plan", ".names.json")))
w = np.fromfile(plan, np.int64)
nt, no, ni, nout = w[1:5]; p = 7
T = w[p:p + 5 * nt].reshape(nt, 5); p += 5 * nt + ni + nout
OPW = 3 + 8 + 4 + 6 + 40 + 4
ops = w[p:p + OPW * no].reshape(no, OPW)
def tsz(t): return int(T[t][2])          # element count
skip = set(range(1, 8)); short = set(range(9, 15))
kinds = names["op_kinds"]
rows_short = {}
for i in range(no):
    k = kinds[i]; ip = ops[i][21:61]
    if k == "linear" and ip[0] == 17 and i > 30: short.add(i)   # cross-attention K / V on the 17 memory rows
def cost(i, steady):
    k = kinds[i]; r = ops[i]; nin, nouts = r[1], r[2]; ins = list(r[3:3 + nin]); outs = list(r[11:11 + nouts]); ip = r[21:61]
    if steady and i in skip: return 0, 0
    frac = 1.0 / 17 if steady and i in short else 1.0
    act = sum(tsz(t) for t in ins + outs) * 2 * frac
    if k == "linear":
        M, K, N = ip[0], ip[1], ip[2]
        return M * K * N * frac, K * N * 2 + N * 2 + act
    if k == "bmm_strided":
        return ip[0] * ip[1] * ip[2] * ip[3] * ip[4], act
    return 0, act
def bound(i, steady):
    mac, by = cost(i, steady)
    return max(mac / PEAK / 1e3, by / BW / 1e3)    # us
meas = {}
for line in open(prof):
    m = re.match(r"PROF_OP \S+ (\d+) (\S+) impl=(\d+) f16=\d+ us=([\d.]+)", line)
    if m: meas[int(m.group(1))] = float(m.group(4))
# group: attention chains / fused consumers count with their head (measured there)
agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
tot_b = tot_m = 0.0; macs = 0.0; byts = 0.0
for i in range(no):
    k = kinds[i]
    b = (bound(i, False) + 4 * bound(i, True)) / 5
    mac = (cost(i, False)[0] + 4 * cost(i, True)[0]) / 5; by = (cost(i, False)[1] + 4 * cost(i, True)[1]) / 5
    grp = "linear (+ fused gelu / residual add)" if k in ("linear", "gelu") or (k == "add" and i > 17) else \
          "attention (2 bmm + scale + mask + softmax)" if k in ("bmm_strided", "mul_scalar", "ewise2", "softmax") else \
          "layer_norm" if k == "layer_norm" else "other (cond path, casts, copies)"
    agg[grp][0] += b; agg[grp][1] += meas.get(i, 0.0); agg[grp][2] += mac; agg[grp][3] += 1
    tot_b += b; tot_m += meas.get(i, 0.0); macs += mac; byts += by
print(f"peak {PEAK} GMAC/s, bw {BW} GB/s; average step: {macs/1e6:.1f} MMAC, {byts/1e6:.2f} MB")
print(f"{'group':44s} {'ops':>4s} {'MMAC':>7s} {'roofline us':>11s} {'measured us':>11s} {'%':>5s}")
for g, (b, m, mac, n) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"{g:44s} {n:4d} {mac/1e6:7.1f} {b:11.1f} {m:11.1f} {100*b/m if m else 0:5.0f}")
print(f"{'total':44s} {no:4d} {macs/1e6:7.1f} {tot_b:11.1f} {tot_m:11.1f} {100*tot_b/tot_m:5.0f}")
