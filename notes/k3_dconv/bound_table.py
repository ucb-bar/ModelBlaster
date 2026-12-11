#!/usr/bin/env python3
"""Per-conv % of the IME compute bound from K3_DC_PROF lines (dcprof.sh logs).
  bound_table.py LOG WIDTH [WIDTH ...]   -> markdown table per width
IME peaks (board probes, 8 independent accumulators, L1 operands): A100 int8 vmadot 1024 MAC / 0.62 ns = 1652 MAC/ns per
core, A100 fp16 vfwmadot 512 MAC / 0.743 ns = 689 MAC/ns, X100 int8 128 MAC / 0.457 ns = 280 MAC/ns. bound = MACs /
(peak x cores); % = bound / (input pass + conv + epilogue). MACs are the conv's own (no padding or tile waste)."""
import sys, re
PEAK = {("A", 8): 1652.0, ("A", 16): 689.0, ("X", 8): 280.0}
log = open(sys.argv[1]).read().splitlines()
for W in sys.argv[2:]:
    kind, cores = W[0], int(W[1:])
    rows = []
    for l in log:
        f = l.split()
        if len(f) < 22 or f[1] != W or "DCPROF" not in l:
            continue
        i = f.index("DCPROF")
        op, mode, IC, k, S, out, N, tin, tcv = f[i + 2], int(f[i + 4]), int(f[i + 6]), f[i + 7], f[i + 9], f[i + 11], int(f[i + 13]), float(f[i + 15]), float(f[i + 17])
        kh, kw = map(int, k.split("x")); oh, ow = map(int, out.split("x"))
        mac = oh * ow * N * IC * kh * kw
        b = mac / (PEAK[(kind, mode)] * cores) / 1e3
        rows.append((op, mode, IC, k, S, out, N, mac / 1e6, tin, tcv, b, 100 * b / (tin + tcv)))
    if not rows:
        continue
    tm = sum(r[7] for r in rows); tt = sum(r[8] + r[9] for r in rows); tb = sum(r[10] for r in rows)
    print(f"\n### {W} ({'fp16 vfwmadot' if rows[0][1] == 16 else 'int8 vmadot'}): {len(rows)} convs, {tm:.1f} MMAC, measured {tt/1e3:.3f} ms, IME bound {tb/1e3:.3f} ms ({100*tb/tt:.1f} %)\n")
    print("| op | IC | k | S | out | N | MMAC | input us | conv+epi us | IME bound us | % of bound |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]:.2f} | {r[8]:.1f} | {r[9]:.1f} | {r[10]:.2f} | {r[11]:.1f} |")
