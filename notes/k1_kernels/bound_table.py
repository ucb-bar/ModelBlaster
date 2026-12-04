"""bound_table.py (k1_kernels): per-conv-layer % of the hardware bound from a kbench_conv / kbench_s8 board log.

  python3 bound_table.py LOG [--kind ime|rvv_new|old] [--peak GMACS] [--loop GMACS] [--title T]

Bound per layer = MACs / peak, one hart. Peaks (k1_kernels board microbenchmarks, cluster 0 X60 hart):
  IME compute bound 200 GMAC/s (smt.vmadot, 8 independent accumulators, operands in registers, probe_k1 TPUT vmadot8);
  IME load-bound loop ceiling ~83 GMAC/s (8 vmadot + 6 operand loads per 8-deep slab, imebench2 SLAB a/b);
  RVV: from rvvmac (vwmacc.vx e16->e32 m4, 32 MAC per instruction), given with --peak.
Prints a markdown table: layer, shape, MMAC, old us, kind us, speed-up, GMAC/s, bound us, % of bound, % of loop ceiling.
"""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--kind", default="ime")
ap.add_argument("--peak", type=float, default=200.0)
ap.add_argument("--loop", type=float, default=83.0)
ap.add_argument("--section", default=None, help="only lines after a '### <section>' header line containing this")
ap.add_argument("--title", default="")
ap.add_argument("--net", default=None, help="only this network's layers")
a = ap.parse_args()

pat = re.compile(r"SHAPE (\S+)\s+(\d+) IC\s*(\d+)\s+(\d+)x(\d+)\s+OC\s*(\d+) (\d)x(\d) s(\d) p(\d) N(\d) \| old\s+([\d.]+) us(.*)")
rows = []
on = a.section is None
for line in open(a.log):
    if line.startswith("### "):
        on = a.section is None or a.section in line
        continue
    if not on:
        continue
    m = pat.search(line)
    if not m:
        continue
    net, lid, IC, IH, IW, OC, KH, KW, S, P, N, old, rest = m.groups()
    if a.net and net != a.net:
        continue
    IC, IH, IW, OC, KH, KW, S, P, N = map(int, (IC, IH, IW, OC, KH, KW, S, P, N))
    km = re.search(re.escape(a.kind) + r"\s+([\d.]+) us", rest)
    if not km:
        continue
    t = float(km.group(1)); old = float(old)
    OH = (IH + 2 * P - KH) // S + 1; OW = (IW + 2 * P - KW) // S + 1
    mac = N * OC * OH * OW * IC * KH * KW
    rows.append((net, int(lid), f"{IC}->{OC} {KH}x{KW} s{S} {IH}x{IW}", mac, old, t))

print(f"### {a.title or a.log} ({a.kind}, bound {a.peak:.0f} GMAC/s per hart, loop ceiling {a.loop:.0f})\n")
print("| net | layer | shape | MMAC | old us | %s us | x | GMAC/s | bound us | %% of bound | %% of loop ceiling |" % a.kind)
print("|---|---|---|---|---|---|---|---|---|---|---|")
tm = to = tt = 0.0
for net, lid, sh, mac, old, t in rows:
    b = mac / a.peak / 1e3
    print(f"| {net} | {lid} | {sh} | {mac/1e6:.2f} | {old:.1f} | {t:.1f} | {old/t:.2f} | {mac/t/1e3:.1f} | {b:.1f} | {100*b/t:.1f} | {100*mac/a.loop/1e3/t:.1f} |")
    tm += mac; to += old; tt += t
if rows:
    b = tm / a.peak / 1e3
    print(f"| **sum** | {len(rows)} | | {tm/1e6:.1f} | {to:.0f} | {tt:.0f} | {to/tt:.2f} | {tm/tt/1e3:.1f} | {b:.0f} | {100*b/tt:.1f} | {100*tm/a.loop/1e3/tt:.1f} |")
