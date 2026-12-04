"""profcmp.py PROF... : per (op kind, GEMM shape) total us per run of k3ir --prof outputs run with K3_GEMM_SHAPES=1,
one column per file. Linear ops are matched to the GEMM debug lines in execution order."""
import re, sys
from collections import OrderedDict
cols = []
for f in sys.argv[1:]:
    L = open(f).read().splitlines()
    gem = [l for l in L if l.startswith("GEMM ")]
    ops = [l for l in L if l.startswith("PROF_OP")]
    nlin = sum(1 for l in ops if "linear" in l)
    gi = 0; d = OrderedDict()
    for l in ops:
        m = re.match(r"PROF_OP (\S+) (\d+) (\S+) .*us=([\d.]+)", l)
        g, i, kind, us = m.group(1), int(m.group(2)), m.group(3), float(m.group(4))
        key = kind
        if "linear" in kind and gi < len(gem):
            mm = re.search(r"M=(\d+) N=(\d+) K=(\d+)", gem[gi]); gi += 1
            key = f"{kind} {mm.group(1)}x{mm.group(3)}->{mm.group(2)}"
        d[key] = d.get(key, 0) + us
    tot = re.findall(r"total_ms=([\d.]+)", "\n".join(L))
    cols.append((f, d, tot[0] if tot else "?"))
keys = []
for _, d, _ in cols:
    for k in d:
        if k not in keys: keys.append(k)
keys.sort(key=lambda k: -cols[0][1].get(k, 0))
print("| op | " + " | ".join(c[0].split("/")[-1] for c in cols) + " |")
print("|---|" + "---|" * len(cols))
print("| total_ms | " + " | ".join(c[2] for c in cols) + " |")
for k in keys:
    v = [c[1].get(k, 0) / 1000 for c in cols]
    if max(v) < 0.2: continue
    print(f"| {k} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
