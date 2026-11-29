"""tailsum.py LOG...: 2+2 tail study (coB3.sh lines '<arm> LCV RESULT periodic node=...'): per arm, the student's misses
per run, p99 per run, pooled misses; CLIPSeg / ViPlanner p50; aggressor GB/s"""
import re, sys, statistics as st
from collections import defaultdict, OrderedDict
d = defaultdict(lambda: defaultdict(list)); agg = defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        m = re.match(r"(\S+) LCV RESULT periodic node=(\S+) jobs=(\d+) misses=(\d+).*resp_ms_med=([\d.]+) resp_ms_p99=([\d.]+)", l)
        if m:
            a, node, jobs, mi, med, p99 = m.groups(); d[a][node].append((int(mi), int(jobs), float(med), float(p99)))
        m = re.match(r"(\S+) cpu\d+ AGG .*GBps=([\d.]+)", l)
        if m: agg[m.group(1)].append(float(m.group(2)))
order = ["L", "LV", "LC", "r9", "r8", "np1", "aL2", "aDR"]
print("| arm | runs | student misses per run | pooled misses / jobs | student p50 ms | p99 ms per run (median) | CLIPSeg p50 | ViPlanner p50 | aggressor GB/s per core |")
print("|---|---|---|---|---|---|---|---|---|")
for a in order + [x for x in d if x not in order]:
    if a not in d: continue
    lo = d[a]["loco"]
    mis = [x[0] for x in lo]; jobs = sum(x[1] for x in lo)
    cl = d[a].get("clip", []); vi = d[a].get("vipl", [])
    c50 = f"{st.median([x[2] for x in cl]):.1f}" if cl else "-"
    v50 = f"{st.median([x[2] for x in vi]):.1f}" if vi else "-"
    ag = f"{st.median(agg[a]):.2f}" if agg.get(a) else "-"
    print(f"| {a} | {len(lo)} | {', '.join(map(str, mis))} | {sum(mis)} / {jobs} | {st.median([x[2] for x in lo]):.2f} | "
          f"{', '.join('%.1f' % x[3] for x in lo)} ({st.median([x[3] for x in lo]):.1f}) | {c50} | {v50} | {ag} |")
