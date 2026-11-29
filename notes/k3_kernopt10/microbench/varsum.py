"""varsum.py LOG...: CLIPSeg attention-variant co-runs (coV.sh / clV.sh lines). Per arm: CLIPSeg alone latency (median of
the per-job medians), co-run CLIPSeg response p50, student misses (pooled, per-run mean), student p50 / p99 (median of
per-run values, and pooled p99 by job-weighted median of per-run p99), ViPlanner p50; bootstrap 90 % CI of the miss rate
over runs."""
import re, sys, statistics as st, random
from collections import defaultdict
co = defaultdict(lambda: defaultdict(list)); cl = defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        m = re.match(r"\S+ (\S+) LCV RESULT periodic node=(\S+) jobs=(\d+) misses=(\d+).*resp_ms_med=([\d.]+) resp_ms_p99=([\d.]+) resp_ms_max=([\d.]+)", l)
        if m:
            a, node, jobs, mi, med, p99, mx = m.groups()
            co[a][node].append((int(jobs), int(mi), float(med), float(p99), float(mx)))
        m = re.match(r"CLV (\S+) \S+ RESULT wall_ms_median=([\d.]+)", l)
        if m: cl[m.group(1)].append(float(m.group(2)))
order = ["D", "O", "nx26", "nnp", "nxq", "nxpb", "nxpa", "px26", "pxq", "pxpb", "pxpa"]
random.seed(1)
def ci(runs, B=2000):
    r = []
    for _ in range(B):
        s = [random.choice(runs) for _ in runs]
        r.append(sum(x[1] for x in s) / sum(x[0] for x in s))
    r.sort(); return 100 * r[int(0.05 * B)], 100 * r[int(0.95 * B)]
print("| arm | CLIPSeg alone ms (median, n) | CLIPSeg co-run p50 ms | runs | student misses / jobs | miss % (90 % CI) | student p50 ms | student p99 ms (median of runs) | student max ms (median) | ViPlanner p50 ms |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a in order + [x for x in co if x not in order]:
    if a not in co: continue
    lo = co[a]["loco"]; c = co[a].get("clip", []); v = co[a].get("vipl", [])
    J = sum(x[0] for x in lo); M = sum(x[1] for x in lo)
    lo_ci = ci(lo)
    print(f"| {a} | {st.median(cl[a]):.1f} ({len(cl[a])}) | {st.median([x[2] for x in c]):.1f} | {len(lo)} | {M} / {J} | {100*M/J:.2f} ({lo_ci[0]:.2f}-{lo_ci[1]:.2f}) | "
          f"{st.median([x[2] for x in lo]):.2f} | {st.median([x[3] for x in lo]):.1f} | {st.median([x[4] for x in lo]):.1f} | {st.median([x[2] for x in v]):.1f} |")
