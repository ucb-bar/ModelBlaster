"""cosum.py LOG...: co-run summary per (tag, mode, node): runs, median of resp_ms_med, p99 and misses per run"""
import re, sys, statistics as st
from collections import defaultdict
d = defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        m = re.match(r"(\S+) (alone|LCV) RESULT periodic node=(\S+) jobs=(\d+) misses=(\d+).*resp_ms_med=([\d.]+) resp_ms_p99=([\d.]+)", l)
        if m:
            t, mode, node, jobs, mi, med, p99 = m.groups()
            d[(t, mode, node)].append((float(med), float(p99), int(mi), int(jobs)))
print("| arm | mode | node | runs | resp p50 ms (per run) | p99 ms (per run) | misses (per run) |")
print("|---|---|---|---|---|---|---|")
for k in sorted(d):
    v = d[k]
    print(f"| {k[0]} | {k[1]} | {k[2]} | {len(v)} | {st.median([x[0] for x in v]):.2f} ({', '.join('%.1f' % x[0] for x in v)}) | "
          f"{st.median([x[1] for x in v]):.2f} ({', '.join('%.1f' % x[1] for x in v)}) | {', '.join('%d/%d' % (x[2], x[3]) for x in v)} |")
