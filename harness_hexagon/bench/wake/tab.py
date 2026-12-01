"""tab.py TAG : wake-scheme campaign table (median of 3 runs per cell) from $MBB_LOGS/wake_TAG_*.log"""
import re, sys, glob, statistics as st
import os
T = sys.argv[1]; L = os.environ.get("MBB_LOGS", os.path.expanduser("~/ventuno_bench/logs")) + "/"
cells = {}
for f in glob.glob(L + f"wake_{T}_*.log"):
    m = re.match(rf".*wake_{T}_(\w+?)_g(\d+)_(\w+)_r(\d)\.log", f)
    if not m: continue
    net, g, arm, r = m.groups(); s = open(f).read()
    w = re.search(r"RESULT wall_ms_median=([\d.]+) p99=([\d.]+)", s); p = re.search(r"above_idle_W=(-?[\d.]+) energy_mJ_above_idle=(-?[\d.]+)", s)
    if not w or not p: print("missing", f); continue
    cells.setdefault((net, int(g), arm), []).append((float(w[1]), float(w[2]), float(p[1]), float(p[2])))
order = {"dn": 0, "yolo": 1, "vipl": 2, "clip": 3}; ao = {"def": 0, "spinf": 1, "spinr": 2, "nosp": 1, "wake": 3}
print("| net | gap ms | arm | n | wall ms median (runs) | p99 med | above-idle W median (runs) | mJ per call above idle (gap>0: W x period) |")
print("|---|---|---|---|---|---|---|---|")
for k in sorted(cells, key=lambda k: (order.get(k[0], 9), k[1], ao.get(k[2], 9))):
    v = cells[k]; md = lambda i: st.median(x[i] for x in v)
    print(f"| {k[0]} | {k[1]} | {k[2]} | {len(v)} | {md(0):.3f} ({' / '.join(f'{x[0]:.3f}' for x in v)}) | {md(1):.3f} | {md(2):.2f} ({' / '.join(f'{x[2]:.2f}' for x in v)}) | {(md(2)*k[1] if k[1] else md(3)):.2f} |")
