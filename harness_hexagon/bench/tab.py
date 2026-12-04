"""tab.py PREFIX [LOGDIR] : median of the per-run medians per (net, arm) from LOGDIR/PREFIX_<net>_r<R>_<arm>.log
(LOGDIR default $MBB_LOGS); p99 = median of per-run p99; W / mJ = median board power above idle / energy per call
above idle (INA232, ours only; RESULT_POWER)."""
import glob, os, re, sys, statistics as st, collections
pre = sys.argv[1]; L = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("MBB_LOGS", os.path.expanduser("~/ventuno_bench/logs"))
d, p99, pw, mj = (collections.defaultdict(list) for _ in range(4))
for f in glob.glob("%s/%s_*_r[0-9]_*.log" % (L, pre)):
    m = re.match(r".*/%s_(.+)_r(\d)_(.+)\.log" % re.escape(pre), f); net, r, arm = m.groups()
    t = open(f).read()
    a = re.search(r"step_ms=([\d.]+) step_p99=([\d.]+)", t) or re.search(r"wall_ms_median=([\d.]+) p99=([\d.]+)", t) \
        or re.search(r"wall_ms n=\d+ median=([\d.]+) p99=([\d.]+)", t)
    if a: d[(net, arm)].append(float(a.group(1))); p99[(net, arm)].append(float(a.group(2)))
    else: d[(net, arm)].append(float("nan"))
    p = re.search(r"above_idle_W=(-?[\d.]+) energy_mJ_above_idle=(-?[\d.]+)", t)
    if p: pw[(net, arm)].append(float(p.group(1))); mj[(net, arm)].append(float(p.group(2)))
med = lambda v: "%.4f" % st.median(v) if v else "-"
for k in sorted(d):
    v = d[k]
    print("%-10s %-10s n=%d median %.4f p99 %s  W %s mJ %s  runs %s" % (k[0], k[1], len(v), st.median(v), med(p99[k]), med(pw[k]), med(mj[k]),
          " ".join("%.4f" % x for x in v)))
