"""wlat.py CSV... : per-job action latency from walker traces (end - start of the one entry per epoch, warm epochs
dropped) and, for gated tables, response = end - release (t0 + epoch x hyper)."""
import csv, sys, re
import numpy as np
for p in sys.argv[1:]:
    rows = list(csv.DictReader(open(p)))
    warm = 25 if "/p50_" in p else 10
    H = 20e6 if "/p50_" in p else 0
    d = np.array([(int(r["end_ns"]) - int(r["start_ns"])) / 1e6 for r in rows if int(r["epoch"]) >= warm])
    out = f"{p.split('/')[-1]:24s} n={len(d)} exec_ms median {np.median(d):.3f} p99 {np.percentile(d, 99):.3f} max {d.max():.3f}"
    if H:
        resp = np.array([(int(r["end_ns"]) - int(r["t0_ns"]) - int(r["epoch"]) * H) / 1e6 for r in rows if int(r["epoch"]) >= warm])
        out += f" | response median {np.median(resp):.3f} p99 {np.percentile(resp, 99):.3f} max {resp.max():.3f} misses(>20ms) {(resp > 20).sum()}"
    print(out)
