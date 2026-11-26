"""Collect RESULT lines of the merged-build board logs: TAG -> latency (svla chunk_ms, dlm step_ms, else wall median).
   python parse.py [LOG...]  (default: logs/p*.log logs/q*.log) -> work/lat.json and a per-build best table"""
import glob, json, re, sys
logs = sys.argv[1:] or sorted(glob.glob("/scratch2/dima/k3_merged/logs/p*_*.log") + glob.glob("/scratch2/dima/k3_merged/logs/q*_*.log"))
lat = {}
for f in logs:
    for l in open(f):
        t = l.split()[0] if l.strip() else ""
        if " RESULT " not in l or not (t.startswith("L_") or t.startswith("R_") or t.startswith("S_")): continue
        m = re.search(r"chunk_ms=([\d.]+)", l) or re.search(r"step_ms=([\d.]+)", l) or re.search(r"wall_ms_median=([\d.]+)", l)
        if " L5 " in l or " L6 " in l and "nobs=35" in l: continue
        if m: lat.setdefault(t, []).append(float(m.group(1)))
json.dump(lat, open("/scratch2/dima/k3_merged/work/lat.json", "w"), indent=0)
best = {}
for t, v in lat.items():
    p = t.split("_")
    if p[0] != "L": continue
    m, b, cfg, fl = p[1], p[2], p[3], "_".join(p[4:])
    k = (m, b, cfg)
    if k not in best or v[-1] < best[k][0]: best[k] = (v[-1], fl)
for k in sorted(best): print(*k, "%.3f" % best[k][0], best[k][1])
for t in sorted(lat):
    if t.startswith("R_"): print(t, lat[t])
