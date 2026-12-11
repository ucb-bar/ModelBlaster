"""walk_timing.py TABLE RUN.0.csv [...]: per network response time (job end - frame release) p50 / p99 / max, deadline
misses and NPU-held span per frame, frames >= warm, for comparing walker runs (unit trace on / off)."""
import csv, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness_k3ir"))
import mm_tools as mt
T = mt.read_table(sys.argv[1]); H = T["hyper_ms"]; warm = T["warm"]
dl = {n: D for n, _, P, D in T["nodes"]}
for f in sys.argv[2:]:
    R = list(csv.DictReader(open(f))); t0 = int(R[0]["t0_ns"])
    resp = {}; bad = 0
    for r in R:
        e = int(r["epoch"])
        if e < warm: continue
        bad += int(r["status"]) != 0
        rel = e * H
        n = r["node"]
        end = (int(r["end_ns"]) - t0) / 1e6
        resp.setdefault(n, {}).setdefault(e, 0)
        resp[n][e] = max(resp[n][e], end - rel)
    out = []
    for n in ("yolo", "clipseg", "da2", "viplanner", "loco"):
        v = np.array(list(resp[n].values())) if n != "loco" else None
        if n == "loco":   # 5 instances per frame (50 Hz): response per instance
            v = []
            for r in R:
                if int(r["epoch"]) >= warm and r["node"] == "loco":
                    v.append((int(r["end_ns"]) - t0) / 1e6 - int(r["epoch"]) * H)
            v = np.array(v)
        out.append(f"{n} p50 {np.median(v):.2f} p99 {np.percentile(v, 99):.2f} max {v.max():.2f} miss {int((v > dl[n] + 1e-6).sum()) if n != 'loco' else '-'}")
    print(os.path.basename(f), "bad", bad, "|", " | ".join(out))
