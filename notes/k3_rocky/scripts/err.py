"""action error (action units = joint-position offsets as the student outputs them, after unnormalisation) vs fp32"""
import sys, json, numpy as np
d, st = sys.argv[1], sys.argv[2]
nm = json.load(open(f"{d}/norm.json")); sc, off = np.array(nm["a_scale"]), np.array(nm["a_off"])
ref = np.fromfile(f"{d}/ref_{st}.bin", np.float32).reshape(-1, 16, 12)
for f in sys.argv[3:]:
    a = np.fromfile(f, np.float32).reshape(-1, 16, 12)
    ua, ur = (a - off) / sc, (ref - off) / sc
    e = np.abs(ua - ur); e8 = e[:, 8]
    print(f, json.dumps({"n": len(a), "idx8_maxerr_median": float(np.median(e8.max(1))), "idx8_maxerr_p95": float(np.percentile(e8.max(1), 95)),
          "idx8_maxerr_max": float(e8.max()), "chunk_maxerr_max": float(e.max()), "ref_absmax": float(np.abs(ur).max()),
          "idx8_rmse": float(np.sqrt((e8 ** 2).mean()))}))
