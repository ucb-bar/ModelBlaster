#!/usr/bin/env python3
"""Accuracy table of the W8A8 study (PREDECLARE metric): every source vs fp32, vs the exact htp path, outlier counts,
per scene family on EVAL-X3.

  q8_compare.py SET name=SRC [name=SRC ...]       SET evalk3 | evalx3
  SRC: board output .bin (16 fp32 per frame: 15 keypoints + fear), a QAIRT output dir (Result_k/keypoints.raw), or a
  simulator .npz (kp, fear). The source named "exact" is also the reference of the "vs exact" columns.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q8_eval as E
import q8_model as Q


def load(src, n):
    if os.path.isdir(src):
        kp = np.stack([np.fromfile(f"{src}/Result_{k}/keypoints.raw", np.float32).reshape(5, 3) for k in range(n)])
        fe = np.stack([np.fromfile(f"{src}/Result_{k}/fear.raw", np.float32).reshape(1) for k in range(n)])
        return kp, fe
    if src.endswith(".npz"):
        z = np.load(src)
        return z["kp"].reshape(-1, 5, 3)[:n], z["fear"].reshape(-1, 1)[:n]
    o = np.fromfile(src, np.float32).reshape(-1, 16)[:n]
    return o[:, :15].reshape(-1, 5, 3), o[:, 15:16]


def main():
    z, idx = E.frameset(sys.argv[1])
    n = len(idx)
    rk, rf = z["ref_kp"][idx], z["ref_fear"][idx]
    srcs = dict(a.split("=", 1) for a in sys.argv[2:])
    data = {k: load(v, n) for k, v in srcs.items()}
    fam = z["family"][idx] if "family" in z.files else np.array(["on_trail"] * n)
    out = {}
    for k, (kp, fe) in data.items():
        r = {"vs_fp32": Q.metrics(kp, fe, rk, rf)}
        if "exact" in data and k != "exact":
            r["vs_exact"] = Q.metrics(kp, fe, data["exact"][0], data["exact"][1])
        for f in sorted(set(fam)):
            w = fam == f
            r[f"fp32_{f}"] = Q.metrics(kp[w], fe[w], rk[w], rf[w])
        out[k] = r
        a = r["vs_fp32"]
        line = f"{k:>12} vs fp32 {a['wp_mean_cm']:.2f} / {a['wp_p95_cm']:.2f} / {a['wp_max_cm']:.2f} cm  >5cm {a['n_over_5cm']} >10cm {a['n_over_10cm']}"
        if "vs_exact" in r:
            b = r["vs_exact"]
            line += f" | vs exact {b['wp_mean_cm']:.2f} / {b['wp_p95_cm']:.2f} / {b['wp_max_cm']:.2f}"
        if len(set(fam)) > 1:
            line += " | " + " ".join(f"{f}: {r['fp32_' + f]['wp_mean_cm']:.2f}/{r['fp32_' + f]['wp_p95_cm']:.2f}/{r['fp32_' + f]['wp_max_cm']:.2f}"
                                     for f in sorted(set(fam)))
        print(line)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
