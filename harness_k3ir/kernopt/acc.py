"""Accuracy vs fp32 of K3 outputs fetched from the board (out/TAG.*), per model.
  python acc.py smolvla TAG_DIR | dlm FILE | da2 FILE | clipseg FILE"""
import json, subprocess, sys
import numpy as np
W = "/scratch2/dima/mb_k3_ports/work"
m, f = sys.argv[1], sys.argv[2]
if m == "smolvla":
    out = subprocess.run(["/scratch/dima/claude_mb/env311/bin/python", "/scratch2/dima/k3_kernopt/modelblaster/harness_k3ir/chunk_summary.py",
                          "/scratch2/dima/smolvla_gate/results/i8/w/obs", "/scratch2/dima/smolvla_gate/runs_aws/rb-sg-2/U2/stats.json", f"k3={f}"],
                         capture_output=True, text=True).stdout
    d = json.loads(out)["k3"]
    print(json.dumps({"n": d["n"], "maxerr_first10_median": d["maxerr_first10_median"], "maxerr_first10_p95": d["maxerr_first10_p95"],
                      "maxerr_first10_max": d["maxerr_first10_max"], "cos_min": round(d["cos_min"], 4)}))
elif m == "dlm":
    nm = json.load(open(f"{W}/dlm/norm.json")); sc, off = np.array(nm["a_scale"]), np.array(nm["a_off"])
    ref = np.fromfile(f"{W}/dlm/ref_10.bin", np.float32).reshape(-1, 16, 12)
    a = np.fromfile(f, np.float32).reshape(-1, 16, 12)
    e = np.abs((a - off) / sc - (ref - off) / sc); e8 = e[:, 8]
    print(json.dumps({"n": len(a), "idx8_maxerr_median": round(float(np.median(e8.max(1))), 5), "idx8_maxerr_p95": round(float(np.percentile(e8.max(1), 95)), 5),
                      "idx8_maxerr_max": round(float(e8.max()), 5), "chunk_maxerr_max": round(float(e.max()), 5)}))
elif m == "da2":
    ref = np.fromfile(f"{W}/da2/ref_fp32_8_19.bin", np.float32).reshape(12, -1)
    a = np.fromfile(f, np.float32).reshape(12, -1)
    ok = ref > 1e-6
    ar = np.abs(a - ref)[ok] / ref[ok]
    per = [float(np.mean(np.abs(a[i] - ref[i])[ok[i]] / ref[i][ok[i]])) for i in range(12)]
    print(json.dumps({"frames": 12, "abs_rel_mean": round(float(ar.mean()), 5), "abs_rel_frame_max": round(max(per), 5),
                      "delta1.25": round(float(np.mean(np.maximum(a[ok] / ref[ok], ref[ok] / np.maximum(a[ok], 1e-9)) < 1.25)), 5)}))
elif m == "clipseg":
    ref = np.load(f"{W}/clipseg/fp32/io.npz")["output"].astype(np.float32)
    a = np.fromfile(f, np.float32)
    r, k = ref > 0, a > 0
    print(json.dumps({"mask_iou": round(float((r & k).sum() / max((r | k).sum(), 1)), 5), "logit_maxabs": round(float(np.abs(a - ref).max()), 4),
                      "logit_rel_l2": round(float(np.linalg.norm(a - ref) / np.linalg.norm(ref)), 5)}))
